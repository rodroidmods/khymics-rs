//! Port of `Khymics.Decompiler/Analysis/Origins/FrameContents.cs`.
//!
//! 帧模型的底座：帧上字节的到达定义。只读机器 SSA，不看语义层的任何写法。
//! 「可能是帧地址」的值集、「流出去了」的程序点、到达定义三者互相依赖：从「没有」起迭代到不动。

use std::sync::Arc;

use khymics_core::{FxIndexMap as IndexMap, FxIndexSet as IndexSet};
use khymics_core::ir::{BlockId, ControlFlowEdgeKind, MachineOpcode, SsaOperation, SsaValueId};

use super::super::constant_folding::ssa_attribute;
use super::super::stack_reload_analysis::operation_key;
use super::call_slots::CallSlots;
use super::linear_form::{LinearForm, OriginRoot, OriginRootKind};
use super::origin_analysis::{AddressKind, MemorySite, OriginAbi, OriginFacts};

/// 帧上一段字节的定义是怎么来的。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameDefinitionKind {
    Entry,
    Store,
    CallResult,
    Clobbered,
    Copied,
    Filled,
}

/// memcpy / memmove / memset 的调用形状：目的、源、字节数（常数时）、字节数是第几个输入。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameMemoryCall {
    pub fills: bool,
    pub destination: i32,
    pub source: i32,
    pub size: Option<i64>,
    pub count: i32,
}

impl FrameMemoryCall {
    pub fn new(fills: bool, destination: i32, source: i32, size: Option<i64>, count: i32) -> Self {
        Self {
            fills,
            destination,
            source,
            size,
            count,
        }
    }
}

/// 帧上 `[入口 sp + Start, 入口 sp + End)` 的一次定义。
#[derive(Clone, Debug)]
pub struct FrameDefinition {
    pub id: i32,
    pub kind: FrameDefinitionKind,
    pub operation: Option<SsaOperation>,
    pub start: i64,
    pub end: i64,
    pub value: Option<SsaValueId>,
}

/// 出参区里调用前现摆的一格。
#[derive(Clone, Debug)]
pub struct OutgoingStore {
    pub offset: i64,
    pub width: i32,
    pub store: SsaOperation,
    pub lane: i32,
    pub value: SsaValueId,
}

/// 一次调用对帧上一段字节做的事（由签名定）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameCallEffect {
    Reads,
    Defines,
    MayWrite,
    ReadsPointers,
}

/// Callbacks (C# stores delegates on the object; query-time paths such as
/// `Before`/`Reach` need them too, so they are kept as owned `Arc`s).
#[derive(Clone, Default)]
pub struct FrameCallbacks<'a> {
    pub call_effects:
        Option<Arc<dyn Fn(&SsaOperation, i32, i64) -> Option<(FrameCallEffect, i32)> + 'a>>,
    pub stack_argument_bytes: Option<Arc<dyn Fn(&SsaOperation) -> Option<i32> + 'a>>,
    pub is_not_passed: Option<Arc<dyn Fn(&SsaOperation, i32) -> bool + 'a>>,
    pub result_is_not_an_address: Option<Arc<dyn Fn(&SsaOperation, &str) -> bool + 'a>>,
    pub memory_calls: Option<Arc<dyn Fn(&SsaOperation) -> Option<FrameMemoryCall> + 'a>>,
    pub pointees:
        Option<Arc<dyn Fn(&SsaOperation, i32, i64) -> Option<(FrameCallEffect, i32)> + 'a>>,
    pub load_is_not_an_address: Option<Arc<dyn Fn(&SsaOperation, &MemorySite) -> bool + 'a>>,
}

impl<'a> FrameCallbacks<'a> {
    pub fn none() -> Self {
        Self {
            call_effects: None,
            stack_argument_bytes: None,
            is_not_passed: None,
            result_is_not_an_address: None,
            memory_calls: None,
            pointees: None,
            load_is_not_an_address: None,
        }
    }
}

const MAXIMUM_ROUNDS: usize = 24;
const MAXIMUM_RESTARTS: usize = 3;
const MAXIMUM_WORK: i64 = 3_000_000;

pub(crate) static C_FRAME_PREPARE: crate::prof::Counter = crate::prof::Counter::new("frame.prepare");
pub(crate) static C_FRAME_CLOSE_EXACT: crate::prof::Counter = crate::prof::Counter::new("frame.close_exact");
pub(crate) static C_FRAME_CLOSE_TARGETS: crate::prof::Counter = crate::prof::Counter::new("frame.close_targets");
pub(crate) static C_FRAME_MISSING: crate::prof::Counter = crate::prof::Counter::new("frame.missing_points");
pub(crate) static C_FRAME_EFFECTS: crate::prof::Counter = crate::prof::Counter::new("frame.build_effects");
pub(crate) static C_FRAME_SOLVE: crate::prof::Counter = crate::prof::Counter::new("frame.solve");
pub(crate) static C_FRAME_RETAINED: crate::prof::Counter = crate::prof::Counter::new("frame.update_retained");
pub(crate) static C_FRAME_FINALIZE: crate::prof::Counter = crate::prof::Counter::new("frame.finalize");
pub(crate) static C_FRAME_ROUNDS: crate::prof::Counter = crate::prof::Counter::new("frame.rounds");
pub(crate) static C_FRAME_RUNS: crate::prof::Counter = crate::prof::Counter::new("frame.runs");
pub(crate) static C_FRAME_RUN: crate::prof::Counter = crate::prof::Counter::new("frame.run");
pub(crate) static C_PREP_HEAD: crate::prof::Counter = crate::prof::Counter::new("prep.head");
pub(crate) static C_PREP_SP: crate::prof::Counter = crate::prof::Counter::new("prep.sp_values");
pub(crate) static C_PREP_SITES: crate::prof::Counter = crate::prof::Counter::new("prep.sites");
pub(crate) static C_PREP_OPS: crate::prof::Counter = crate::prof::Counter::new("prep.ops");
pub(crate) static C_PREP_STACK: crate::prof::Counter = crate::prof::Counter::new("prep.stack_at_calls");
pub(crate) static C_PREP_WINDOWS: crate::prof::Counter = crate::prof::Counter::new("prep.windows");
pub(crate) static C_CLOSE_TARGET_ITERS: crate::prof::Counter = crate::prof::Counter::new("close_targets.iters");

pub const UNKNOWN_EXTENT: i32 = i32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Lane {
    start: i64,
    end: i64,
    value: Option<SsaValueId>,
}

/// 一颗值可能等于的静态帧位移（相对入口 sp）。空 = 不是帧地址；`IsAny` = 可能是帧上任何地方。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TargetSet {
    offsets: Arc<[i64]>,
    is_any: bool,
}

impl TargetSet {
    const MAXIMUM: usize = 8;

    pub(crate) fn none() -> Self {
        Self {
            offsets: Arc::from(Vec::new()),
            is_any: false,
        }
    }

    fn any() -> Self {
        Self {
            offsets: Arc::from(Vec::new()),
            is_any: true,
        }
    }

    fn of(offset: i64) -> Self {
        Self {
            offsets: Arc::from(vec![offset]),
            is_any: false,
        }
    }

    fn is_any(&self) -> bool {
        self.is_any
    }

    fn is_empty(&self) -> bool {
        !self.is_any && self.offsets.is_empty()
    }

    fn offsets(&self) -> &[i64] {
        &self.offsets
    }

    fn shift(&self, delta: i64) -> TargetSet {
        if self.is_any || self.offsets.is_empty() || delta == 0 {
            return self.clone();
        }
        TargetSet {
            offsets: Arc::from(
                self.offsets
                    .iter()
                    .map(|offset| offset.wrapping_add(delta))
                    .collect::<Vec<_>>(),
            ),
            is_any: false,
        }
    }

    fn union(&self, other: &TargetSet) -> TargetSet {
        if self.is_any || other.is_empty() {
            return self.clone();
        }
        if other.is_any || self.is_empty() {
            return other.clone();
        }

        let mut merged: Vec<i64> = self.offsets.iter().copied().collect();
        for offset in other.offsets.iter() {
            if !merged.contains(offset) {
                merged.push(*offset);
            }
        }
        merged.sort();
        // NOTE(port): C# SortedSet.UnionWith then compares against own length for
        // identity; equality here is by value, which is what callers check.
        if merged.len() == self.offsets.len() && merged.as_slice() == self.offsets.as_ref() {
            return self.clone();
        }
        if merged.len() > Self::MAXIMUM {
            return Self::any();
        }
        TargetSet {
            offsets: Arc::from(merged),
            is_any: false,
        }
    }
}

impl std::fmt::Display for TargetSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_any {
            return write!(f, "{{任何}}");
        }
        let parts: Vec<String> = self
            .offsets
            .iter()
            .map(|offset| format_offset_hash(*offset))
            .collect();
        write!(f, "{{{}}}", parts.join(","))
    }
}

fn format_offset_hash(offset: i64) -> String {
    if offset >= 0 {
        format!("+{}", offset)
    } else {
        format!("{}", offset)
    }
}

#[derive(Clone, Debug, Default)]
struct Effect {
    /// 写进帧的段。Weak：可能写——旧内容也还可能在。
    writes: Vec<(i64, i64, FrameDefinitionKind, Option<SsaValueId>, bool)>,
    /// 被调方读得到的段。
    checked: Vec<(i64, i64)>,
    /// 交给被调方的指针列：(start, end, call operation key, input)。
    arrays: Vec<(i64, i64, usize, i32)>,
    clobbers_all: bool,
    clobbers_if_retained: bool,
    retains: bool,
}

/// 每个原子段上到达的定义号（升序不重复的数组，按引用共享、写时新建）与「帧地址是否已流出去」。
#[derive(Clone, Debug)]
struct State {
    atoms: Arc<[Arc<[i32]>]>,
    retained: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            atoms: Arc::from(Vec::new()),
            retained: false,
        }
    }
}

impl State {
    fn clone_state(&self) -> State {
        State {
            atoms: self.atoms.clone(),
            retained: self.retained,
        }
    }
}

/// 块号的稠密实体下标：`entry` 按块号直接索引，不查哈希。
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct BlockIndex(pub(crate) u32);

impl cranelift_entity::EntityRef for BlockIndex {
    fn new(index: usize) -> Self {
        BlockIndex(index as u32)
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

#[inline]
fn block_index(id: BlockId) -> BlockIndex {
    BlockIndex(id.0 as u32)
}

/// 块号 → 块头状态：按块号直接索引的稠密表（没到过的块是 `None`）。
#[derive(Clone, Default)]
pub(crate) struct EntryStates {
    states: cranelift_entity::PrimaryMap<BlockIndex, Option<State>>,
}

impl EntryStates {
    fn new() -> Self {
        Self {
            states: cranelift_entity::PrimaryMap::new(),
        }
    }

    fn clear(&mut self) {
        self.states.clear();
    }

    fn get(&self, id: BlockId) -> Option<&State> {
        self.states
            .get(block_index(id))
            .and_then(|state| state.as_ref())
    }

    fn get_mut(&mut self, id: BlockId) -> Option<&mut State> {
        self.states
            .get_mut(block_index(id))
            .and_then(|state| state.as_mut())
    }

    fn set(&mut self, id: BlockId, state: State) {
        let key = block_index(id);
        let index = key.0 as usize;
        while self.states.len() <= index {
            self.states.push(None);
        }
        self.states[key] = Some(state);
    }

    fn iter(&self) -> impl Iterator<Item = (BlockId, &State)> + '_ {
        self.states.iter().filter_map(|(key, state)| {
            state
                .as_ref()
                .map(|state| (BlockId(key.0 as i32), state))
        })
    }
}

pub struct FrameContents<'a> {
    facts: OriginFacts,
    abi: OriginAbi,
    callbacks: FrameCallbacks<'a>,
    definitions: Vec<FrameDefinition>,
    ids: IndexMap<(Option<usize>, i64, i64, FrameDefinitionKind), i32>,
    boundaries: Vec<i64>,
    entry: EntryStates,
    effects: IndexMap<usize, Arc<Effect>>,
    lanes: IndexMap<usize, Arc<[Lane]>>,
    passed: IndexMap<usize, Vec<(i32, i64, Option<(FrameCallEffect, i32)>)>>,
    windows: IndexMap<usize, (i64, i64)>,
    not_passed: IndexMap<usize, IndexSet<i32>>,
    memory_shapes: IndexMap<usize, FrameMemoryCall>,
    memory_declared: IndexMap<usize, FrameMemoryCall>,
    taken: Vec<(i64, i64)>,
    wild: IndexSet<i32>,
    root_targets: IndexMap<OriginRoot, TargetSet>,
    exact_roots: IndexMap<OriginRoot, i64>,
    constant_roots: IndexMap<OriginRoot, i64>,
    hopeful: bool,
    prepared: bool,
    exact_lanes: IndexMap<usize, Arc<[Lane]>>,
    copied_targets: IndexMap<usize, TargetSet>,
    memory: IndexMap<usize, (FrameMemoryCall, Option<i64>, Option<i64>)>,
    extra_points: Vec<i64>,
    flow_only: bool,
    flow_targets: std::cell::RefCell<Option<IndexMap<OriginRoot, TargetSet>>>,
    retained_at: IndexSet<usize>,
    dynamic_stacks: Vec<LinearForm>,
    singles: IndexMap<i32, Arc<[i32]>>,
    frame_holds: bool,
    dynamic_holds: bool,
    any_clobber: bool,
    solving_in_progress: bool,
    coarsened: bool,
    block_edges: Option<IndexMap<BlockId, (Vec<BlockId>, Vec<BlockId>)>>,
    rpo_rank: Option<IndexMap<BlockId, usize>>,
    rpo_order: Option<Vec<BlockId>>,
    solved: bool,
    resolved: std::cell::RefCell<IndexMap<OriginRoot, Option<LinearForm>>>,
    readers_cache: std::cell::RefCell<Option<Vec<(usize, Arc<[i32]>, bool)>>>,
    indirect_reads_cache: std::cell::RefCell<Option<Vec<(usize, Arc<[i32]>)>>>,
    stack_at_calls: Option<IndexMap<usize, Option<SsaValueId>>>,
    before_states: Option<IndexMap<usize, State>>,
    pub is_usable: bool,
    // NOTE(port): 全部指令的按值身份索引（指针身份 → 块与下标），建成后只读；
    // 不再逐条克隆 `SsaOperation`，`shallow_clone` 也只是 Arc 克隆。
    operation_index: Arc<IndexMap<usize, (BlockId, usize)>>,
}

impl<'a> FrameContents<'a> {
    fn new(facts: OriginFacts) -> Self {
        let abi = facts.abi();
        Self {
            facts,
            abi,
            callbacks: FrameCallbacks::none(),
            definitions: Vec::new(),
            ids: IndexMap::default(),
            boundaries: Vec::new(),
            entry: EntryStates::new(),
            effects: IndexMap::default(),
            lanes: IndexMap::default(),
            passed: IndexMap::default(),
            windows: IndexMap::default(),
            not_passed: IndexMap::default(),
            memory_shapes: IndexMap::default(),
            memory_declared: IndexMap::default(),
            taken: Vec::new(),
            wild: IndexSet::default(),
            root_targets: IndexMap::default(),
            exact_roots: IndexMap::default(),
            constant_roots: IndexMap::default(),
            hopeful: false,
            prepared: false,
            exact_lanes: IndexMap::default(),
            copied_targets: IndexMap::default(),
            memory: IndexMap::default(),
            extra_points: Vec::new(),
            flow_only: false,
            flow_targets: std::cell::RefCell::new(None),
            retained_at: IndexSet::default(),
            dynamic_stacks: Vec::new(),
            singles: IndexMap::default(),
            frame_holds: false,
            dynamic_holds: false,
            any_clobber: false,
            solving_in_progress: false,
            coarsened: false,
            block_edges: None,
            rpo_rank: None,
            rpo_order: None,
            solved: false,
            resolved: std::cell::RefCell::new(IndexMap::default()),
            readers_cache: std::cell::RefCell::new(None),
            indirect_reads_cache: std::cell::RefCell::new(None),
            stack_at_calls: None,
            before_states: None,
            is_usable: false,
            operation_index: Arc::new(IndexMap::default()),
        }
    }

    fn operation_by_key(&self, key: usize) -> Option<&SsaOperation> {
        let (block, index) = *self.operation_index.get(&key)?;
        self.facts
            .method()
            .blocks
            .get(&block)?
            .operations
            .get(index)
    }

    pub fn has_unclear_effects(&self) -> bool {
        self.is_usable && (!self.wild.is_empty() || !self.retained_at.is_empty())
    }

    pub fn definitions(&self) -> &[FrameDefinition] {
        &self.definitions
    }

    pub fn run(facts: &OriginFacts, callbacks: FrameCallbacks<'a>) -> FrameContents<'a> {
        C_FRAME_RUN.time(|| Self::run_inner(facts, callbacks))
    }

    fn run_inner(facts: &OriginFacts, callbacks: FrameCallbacks<'a>) -> FrameContents<'a> {
        fn solved<'a>(
            facts: &OriginFacts,
            callbacks: &FrameCallbacks<'a>,
            hopeful: bool,
        ) -> FrameContents<'a> {
            let mut extra: Vec<i64> = Vec::new();
            let mut attempt: usize = 0;
            let operation_index: Arc<IndexMap<usize, (BlockId, usize)>> = Arc::new(
                facts
                    .method()
                    .blocks
                    .values()
                    .flat_map(|block| {
                        let id = block.id;
                        block
                            .operations
                            .iter()
                            .enumerate()
                            .map(move |(index, operation)| (operation_key(operation), (id, index)))
                    })
                    .collect(),
            );
            loop {
                let mut contents = FrameContents::new(facts.clone_for_frame());
                contents.callbacks = callbacks.clone();
                contents.operation_index = operation_index.clone();
                contents.extra_points = extra.clone();
                C_FRAME_RUNS.count();
                if !C_FRAME_PREPARE.time(|| contents.prepare()) {
                    return contents;
                }
                contents.prepared = true;

                // 经指针的访问落在哪几个字节上要解到一半才知道：切分里缺它们的边界时加上从头再来。
                // 重来次数按循环次数计（C# `for (var attempt = 0; ; attempt++)`）：按新增点数计会在
                // `missing` 全是已有点时原地死循环、每轮重建整份帧。
                match contents.iterate(attempt < MAXIMUM_RESTARTS, hopeful) {
                    None => {
                        if contents.is_usable {
                            C_FRAME_FINALIZE.time(|| contents.finalize_caches());
                        }
                        return contents;
                    }
                    Some(missing) => {
                        for point in missing {
                            if !extra.contains(&point) {
                                extra.push(point);
                            }
                        }
                    }
                }
                attempt += 1;
            }
        }

        let no_hopeful = crate::cached_env!("IL2CPP_NO_FRAME_HOPEFUL") == Some("1");
        if no_hopeful {
            return solved(facts, &callbacks, false);
        }

        let first = solved(facts, &callbacks, true);
        if first.is_usable || !first.prepared {
            first
        } else {
            solved(facts, &callbacks, false)
        }
    }

    /// 迭代到自洽；返回一组边界：切分里缺它们，加上重来；返回 None：结束（成立与否看 `IsUsable`）。
    fn iterate(&mut self, may_restart: bool, hopeful: bool) -> Option<Vec<i64>> {
        if hopeful {
            C_FRAME_CLOSE_EXACT.time(|| self.close_exact());
            C_FRAME_CLOSE_TARGETS.time(|| self.close_targets());
            self.hopeful = true;
            C_FRAME_EFFECTS.time(|| self.build_effects());
            C_FRAME_SOLVE.time(|| self.solve());
        }

        let mut settled = false;
        let mut prev_targets: Option<IndexMap<OriginRoot, TargetSet>> = None;
        let mut prev_exact: Option<IndexMap<OriginRoot, i64>> = None;
        let mut prev_constants: Option<IndexMap<OriginRoot, i64>> = None;
        for round in 0..MAXIMUM_ROUNDS {
            C_FRAME_ROUNDS.count();
            // NOTE(port): C# checks DecompilerCancellation here (ambientAsyncLocal);
            // explicit-token wiring happens at the pipeline layer.
            let targets = self.root_targets.clone();
            let exact = self.exact_roots.clone();
            let constants = self.constant_roots.clone();
            let copied = self.copied_targets.clone();
            C_FRAME_CLOSE_EXACT.time(|| self.close_exact());
            C_FRAME_CLOSE_TARGETS.time(|| self.close_targets());
            if may_restart && !self.coarsened {
                let missing = C_FRAME_MISSING.time(|| self.missing_points());
                if !missing.is_empty() {
                    return Some(missing);
                }
            }

            if round > 0
                && settled
                && Self::same_targets(&targets, &self.root_targets)
                && Self::same_exact(&exact, &self.exact_roots)
                && Self::same_exact(&constants, &self.constant_roots)
                && Self::same_copied(&copied, &self.copied_targets)
            {
                self.is_usable = true;
                return None;
            }

            prev_targets = Some(targets);
            prev_exact = Some(exact);
            prev_constants = Some(constants);

            // 起步的那一份到此为止：下面如实重算。
            self.hopeful = false;
            C_FRAME_EFFECTS.time(|| self.build_effects());
            C_FRAME_SOLVE.time(|| self.solve());
            let earlier = self.retained_at.clone();
            C_FRAME_RETAINED.time(|| self.update_retained());
            settled = earlier == self.retained_at;
        }

        if !hopeful
            && let (Some(prev_targets), Some(prev_exact), Some(prev_constants)) =
                (prev_targets, prev_exact, prev_constants)
        {
            // 非乐观模式下仍未收敛时：对未稳定的根放宽为 TargetSet.Any、撤回不稳定的精确等价，再做两趟单调收尾，避免整函数退回不可用。
            let mut widened: IndexMap<OriginRoot, TargetSet> = IndexMap::default();
            for (root, set) in self.root_targets.iter() {
                let keep = prev_targets
                    .get(root)
                    .is_some_and(|old| old == set);
                widened.insert(*root, if keep { set.clone() } else { TargetSet::any() });
            }
            for root in prev_targets.keys() {
                if !widened.contains_key(root) {
                    widened.insert(*root, TargetSet::any());
                }
            }
            self.root_targets = widened;

            self.exact_roots = self
                .exact_roots
                .iter()
                .filter(|(root, value)| prev_exact.get(*root) == Some(value))
                .map(|(root, value)| (*root, *value))
                .collect();
            self.constant_roots = self
                .constant_roots
                .iter()
                .filter(|(root, value)| prev_constants.get(*root) == Some(value))
                .map(|(root, value)| (*root, *value))
                .collect();

            let old_lanes = std::mem::take(&mut self.exact_lanes);
            let mut kept_lanes: IndexMap<usize, Arc<[Lane]>> = IndexMap::default();
            for (key, lanes) in old_lanes {
                if self
                    .facts
                    .sites()
                    .iter()
                    .find(|site| site.key == key)
                    .is_some_and(|site| self.exact_of(&site.address).is_some())
                {
                    kept_lanes.insert(key, lanes);
                }
            }
            self.exact_lanes = kept_lanes;

            let pinned_any: Vec<OriginRoot> = self
                .root_targets
                .iter()
                .filter(|(_, set)| set.is_any())
                .map(|(root, _)| *root)
                .collect();
            for _pass in 0..2 {
                self.build_effects();
                self.solve();
                self.update_retained();
                let earlier_targets = self.root_targets.clone();
                self.close_targets();
                for root in &pinned_any {
                    self.root_targets.insert(*root, TargetSet::any());
                }
                for (root, set) in earlier_targets {
                    if set.is_any() {
                        self.root_targets.insert(root, TargetSet::any());
                    }
                }
            }

            self.is_usable = true;
            return None;
        }

        // 乐观试探未收敛时交由外层切换至非乐观重算。
        self.entry.clear();
        None
    }

    fn same_targets(
        left: &IndexMap<OriginRoot, TargetSet>,
        right: &IndexMap<OriginRoot, TargetSet>,
    ) -> bool {
        if left.len() != right.len() {
            return false;
        }
        left.iter()
            .all(|(root, set)| right.get(root).is_some_and(|other| other == set))
    }

    fn same_exact(left: &IndexMap<OriginRoot, i64>, right: &IndexMap<OriginRoot, i64>) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .all(|(root, offset)| right.get(root) == Some(offset))
    }

    fn same_copied(left: &IndexMap<usize, TargetSet>, right: &IndexMap<usize, TargetSet>) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .all(|(operation, set)| right.get(operation) == Some(set))
    }

    /// `operation` 执行之前，帧上 `[start, end)` 这段字节上到达的定义（按原子段取并，去重）。
    pub fn reaching_at(
        &self,
        operation: &SsaOperation,
        start: i64,
        end: i64,
    ) -> Vec<FrameDefinition> {
        if !self.is_usable {
            return Vec::new();
        }
        let Some(state) = self.before(operation) else {
            return Vec::new();
        };

        let mut ids: Vec<i32> = Vec::new();
        for atom in 0..self.boundaries.len().saturating_sub(1) {
            if self.boundaries[atom] < end && self.boundaries[atom + 1] > start {
                for id in state.atoms[atom].iter() {
                    if !ids.contains(id) {
                        ids.push(*id);
                    }
                }
            }
        }
        ids.sort();
        ids.iter()
            .map(|id| self.definitions[*id as usize].clone())
            .collect()
    }

    /// `reaching_at` 的借用版：恰好只有一条到达定义，且它是一条范围正好为
    /// `[start, end)` 的存储指令时返回它（不克隆定义、不建临时 Vec）。
    pub fn single_store_at(
        &self,
        operation: &SsaOperation,
        start: i64,
        end: i64,
    ) -> Option<&FrameDefinition> {
        if !self.is_usable {
            return None;
        }
        let state = self.before(operation)?;
        let mut found: Option<i32> = None;
        for atom in 0..self.boundaries.len().saturating_sub(1) {
            if self.boundaries[atom] < end && self.boundaries[atom + 1] > start {
                for id in state.atoms[atom].iter() {
                    if found.is_some_and(|known| known != *id) {
                        return None;
                    }
                    found = Some(*id);
                }
            }
        }
        let definition = &self.definitions[found? as usize];
        if definition.kind != FrameDefinitionKind::Store
            || definition.start != start
            || definition.end != end
        {
            return None;
        }
        Some(definition)
    }

    /// `operation` 执行之前，`[start, end)` 这段字节的内容正好是一条存储指令写进去的一颗值：那颗值。
    pub fn stored_value_at(
        &self,
        operation: &SsaOperation,
        start: i64,
        end: i64,
    ) -> Option<SsaValueId> {
        if !self.is_usable {
            return None;
        }
        let state = self.before(operation)?;
        // 与 `reaching_at` 同判据（恰好一条、Store、范围正好），但不克隆定义。
        let mut found: Option<i32> = None;
        for atom in 0..self.boundaries.len().saturating_sub(1) {
            if self.boundaries[atom] < end && self.boundaries[atom + 1] > start {
                for id in state.atoms[atom].iter() {
                    let definition = &self.definitions[*id as usize];
                    if definition.kind != FrameDefinitionKind::Store
                        || definition.start != start
                        || definition.end != end
                    {
                        return None;
                    }
                    if found.is_some_and(|known| known != *id) {
                        return None;
                    }
                    found = Some(*id);
                }
            }
        }
        let id = found?;
        self.definitions[id as usize].value
    }

    /// 帧上 `[start, end)` 这一格在整个方法里只被存储指令整格写过、每次存的都是同一颗值：那颗值。
    pub fn only_value_stored_at(&self, start: i64, end: i64) -> Option<SsaValueId> {
        if !self.is_usable || end <= start {
            return None;
        }

        let mut found: Option<SsaValueId> = None;
        for definition in &self.definitions {
            if definition.kind == FrameDefinitionKind::Entry
                || definition.end <= start
                || definition.start >= end
            {
                continue;
            }

            if definition.kind != FrameDefinitionKind::Store
                || definition.start != start
                || definition.end != end
                || definition.value.is_none()
                || found.is_some_and(|known| Some(known) != definition.value)
            {
                return None;
            }

            found = definition.value;
        }

        found
    }

    /// 这颗值的线性形，把里面「从帧上一格整格读回来的值」换成那一格里存着的那颗值的线性形，一层层换到底。
    pub fn resolve(&self, form: &LinearForm) -> LinearForm {
        if !self.is_usable || form.is_constant() {
            return form.clone();
        }

        // 只有这几种根会被换：其它根既不求值、`resolve_root` 也直接返回 None。
        if !form.terms().iter().any(|(root, _)| {
            matches!(
                root.kind,
                OriginRootKind::Memory
                    | OriginRootKind::Phi
                    | OriginRootKind::SignExtended
                    | OriginRootKind::ZeroExtended
            )
        }) {
            return form.clone();
        }

        // 先只算每项换不换、换成什么；一项都不换时直接返回原形，
        // 不构造任何 `LinearForm`（逐访存点调用时绝大多数项都不在帧格里）。
        let mut replacements: Vec<Option<LinearForm>> = Vec::with_capacity(form.terms().len());
        let mut replaced = false;
        for (root, _coefficient) in form.terms().iter() {
            let evaluated = if matches!(
                root.kind,
                OriginRootKind::Memory
                    | OriginRootKind::Phi
                    | OriginRootKind::SignExtended
                    | OriginRootKind::ZeroExtended
            ) {
                self.evaluate_single(
                    root,
                    form.width(),
                    &self.exact_roots,
                    &self.constant_roots,
                    None,
                    0,
                )
            } else {
                (0, 0)
            };
            let mut term: Option<LinearForm> = match evaluated {
                (3, held) => Some(LinearForm::const_value(held, form.width())),
                _ => {
                    if form.width() == self.abi.pointer_bits() {
                        self.resolve_root(root)
                    } else {
                        None
                    }
                }
            };
            if term.as_ref().is_some_and(|term| term.width() != form.width()) {
                term = None;
            }
            if term.is_some() {
                replaced = true;
            }
            replacements.push(term);
        }

        if !replaced {
            return form.clone();
        }

        // 必然是常数的项换成那个常数；8 字节整格读回来的换成存进去的那颗值的线性形。
        let mut result = LinearForm::const_value(form.constant(), form.width());
        for ((root, coefficient), term) in form.terms().iter().zip(replacements) {
            let chosen = match term {
                Some(term) => term,
                None => LinearForm::root(*root, form.width()),
            };
            result = result.plus(&chosen.times(*coefficient));
        }
        result
    }

    /// 单项线性形（常数 0、这一根系数 1）的求值结果：与构造 `LinearForm::root` 再调
    /// `evaluate` 等价，但不用为每一项分配一个 `LinearForm`。
    fn evaluate_single(
        &self,
        root: &OriginRoot,
        width: i32,
        exact: &IndexMap<OriginRoot, i64>,
        constants: &IndexMap<OriginRoot, i64>,
        refuted: Option<&IndexSet<OriginRoot>>,
        depth: i32,
    ) -> (i32, i64) {
        let (verdict, held): (i32, i64) = match root.kind {
            OriginRootKind::EntryStack => (1, 0),
            OriginRootKind::Phi | OriginRootKind::Memory => {
                if let Some(held) = exact.get(root) {
                    (1, *held)
                } else if let Some(held) = constants.get(root) {
                    (3, *held)
                } else if refuted.is_none() || refuted.is_some_and(|set| set.contains(root)) {
                    (0, 0)
                } else {
                    (2, 0)
                }
            }
            OriginRootKind::SignExtended | OriginRootKind::ZeroExtended if depth < 8 => {
                let source = self.facts.form_of(root.value);
                if source.width() > 0 && source.width() < self.abi.pointer_bits() {
                    let (mut verdict, mut held) =
                        self.evaluate(&source, exact, constants, refuted, depth + 1);
                    if verdict == 1 {
                        verdict = 0;
                    } else if verdict == 3 && root.kind == OriginRootKind::ZeroExtended {
                        held &= (1i64 << source.width()) - 1;
                    }
                    (verdict, held)
                } else {
                    (0, 0)
                }
            }
            _ => (0, 0),
        };

        match verdict {
            0 => (0, 0),
            2 => (2, 0),
            1 => {
                if width != self.abi.pointer_bits() {
                    return (0, 0);
                }
                (1, held)
            }
            _ => (3, LinearForm::const_value(held, width).constant()),
        }
    }

    fn resolve_root(&self, root: &OriginRoot) -> Option<LinearForm> {
        if root.kind != OriginRootKind::Memory {
            return None;
        }

        // 作用域内抄出再判：守卫不跨越后面的 borrow_mut。
        let known = { self.resolved.borrow().get(root).cloned() };
        if let Some(known) = known {
            return known;
        }

        // 先占位：绕回自己的不换。
        self.resolved.borrow_mut().insert(*root, None);
        let pointer_bytes = self.abi.pointer_size as i64;
        let pointer_bits = self.abi.pointer_bits();
        let mut result: Option<LinearForm> = None;
        if let Some(site) = self.facts.load_of(root.value)
            && let Some(lanes) = self.lanes_of(&site.operation)
            && let Some(index) = lanes.iter().position(|lane| lane.value == Some(root.value))
            && lanes[index].end - lanes[index].start == pointer_bytes
            && let Some(stored) =
                self.stored_value_at(&site.operation, lanes[index].start, lanes[index].end)
            && self
                .facts
                .method()
                .values
                .get(&stored)
                .is_some_and(|described| described.width <= pointer_bits)
        {
            let inner = self.facts.form_as(stored, pointer_bits);
            if inner.width() == pointer_bits {
                result = Some(self.resolve(&inner));
            }
        }

        self.resolved.borrow_mut().insert(*root, result.clone());
        result
    }

    /// 帧上 `[start, end)` 这段里有字节的地址被取走过。
    pub fn is_address_taken(&self, start: i64, end: i64) -> bool {
        end > start
            && self
                .taken
                .iter()
                .any(|(taken_start, taken_end)| *taken_start < end && start < *taken_end)
    }

    fn record_taken(&mut self, start: i64, size: i64) {
        let end = if size > 0 && size < UNKNOWN_EXTENT as i64 {
            if start > i64::MAX - size {
                i64::MAX
            } else {
                start + size
            }
        } else {
            i64::MAX
        };
        if end > start {
            self.taken.push((start, end));
        }
    }

    /// 这条读 / 写指令访问的帧字节（每路一段）。
    pub fn access_of(&self, operation: &SsaOperation) -> Option<Vec<(i64, i64)>> {
        if !self.is_usable {
            return None;
        }
        self.lanes_of(operation)
            .map(|lanes| lanes.iter().map(|lane| (lane.start, lane.end)).collect())
    }

    /// 这条读 / 写的地址字面上不是帧地址，是经指针落到帧上那一格的。
    pub fn is_through_pointer(&self, operation: &SsaOperation) -> bool {
        self.is_usable && self.exact_lanes.contains_key(&operation_key(operation))
    }

    /// 这个地址必然等于 `入口 sp + c`。
    pub fn exact_address(&self, address: &LinearForm) -> Option<i64> {
        if self.is_usable {
            self.exact_of(address)
        } else {
            None
        }
    }

    /// 经指针做的读里，可能读到 `store` 这条存储写进帧的字节的那些。
    pub fn indirect_readers_of(&self, store: &SsaOperation) -> Vec<SsaOperation> {
        if !self.is_usable {
            return Vec::new();
        }

        let written: Vec<i32> = self
            .ids
            .iter()
            .filter(|((operation, _, _, kind), _)| {
                *operation == Some(operation_key(store)) && *kind == FrameDefinitionKind::Store
            })
            .map(|(_, id)| *id)
            .collect();
        if written.is_empty() {
            return Vec::new();
        }

        let reads = self.indirect_reads();
        let mut result: Vec<SsaOperation> = Vec::new();
        for (reader_key, visible) in &reads {
            if written.iter().any(|id| visible.binary_search(id).is_ok()) {
                if let Some(reader) = self.operation_by_key(*reader_key) {
                    result.push(reader.clone());
                }
            }
        }

        result
    }

    /// 这次调用拿到的正好是帧地址 `入口 sp + offset` 时，签名说它对那一段做什么。
    pub fn effect_at(&self, call: &SsaOperation, offset: i64) -> Option<(FrameCallEffect, i32)> {
        if !self.is_usable {
            return None;
        }
        let passed = self.passed.get(&operation_key(call))?;

        let mut found: Option<(FrameCallEffect, i32)> = None;
        for (_, at, effect) in passed {
            if *at != offset {
                continue;
            }

            match effect {
                None => return None,
                Some(effect) => {
                    if found.is_some_and(|existing| existing != *effect) {
                        return None;
                    }
                    found = Some(*effect);
                }
            }
        }

        found
    }

    /// 可能读到 `store` 这条存储写进帧的字节的指令；有说不清的读者时为空。
    pub fn readers_of(&self, store: &SsaOperation) -> Option<Vec<SsaOperation>> {
        if !self.is_usable {
            return None;
        }

        let written: Vec<i32> = self
            .ids
            .iter()
            .filter(|((operation, _, _, kind), _)| {
                *operation == Some(operation_key(store)) && *kind == FrameDefinitionKind::Store
            })
            .map(|(_, id)| *id)
            .collect();
        let readers = self.collect_readers();
        let mut result: Vec<SsaOperation> = Vec::new();
        for (reader_key, visible, unknown) in &readers {
            for id in &written {
                if visible.binary_search(id).is_ok() {
                    if *unknown {
                        return None;
                    }
                    if let Some(reader) = self.operation_by_key(*reader_key) {
                        result.push(reader.clone());
                    }
                    break;
                }
            }
        }

        Some(result)
    }

    fn collect_readers(&self) -> Vec<(usize, Arc<[i32]>, bool)> {
        // Precomputed at the end of run() when usable; query-time fallback is empty.
        self.readers_cache.borrow().clone().unwrap_or_default()
    }

    fn visible_ids(&self, state: &State, ranges: Option<&[(i64, i64)]>) -> Arc<[i32]> {
        let mut visible: Vec<i32> = Vec::new();
        for atom in 0..self.boundaries.len().saturating_sub(1) {
            let overlaps = match ranges {
                None => true,
                Some(ranges) => ranges.iter().any(|range| {
                    self.boundaries[atom] < range.1 && self.boundaries[atom + 1] > range.0
                }),
            };
            if overlaps {
                for id in state.atoms[atom].iter() {
                    if !visible.contains(id) {
                        visible.push(*id);
                    }
                }
            }
        }
        visible.sort();
        Arc::from(visible)
    }

    fn pointed_ranges(&self, pointer: SsaValueId, size: Option<i64>) -> Option<Vec<(i64, i64)>> {
        if let Some(at) = self.exact_of_value(pointer) {
            return Some(vec![(
                at,
                size.map(|bytes| at + bytes).unwrap_or(self.high()),
            )]);
        }

        let targets = self.targets_of_value(pointer);
        if targets.is_any() {
            None
        } else {
            Some(
                targets
                    .offsets()
                    .iter()
                    .map(|target| {
                        (
                            *target,
                            size.map(|bytes| target + bytes).unwrap_or(self.high()),
                        )
                    })
                    .collect(),
            )
        }
    }

    fn collect_readers_inner(&mut self) -> Vec<(usize, Arc<[i32]>, bool)> {
        let mut result: Vec<(usize, Arc<[i32]>, bool)> = Vec::new();
        let facts = self.facts.clone_for_frame();
        for (block_id, block) in facts.method().blocks.iter() {
            let Some(entry) = self.entry.get(*block_id).map(|entry| entry.clone_state()) else {
                continue;
            };
            let mut state = entry;
            for operation in block.operations.iter() {
                match operation.opcode {
                    MachineOpcode::Load => {
                        if let Some(site) = self.facts.site_of_operation(operation) {
                            if let Some(lanes) = self.lanes_of(operation) {
                                let ranges: Vec<(i64, i64)> =
                                    lanes.iter().map(|lane| (lane.start, lane.end)).collect();
                                let visible = self.visible_ids(&state, Some(&ranges));
                                result.push((operation_key(operation), visible, false));
                            } else if self.frame_offset_form(&site.address).is_some() {
                                // 落在帧上、宽度说不清。
                                let visible = self.visible_ids(&state, None);
                                result.push((operation_key(operation), visible, false));
                            } else if !self.is_dynamic(&site.address)
                                && !self
                                    .targets_of_form(&site.address, &self.root_targets)
                                    .is_empty()
                            {
                                let targets =
                                    self.targets_of_form(&site.address, &self.root_targets);
                                let ranges = if targets.is_any() || site.size <= 0 {
                                    None
                                } else {
                                    Some(
                                        targets
                                            .offsets()
                                            .iter()
                                            .map(|target| (*target, *target + site.size as i64))
                                            .collect::<Vec<_>>(),
                                    )
                                };
                                let visible = self.visible_ids(&state, ranges.as_deref());
                                result.push((operation_key(operation), visible, false));
                            }
                        } else if operation
                            .inputs
                            .iter()
                            .any(|input| self.tainted_value(*input))
                        {
                            let visible = self.visible_ids(&state, None);
                            result.push((operation_key(operation), visible, false));
                        }
                    }
                    MachineOpcode::Call | MachineOpcode::TailCall => {
                        if let Some(shape) =
                            self.memory_shapes.get(&operation_key(operation)).copied()
                        {
                            if !shape.fills
                                && shape.source >= 0
                                && (shape.source as usize) < operation.inputs.len()
                            {
                                let source_input = operation.inputs[shape.source as usize];
                                let source = self.pointed_ranges(
                                    source_input,
                                    shape.size.filter(|size| *size > 0),
                                );
                                match source {
                                    None => {
                                        if self.tainted_value(source_input) || state.retained {
                                            let visible = self.visible_ids(&state, None);
                                            result.push((operation_key(operation), visible, true));
                                        }
                                    }
                                    Some(ranges) if !ranges.is_empty() => {
                                        let visible = self.visible_ids(&state, Some(&ranges));
                                        result.push((operation_key(operation), visible, false));
                                    }
                                    Some(_) => {
                                        if state.retained {
                                            let visible = self.visible_ids(&state, None);
                                            result.push((operation_key(operation), visible, true));
                                        }
                                    }
                                }
                            }
                        } else if let Some(effect) = self.effects.get(&operation_key(operation)) {
                            let (mut reached, _, unclear) = self.reach(effect, &state);
                            if effect.clobbers_all
                                || (effect.clobbers_if_retained && state.retained)
                                || unclear
                                || reached
                                    .iter()
                                    .any(|range| self.holds_frame_address(&state, range.0, range.1))
                            {
                                let visible = self.visible_ids(&state, None);
                                result.push((operation_key(operation), visible, true));
                            } else if !reached.is_empty() || !effect.arrays.is_empty() {
                                // 指针列本身也是被调方读的。
                                reached
                                    .extend(effect.arrays.iter().map(|array| (array.0, array.1)));
                                let visible = self.visible_ids(&state, Some(reached.as_slice()));
                                result.push((operation_key(operation), visible, false));
                            }
                        }
                    }
                    MachineOpcode::Store | MachineOpcode::Phi => {}
                    _ => {
                        if operation.memory_output.is_some()
                            && operation
                                .inputs
                                .iter()
                                .any(|input| self.tainted_value(*input))
                        {
                            let visible = self.visible_ids(&state, None);
                            result.push((operation_key(operation), visible, true));
                        }
                    }
                }

                self.transfer(operation, &mut state, false);
            }
        }

        result
    }

    fn indirect_reads(&self) -> Vec<(usize, Arc<[i32]>)> {
        // 作用域内抄出再判：守卫不跨越后面的 borrow_mut。
        let cached = { self.indirect_reads_cache.borrow().clone() };
        if let Some(cached) = cached.as_ref() {
            return cached.clone();
        }
        let result = self.collect_indirect_reads();
        *self.indirect_reads_cache.borrow_mut() = Some(result.clone());
        result
    }

    fn collect_indirect_reads(&self) -> Vec<(usize, Arc<[i32]>)> {
        // Scoped borrow first: a match-scrutinee `borrow()` temporary lives
        // through the arms and would make the `borrow_mut` below panic.
        let cached_flow = { self.flow_targets.borrow().clone() };
        let flow = match cached_flow {
            Some(flow) => flow,
            None => {
                let flow = self.flow_targets_inner();
                *self.flow_targets.borrow_mut() = Some(flow.clone());
                flow
            }
        };
        let mut result: Vec<(usize, Arc<[i32]>)> = Vec::new();
        for site in self.facts.sites() {
            if site.is_store
                || self.lanes.contains_key(&site.key)
                || self.frame_offset_form(&site.address).is_some()
                || self.is_dynamic(&site.address)
            {
                continue;
            }

            let ranges: Vec<(i64, i64)> =
                if let Some(lanes) = self.exact_lanes.get(&site.key) {
                    lanes.iter().map(|lane| (lane.start, lane.end)).collect()
                } else {
                    let targets = self.targets_of_form(&site.address, &flow);
                    if targets.is_empty() {
                        continue;
                    }

                    // 说不出是哪一格（下标寻址、算出来的指针）或宽度不明：帧上哪里都可能。
                    if targets.is_any() || site.size <= 0 {
                        vec![(self.low(), self.high())]
                    } else {
                        targets
                            .offsets()
                            .iter()
                            .map(|target| (*target, *target + site.size as i64))
                            .collect()
                    }
                };

            let Some(state) = self.before(&site.operation) else {
                continue;
            };

            let visible = self.visible_ids(state, Some(&ranges));
            result.push((site.key, visible));
        }

        result
    }

    /// 「可能等于哪些帧地址」只按数据流再闭合一遍（不算地址流出去之后的那层保守）。
    fn flow_targets_inner(&self) -> IndexMap<OriginRoot, TargetSet> {
        // NOTE(port): C# FlowTargets swaps _rootTargets/_copiedTargets/_frameHolds/
        // _dynamicHolds, runs CloseTargets with _flowOnly, then restores. The Rust
        // port computes flow targets in a cloned scratch FrameContents instead.
        let mut scratch = self.shallow_clone();
        scratch.flow_only = true;
        scratch.root_targets.clear();
        scratch.copied_targets.clear();
        scratch.frame_holds = false;
        scratch.dynamic_holds = false;
        // CloseTargets needs callbacks; flow targets are computed during the
        // main solve via CloseTargets with _flowOnly — see close_targets_flow.
        scratch.close_targets_flow();
        std::mem::take(&mut scratch.root_targets)
    }

    pub(crate) fn shallow_clone(&self) -> FrameContents<'a> {
        FrameContents {
            facts: self.facts.clone_for_frame(),
            abi: self.abi,
            callbacks: self.callbacks.clone(),
            definitions: self.definitions.clone(),
            ids: self.ids.clone(),
            boundaries: self.boundaries.clone(),
            entry: self.entry.clone(),
            effects: self.effects.clone(),
            lanes: self.lanes.clone(),
            passed: self.passed.clone(),
            windows: self.windows.clone(),
            not_passed: self.not_passed.clone(),
            memory_shapes: self.memory_shapes.clone(),
            memory_declared: self.memory_declared.clone(),
            taken: self.taken.clone(),
            wild: self.wild.clone(),
            root_targets: self.root_targets.clone(),
            exact_roots: self.exact_roots.clone(),
            constant_roots: self.constant_roots.clone(),
            hopeful: self.hopeful,
            prepared: self.prepared,
            exact_lanes: self.exact_lanes.clone(),
            copied_targets: self.copied_targets.clone(),
            memory: self.memory.clone(),
            extra_points: self.extra_points.clone(),
            flow_only: self.flow_only,
            flow_targets: std::cell::RefCell::new(None),
            retained_at: self.retained_at.clone(),
            dynamic_stacks: self.dynamic_stacks.clone(),
            singles: self.singles.clone(),
            frame_holds: self.frame_holds,
            dynamic_holds: self.dynamic_holds,
            any_clobber: self.any_clobber,
            solving_in_progress: false,
            coarsened: self.coarsened,
            block_edges: self.block_edges.clone(),
            rpo_rank: self.rpo_rank.clone(),
            rpo_order: self.rpo_order.clone(),
            solved: self.solved,
            resolved: std::cell::RefCell::new(IndexMap::default()),
            readers_cache: std::cell::RefCell::new(None),
            indirect_reads_cache: std::cell::RefCell::new(None),
            stack_at_calls: None,
            before_states: None,
            is_usable: self.is_usable,
            operation_index: self.operation_index.clone(),
        }
    }

    /// 一条「搬进来」的定义的源必然在帧上时：这条定义的起点对应的源位移。
    pub fn copy_source_of(&self, definition: &FrameDefinition) -> Option<i64> {
        let call = definition.operation.as_ref()?;
        if definition.kind != FrameDefinitionKind::Copied {
            return None;
        }
        let memory = self.memory.get(&operation_key(call))?;
        match (memory.1, memory.2) {
            (Some(to), Some(from)) => Some(from + (definition.start - to)),
            _ => None,
        }
    }

    /// 一条「填充」的定义填的那个字节（是常数时）。
    pub fn fill_byte_of(&self, definition: &FrameDefinition) -> Option<u8> {
        let call = definition.operation.as_ref()?;
        if definition.kind != FrameDefinitionKind::Filled {
            return None;
        }
        let memory = self.memory.get(&operation_key(call))?;
        if memory.0.source < 0 || memory.0.source as usize >= call.inputs.len() {
            return None;
        }
        let form = self.facts.form_of(call.inputs[memory.0.source as usize]);
        if form.is_constant() {
            Some(form.constant() as u8)
        } else {
            None
        }
    }

    /// 这条读 / 调用执行之前，帧地址是不是已经可能流到了外面。
    pub fn is_retained_before(&self, operation: &SsaOperation) -> bool {
        self.retained_at.contains(&operation_key(operation))
    }

    /// 诊断：这条指令对帧的作用是怎么定的。
    pub fn explain(&self, operation: &SsaOperation) -> Option<String> {
        if !self.is_usable {
            return None;
        }
        let effect = self.effects.get(&operation_key(operation))?;

        let mut parts: Vec<String> = Vec::new();
        let exact = self.passed.get(&operation_key(operation));
        let skipped = self.not_passed.get(&operation_key(operation));
        let slots: Option<Vec<Arc<str>>> = if matches!(
            operation.opcode,
            MachineOpcode::Call | MachineOpcode::TailCall
        ) {
            CallSlots::registers(operation)
        } else {
            None
        };
        for index in 0..operation.inputs.len() {
            if skipped.is_some_and(|skipped| skipped.contains(&(index as i32))) {
                continue;
            }

            let name = match &slots {
                Some(slots) if index < slots.len() => slots[index].to_string(),
                _ => self
                    .facts
                    .method()
                    .values
                    .get(&operation.inputs[index])
                    .map(|value| value.variable.to_string())
                    .unwrap_or_else(|| "?".to_string()),
            };
            let position = exact.and_then(|exact| {
                exact
                    .iter()
                    .position(|(input, _, _)| *input == index as i32)
            });
            if let Some(position) = position {
                let (_, offset, known) = exact.unwrap()[position];
                parts.push(format!(
                    "{}=帧{}:{}",
                    name,
                    format_offset_hash(offset),
                    known
                        .map(|answer| format!("{:?}/{}", answer.0, answer.1))
                        .unwrap_or_else(|| "签名答不出".to_string())
                ));
            } else if slots.is_some()
                && let Some(pointed) = self.exact_of_value(operation.inputs[index])
            {
                parts.push(format!(
                    "{}=经指针必是帧{}:{}",
                    name,
                    format_offset_hash(pointed),
                    self.answer(operation, index as i32, pointed)
                        .map(|answer| format!("{:?}/{}", answer.0, answer.1))
                        .unwrap_or_else(|| "签名答不出".to_string())
                ));
            } else if slots.is_some() {
                let targets = self.targets_of_value(operation.inputs[index]);
                if !targets.is_empty() {
                    parts.push(format!(
                        "{}=可能是帧地址{}[{}]",
                        name,
                        targets,
                        self.facts
                            .describe(&self.facts.form_of(operation.inputs[index]), 4)
                    ));
                }
            }
        }

        if let Some(memory) = self.memory.get(&operation_key(operation)) {
            let to_text = memory
                .1
                .map(|to| format!("帧{}", format_offset_hash(to)))
                .unwrap_or_else(|| "?".to_string());
            let mut part = format!("{}→{}", if memory.0.fills { "填" } else { "搬" }, to_text);
            if let Some(from) = memory.2 {
                part.push_str(&format!("←帧{}", format_offset_hash(from)));
            }
            part.push_str(&format!(
                ":{}",
                memory
                    .0
                    .size
                    .map(|size| size.to_string())
                    .unwrap_or_else(|| "?".to_string())
            ));
            parts.push(part);
        }

        if effect.clobbers_all {
            parts.push("整段可能被改".to_string());
        }

        if effect.retains {
            parts.push("地址流出".to_string());
        }

        if let Some(window) = self.windows.get(&operation_key(operation)) {
            parts.push(format!(
                "出参区[{}, {})",
                format_offset_hash(window.0),
                format_offset_hash(window.1)
            ));
        }

        if parts.is_empty() {
            None
        } else {
            Some(parts.join(" "))
        }
    }

    fn low(&self) -> i64 {
        *self.boundaries.first().unwrap_or(&0)
    }

    fn high(&self) -> i64 {
        *self.boundaries.last().unwrap_or(&0)
    }

    fn answer(
        &self,
        call: &SsaOperation,
        input: i32,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        // Used by explain()/effect paths that have no callbacks after solving:
        // answers were baked into `passed` during Prepare/BuildEffects.
        self.passed.get(&operation_key(call)).and_then(|passed| {
            passed
                .iter()
                .find(|(entry_input, entry_offset, _)| {
                    *entry_input == input && *entry_offset == offset
                })
                .and_then(|(_, _, effect)| *effect)
        })
    }

    fn callback_answer(
        &self,
        call: &SsaOperation,
        input: i32,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        self.callbacks
            .call_effects
            .as_ref()
            .and_then(|effects| effects(call, input, offset))
            .filter(|known| known.1 > 0)
    }

    /// 收集帧访问、调用拿到的帧地址、动态栈指针、出参区窗口，切出原子段。没有帧访问或规模超限返回 false。
    fn prepare(&mut self) -> bool {
        let mut __mark = std::time::Instant::now();
        let facts = self.facts.clone_for_frame();
        let method_blocks: Vec<(BlockId, &[SsaOperation], &[BlockId])> = facts
            .method()
            .blocks
            .values()
            .map(|block| {
                (
                    block.id,
                    &block.operations[..],
                    &block.predecessors[..],
                )
            })
            .collect();
        let pointer_bits = self.abi.pointer_bits();
        for value in facts.method().values.values() {
            if self.abi.is_stack_pointer_register(value.variable.as_ref())
                && value.width == pointer_bits
                && value.constant.is_none()
            {
                let form = facts.form_of(value.id);
                if facts.classify(&form).kind == AddressKind::StackRegion
                    && !self.dynamic_stacks.contains(&form)
                {
                    self.dynamic_stacks.push(form);
                }
            }
        }

        {
            let __now = std::time::Instant::now();
            C_PREP_HEAD.add_nanos(__now.duration_since(__mark).as_nanos() as u64);
            __mark = __now;
        }
        let bump = bumpalo::Bump::new();
        let mut points: bumpalo::collections::Vec<'_, i64> =
            bumpalo::collections::Vec::new_in(&bump);
        // 出参区到此为止的位移：被本方法读的段、地址被取走的对象。
        let mut anchors: bumpalo::collections::Vec<'_, i64> =
            bumpalo::collections::Vec::new_in(&bump);
        for site in facts.sites() {
            let classified = facts.classify(&site.address);
            if classified.kind != AddressKind::Frame {
                continue;
            }
            let offset = classified.offset;
            if site.size <= 0 || site.values.is_empty() || site.size % site.values.len() as i32 != 0
            {
                // 宽度说不清的帧访问：读不产生定义；写在 EffectOf 里按整段帧可能被改算。
                anchors.push(offset);
                continue;
            }

            // 成对读写：属性里的宽度是总宽，每一路各占一段。
            let width = site.size / site.values.len() as i32;
            let mut lanes: Vec<Lane> = Vec::new();
            for (index, _) in site.values.iter().enumerate() {
                let lane = Lane {
                    start: offset + index as i64 * width as i64,
                    end: offset + (index as i64 + 1) * width as i64,
                    value: Some(site.values[index]),
                };
                points.push(lane.start);
                points.push(lane.end);
                if !site.is_store {
                    anchors.push(lane.start);
                }
                lanes.push(lane);
            }

            self.lanes.insert(site.key, Arc::from(lanes));
        }

        {
            let __now = std::time::Instant::now();
            C_PREP_SP.add_nanos(__now.duration_since(__mark).as_nanos() as u64);
            __mark = __now;
        }
        for (_, operations, _) in &method_blocks {
            for operation in *operations {
                let site = if matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
                {
                    facts.site_of_operation(operation)
                } else {
                    None
                };
                let is_call = matches!(
                    operation.opcode,
                    MachineOpcode::Call | MachineOpcode::TailCall
                );
                if is_call
                    && let Some(shape) = self
                        .callbacks
                        .memory_calls
                        .as_ref()
                        .and_then(|memory_calls| memory_calls(operation))
                    && shape.destination >= 0
                    && (shape.destination as usize) < operation.inputs.len()
                    && (shape.fills
                        || (shape.source >= 0 && (shape.source as usize) < operation.inputs.len()))
                {
                    // 搬 / 填内存的库函数：目的与源按（地址, 字节数）读写，不把地址留下。
                    self.memory_shapes.insert(operation_key(operation), shape);
                    self.memory_declared.insert(operation_key(operation), shape);
                    let pointers: Vec<i32> = if shape.fills {
                        vec![shape.destination]
                    } else {
                        vec![shape.destination, shape.source]
                    };
                    for pointer in pointers {
                        if let Some(at) =
                            self.frame_offset_value(operation.inputs[pointer as usize])
                        {
                            points.push(at);
                            if let Some(bytes) = shape.size.filter(|bytes| *bytes > 0) {
                                points.push(at + bytes);
                            }
                            anchors.push(at);
                            self.record_taken(
                                at,
                                shape.size.filter(|bytes| *bytes > 0).unwrap_or(UNKNOWN_EXTENT as i64),
                            );
                        }
                    }

                    continue;
                }

                for index in 0..operation.inputs.len() {
                    // 被调方的机器码不读的传参寄存器：里面留着什么都没有交出去。
                    if is_call
                        && self
                            .callbacks
                            .is_not_passed
                            .as_ref()
                            .is_some_and(|is_not_passed| is_not_passed(operation, index as i32))
                    {
                        self.not_passed
                            .entry(operation_key(operation))
                            .or_default()
                            .insert(index as i32);
                        continue;
                    }

                    let Some(offset) = self.frame_offset_value(operation.inputs[index]) else {
                        continue;
                    };

                    match operation.opcode {
                        MachineOpcode::Call | MachineOpcode::TailCall => {
                            let mut effect = self
                                .callbacks
                                .call_effects
                                .as_ref()
                                .and_then(|effects| effects(operation, index as i32, offset));
                            if effect.is_some_and(|effect| effect.1 <= 0) {
                                effect = None;
                            }

                            self.passed
                                .entry(operation_key(operation))
                                .or_default()
                                .push((index as i32, offset, effect));
                            points.push(offset);
                            if let Some((_, size)) =
                                effect.filter(|effect| effect.1 < UNKNOWN_EXTENT)
                            {
                                points.push(offset + size as i64);
                            }

                            anchors.push(offset);
                            self.record_taken(
                                offset,
                                effect
                                    .and_then(|(_, size)| {
                                        (size < UNKNOWN_EXTENT && size > 0).then_some(size as i64)
                                    })
                                    .unwrap_or(UNKNOWN_EXTENT as i64),
                            );
                        }
                        MachineOpcode::Store
                            if site.is_some()
                                && index >= site.as_ref().unwrap().values.len()
                                && self.lanes.contains_key(&operation_key(operation)) =>
                        {
                            // 就是这次帧访问的地址：不算取地址。
                        }
                        MachineOpcode::Load
                            if site.is_some()
                                && self.lanes.contains_key(&operation_key(operation)) =>
                        {
                            // 就是这次帧访问的地址：不算取地址。
                        }
                        MachineOpcode::Load | MachineOpcode::Store => {
                            // 被当成值写进内存，或是一次说不清落点的访问的基址。
                            anchors.push(offset);
                            self.record_taken(offset, UNKNOWN_EXTENT as i64);
                        }
                        _ => {
                            // 线性运算出来的还是帧地址，看它自己被怎么用；别的运算把地址变成了说不清的值。
                            if operation.outputs.is_empty()
                                || operation
                                    .outputs
                                    .iter()
                                    .any(|output| self.frame_offset_value(*output).is_none())
                            {
                                anchors.push(offset);
                                self.record_taken(offset, UNKNOWN_EXTENT as i64);
                            }
                        }
                    }
                }

                for phi_input in operation.phi_inputs.iter() {
                    if let Some(joined) = self.frame_offset_value(phi_input.value) {
                        anchors.push(joined);
                        self.record_taken(joined, UNKNOWN_EXTENT as i64);
                    }
                }
            }
        }
        {
            let __now = std::time::Instant::now();
            C_PREP_OPS.add_nanos(__now.duration_since(__mark).as_nanos() as u64);
            __mark = __now;
        }
        points.sort_unstable();
        points.dedup();
        if points.len() < 2 {
            return false;
        }

        for point in &self.extra_points {
            points.push(*point);
        }
        points.sort_unstable();
        points.dedup();
        anchors.sort_unstable();
        anchors.dedup();

        // 出参区窗口：调用时 sp 在静态帧上（入口 sp + s）时，被调方读得到的栈传实参在 [s, s + n)。
        let low = points[0];
        let high = *points.last().unwrap();
        {
            let __now = std::time::Instant::now();
            C_PREP_SITES.add_nanos(__now.duration_since(__mark).as_nanos() as u64);
            __mark = __now;
        }
        let stack_at_calls = self.stack_at_calls_map();
        {
            let __now = std::time::Instant::now();
            C_PREP_STACK.add_nanos(__now.duration_since(__mark).as_nanos() as u64);
            __mark = __now;
        }
        for (call_key, stack) in stack_at_calls {
            let (start, end) = {
                let Some(call) = self.operation_by_key(call_key) else {
                    continue;
                };
                let start: i64 = match stack {
                    Some(pointer) => {
                        let form = self.facts.form_of(pointer);
                        match self.frame_offset_form(&form) {
                            Some(offset) => offset,
                            // 动态栈指针：出参区在 alloca 之下，经它摆的帧地址在存储处就按「流出去了」算。
                            None => continue,
                        }
                    }
                    None => low,
                };

                let end: i64 = match self
                    .callbacks
                    .stack_argument_bytes
                    .as_ref()
                    .and_then(|bytes| bytes(call))
                {
                    Some(bytes) => start + bytes as i64,
                    None => anchors
                        .get(anchors.partition_point(|anchor| *anchor < start))
                        .copied()
                        .unwrap_or(high),
                };
                (start, end)
            };

            let start = std::cmp::max(start, low);
            let end = std::cmp::min(end, high);
            if end > start {
                self.windows.insert(call_key, (start, end));
                points.push(start);
                points.push(end);
            }
        }

        points.sort_unstable();
        points.dedup();
        {
            let __now = std::time::Instant::now();
            C_PREP_WINDOWS.add_nanos(__now.duration_since(__mark).as_nanos() as u64);
        }

        let block_count = self.facts.method().blocks.len() as i64;
        if block_count * ((points.len() as i64) - 1) > MAXIMUM_WORK {
            let max_atoms = MAXIMUM_WORK / std::cmp::max(1, block_count);
            if max_atoms < 1 {
                return false;
            }

            let max_points = (max_atoms + 1) as usize;
            let mut prioritized: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
            prioritized.insert(low);
            prioritized.insert(high);
            for anchor in anchors.iter() {
                if *anchor >= low && *anchor <= high {
                    prioritized.insert(*anchor);
                }
            }

            for (start, end) in self.windows.values() {
                if *start >= low && *start <= high {
                    prioritized.insert(*start);
                }
                if *end >= low && *end <= high {
                    prioritized.insert(*end);
                }
            }

            if prioritized.len() <= max_points {
                let all: Vec<i64> = points.iter().copied().collect();
                let budget = max_points - prioritized.len();
                if budget > 0 && all.len() > prioritized.len() {
                    let step = f64::max(1.0, (all.len() as f64 - 1.0) / max_points as f64);
                    let mut cursor = step;
                    while cursor < (all.len() - 1) as f64 && prioritized.len() < max_points {
                        prioritized.insert(all[cursor as usize]);
                        cursor += step;
                    }
                }

                points.clear();
                points.extend(prioritized.iter().copied());
            } else {
                let source: Vec<i64> = prioritized.into_iter().collect();
                let mut reduced: std::collections::BTreeSet<i64> =
                    std::collections::BTreeSet::new();
                reduced.insert(low);
                reduced.insert(high);
                let interior_budget = max_points.saturating_sub(2);
                if interior_budget > 0 {
                    for index in 0..interior_budget {
                        let idx = 1 + ((index as i64) * (source.len() as i64 - 2)
                            / interior_budget as i64) as usize;
                        reduced.insert(source[idx]);
                    }
                }

                points.clear();
                points.extend(reduced.iter().copied());
            }

            self.coarsened = true;
        }

        self.coalesce_taken();
        self.boundaries = points.iter().copied().collect();
        block_count * ((self.boundaries.len() as i64) - 1) <= MAXIMUM_WORK
    }

    fn coalesce_taken(&mut self) {
        if self.taken.len() <= 1 {
            return;
        }

        self.taken
            .sort_by(|left, right| left.0.cmp(&right.0).then(left.1.cmp(&right.1)));
        let mut write_index = 0usize;
        for index in 1..self.taken.len() {
            let current = self.taken[index];
            let last = self.taken[write_index];
            if current.0 <= last.1 {
                self.taken[write_index] = (last.0, std::cmp::max(last.1, current.1));
            } else {
                write_index += 1;
                self.taken[write_index] = current;
            }
        }
        self.taken.truncate(write_index + 1);
    }

    /// 每次调用时 sp 是哪颗值（那一刻栈顶在哪）。
    fn stack_at_calls_map(&mut self) -> IndexMap<usize, Option<SsaValueId>> {
        if let Some(cached) = self.stack_at_calls.clone() {
            return cached;
        }
        let computed = self.compute_stack_at_calls();
        self.stack_at_calls = Some(computed.clone());
        computed
    }

    fn compute_stack_at_calls(&self) -> IndexMap<usize, Option<SsaValueId>> {
        let method = self.facts.method();
        let mut entry: Option<SsaValueId> = None;
        for value in method.values.values() {
            if self.abi.is_stack_pointer_register(value.variable.as_ref())
                && self.facts.definition_of(value.id).is_none()
                && self
                    .facts
                    .form_of(value.id)
                    .try_single_root()
                    .is_some_and(|(root, offset)| {
                        offset == 0 && root.kind == OriginRootKind::EntryStack
                    })
            {
                entry = Some(value.id);
                break;
            }
        }

        let mut exits: IndexMap<BlockId, Option<SsaValueId>> = IndexMap::default();
        let mut result: IndexMap<usize, Option<SsaValueId>> = IndexMap::default();
        let mut pending: std::collections::BTreeSet<i32> =
            method.blocks.keys().map(|id| id.0).collect();
        let max_steps = std::cmp::max(16, method.blocks.len() * 16);
        let mut steps = 0usize;
        while !pending.is_empty() && steps < max_steps {
            steps += 1;
            let id_value = *pending.iter().next().expect("pending non-empty");
            pending.remove(&id_value);
            let id = BlockId(id_value);
            let Some(block) = method.blocks.get(&id) else {
                continue;
            };

            let mut current: Option<SsaValueId> = if id == method.entry_block {
                entry
            } else {
                None
            };
            if current.is_none() {
                // 校验所有已到达前驱的 sp 一致性：不同前驱带着不同栈深汇合时保守置 null。
                let mut agreed = false;
                for predecessor in block.predecessors.iter() {
                    let Some(known) = exits.get(predecessor).copied() else {
                        continue;
                    };

                    let Some(known_value) = known else {
                        current = None;
                        break;
                    };

                    if !agreed {
                        current = Some(known_value);
                        agreed = true;
                    } else if current != Some(known_value) {
                        current = None;
                        break;
                    }
                }
            }

            for operation in block.operations.iter() {
                if matches!(
                    operation.opcode,
                    MachineOpcode::Call | MachineOpcode::TailCall
                ) {
                    result.insert(operation_key(operation), current);
                }

                for output in operation.outputs.iter() {
                    if method.values.get(output).is_some_and(|described| {
                        self.abi
                            .is_stack_pointer_register(described.variable.as_ref())
                    }) {
                        current = Some(*output);
                    }
                }

                // 数据流上死掉的 sp 写（墓碑上记着写进去的那颗值）。
                if let Some(written) = self.facts.stack_pointer_written_by(operation) {
                    current = Some(written);
                }
            }

            if exits.get(&id).copied() != Some(current) {
                exits.insert(id, current);
                for successor in block.successors.iter() {
                    pending.insert(successor.0);
                }
            }
        }

        result
    }

    /// 出参区里调用前现摆的几格，限 sp 被挪到运行期栈块之下的情形。
    pub fn outgoing_stores_below_blocks(&self, call: &SsaOperation) -> Option<Vec<OutgoingStore>> {
        let stack_map = self.stack_at_calls_map_cached();
        let pointer = stack_map.get(&operation_key(call)).copied().flatten()?;
        let home = self.facts.block_of(call)?;

        let top = self.resolve(&self.facts.form_of(pointer));
        let top_kind = self.facts.classify(&top).kind;
        let fixed_frame = self.frame_offset_form(&top).is_some();
        if !matches!(top_kind, AddressKind::StackRegion | AddressKind::Frame) {
            return None;
        }

        // 写进 sp 的那颗值是怎么算出来的：穿过纯拷贝找到那条加 / 减。
        let mut computed = pointer;
        for _hops in 0..8 {
            match self.facts.definition_of(computed) {
                Some((definition, _))
                    if definition.opcode == MachineOpcode::Copy && definition.inputs.len() == 1 =>
                {
                    computed = definition.inputs[0];
                }
                _ => break,
            }
        }

        // `sub sp, 栈地址, #n`，或带写回的存储。
        let (moved, _) = self.facts.definition_of(computed)?;
        if !matches!(
            moved.opcode,
            MachineOpcode::Subtract | MachineOpcode::Add | MachineOpcode::Store
        ) {
            return None;
        }

        if fixed_frame {
            let moved_block = self.facts.block_of(moved)?;
            if moved_block != home {
                return None;
            }
        }

        // 挪之前的栈顶：那条指令的操作数里有一个栈地址，正好比挪之后的 sp 高一个正的常数。
        let mut extent: i64 = 0;
        let pointer_bits = self.abi.pointer_bits();
        for input in moved.inputs.iter() {
            let above = self.resolve(&self.facts.form_of(*input));
            if above.width() == pointer_bits
                && above.width() == top.width()
                && matches!(
                    self.facts.classify(&above).kind,
                    AddressKind::StackRegion | AddressKind::Frame
                )
                && (!fixed_frame
                    || self
                        .frame_offset_form(&above)
                        .is_some_and(|offset| offset < 0))
                && above.minus(&top).is_constant()
                && above.minus(&top).constant() > 0
                && above.minus(&top).constant() <= 4096
            {
                extent = above.minus(&top).constant();
            }
        }

        if extent == 0 {
            return None;
        }

        let operations = &self.facts.method().blocks[&home].operations;
        let position = operations
            .iter()
            .position(|operation| operation_key(operation) == operation_key(call))?;
        let mut found: IndexMap<i64, OutgoingStore> = IndexMap::default();
        for index in (0..position).rev() {
            let operation = &operations[index];
            if matches!(
                operation.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall
            ) {
                break;
            }

            let Some(site) = self.facts.site_of_operation(operation) else {
                continue;
            };
            if site.size <= 0 || site.values.is_empty() || site.size % site.values.len() as i32 != 0
            {
                continue;
            }
            let resolved_address = self.resolve(&site.address);
            if resolved_address.width() != top.width() {
                continue;
            }
            let delta_form = resolved_address.minus(&top);
            if !delta_form.is_constant() {
                continue;
            }
            let start = delta_form.constant();
            if start < 0 || start + site.size as i64 > extent {
                continue;
            }

            let width = site.size / site.values.len() as i32;
            for lane in 0..site.values.len() {
                let offset = start + lane as i64 * width as i64;
                // 靠后的写已经记下的那几个字节不再被靠前的写盖。
                let overlaps_existing = found.values().any(|known| {
                    known.offset < offset + width as i64
                        && offset < known.offset + known.width as i64
                });
                if !overlaps_existing {
                    found.insert(
                        offset,
                        OutgoingStore {
                            offset,
                            width,
                            store: operation.clone(),
                            lane: lane as i32,
                            value: site.values[lane],
                        },
                    );
                }
            }
        }

        Some(found.into_values().collect())
    }

    fn stack_at_calls_map_cached(&self) -> IndexMap<usize, Option<SsaValueId>> {
        // stack_at_calls is computed in Prepare; recompute cheaply if absent
        // (query-time calls go through the cached map built during Prepare).
        match &self.stack_at_calls {
            Some(map) => map.clone(),
            None => self.compute_stack_at_calls(),
        }
    }

    /// 值的线性形正好是 `入口 sp + c`：c；否则为空。
    fn frame_offset_value(&self, value: SsaValueId) -> Option<i64> {
        let described = self.facts.method().values.get(&value)?;
        if described.width == self.abi.pointer_bits() && described.constant.is_none() {
            self.frame_offset_form(&self.facts.form_of(value))
        } else {
            None
        }
    }

    fn frame_offset_form(&self, form: &LinearForm) -> Option<i64> {
        let classified = self.facts.classify(form);
        if classified.kind == AddressKind::Frame {
            Some(classified.offset)
        } else {
            None
        }
    }

    /// 地址落在动态栈区（alloca 块、挪过 sp 之后的出参区）。
    fn is_dynamic(&self, form: &LinearForm) -> bool {
        if form.width() != self.abi.pointer_bits() {
            return false;
        }

        for stack in &self.dynamic_stacks {
            let contained = stack
                .terms()
                .iter()
                .all(|(root, coefficient)| form.terms().get(root) == Some(coefficient));
            if contained {
                return true;
            }
        }

        false
    }

    /// 这条读 / 写访问的帧字节。
    fn lanes_of(&self, operation: &SsaOperation) -> Option<Arc<[Lane]>> {
        self.lanes
            .get(&operation_key(operation))
            .cloned()
            .or_else(|| self.exact_lanes.get(&operation_key(operation)).cloned())
    }

    /// 这颗值必然等于 `入口 sp + c`。
    fn exact_of_value(&self, value: SsaValueId) -> Option<i64> {
        let described = self.facts.method().values.get(&value)?;
        if described.width == self.abi.pointer_bits() && described.constant.is_none() {
            self.exact_of(&self.facts.form_of(value))
        } else {
            None
        }
    }

    fn exact_of(&self, form: &LinearForm) -> Option<i64> {
        self.frame_offset_form(form).or_else(|| {
            match self.evaluate(form, &self.exact_roots, &self.constant_roots, None, 0) {
                (1, value) => Some(value),
                _ => None,
            }
        })
    }

    /// 线性形在给定的事实下必然等于什么。0：说不出；1：`入口 sp + value`；2：还没定；3：常数 value。
    fn evaluate(
        &self,
        form: &LinearForm,
        exact: &IndexMap<OriginRoot, i64>,
        constants: &IndexMap<OriginRoot, i64>,
        refuted: Option<&IndexSet<OriginRoot>>,
        depth: i32,
    ) -> (i32, i64) {
        let mut value: i64 = form.constant();
        let mut frame = false;
        let mut pending = false;
        for (root, coefficient) in form.terms().iter() {
            let (verdict, held): (i32, i64) = match root.kind {
                OriginRootKind::EntryStack => (1, 0),
                OriginRootKind::Phi | OriginRootKind::Memory => {
                    if let Some(held) = exact.get(root) {
                        (1, *held)
                    } else if let Some(held) = constants.get(root) {
                        (3, *held)
                    } else if refuted.is_none() || refuted.is_some_and(|set| set.contains(root)) {
                        (0, 0)
                    } else {
                        (2, 0)
                    }
                }
                OriginRootKind::SignExtended | OriginRootKind::ZeroExtended if depth < 8 => {
                    let source = self.facts.form_of(root.value);
                    if source.width() > 0 && source.width() < self.abi.pointer_bits() {
                        let (mut verdict, mut held) =
                            self.evaluate(&source, exact, constants, refuted, depth + 1);
                        if verdict == 1 {
                            verdict = 0;
                        } else if verdict == 3 && root.kind == OriginRootKind::ZeroExtended {
                            held &= (1i64 << source.width()) - 1;
                        }
                        (verdict, held)
                    } else {
                        (0, 0)
                    }
                }
                _ => (0, 0),
            };

            match verdict {
                0 => return (0, 0),
                2 => pending = true,
                1 => {
                    if frame || *coefficient != 1 || form.width() != self.abi.pointer_bits() {
                        return (0, 0);
                    }
                    frame = true;
                    value = value.wrapping_add(held);
                }
                _ => {
                    value = value.wrapping_add(coefficient.wrapping_mul(held));
                }
            }
        }

        if pending {
            return (2, value);
        }

        if frame {
            return (1, value);
        }

        (3, LinearForm::const_value(value, form.width()).constant())
    }

    /// 这颗值可能是一个指向静态帧的地址（正好是帧地址的也算）。
    fn tainted_value(&self, value: SsaValueId) -> bool {
        !self.targets_of_value(value).is_empty()
    }

    fn tainted_form(&self, form: &LinearForm) -> bool {
        !self.targets_of_form(form, &self.root_targets).is_empty()
    }

    /// 这颗值可能等于哪些帧地址。
    fn targets_of_value(&self, value: SsaValueId) -> TargetSet {
        let described = self.facts.method().values.get(&value);
        if described.is_some_and(|described| described.constant.is_none()) {
            let form = self.facts.form_of(value);
            self.targets_of_form(&form, &self.root_targets)
        } else {
            TargetSet::none()
        }
    }

    /// 线性形可能等于哪些帧地址。
    fn targets_of_form(
        &self,
        form: &LinearForm,
        roots: &IndexMap<OriginRoot, TargetSet>,
    ) -> TargetSet {
        if form.is_constant() {
            return TargetSet::none();
        }

        if let Some((single, offset)) = form.try_single_root() {
            let set = self.root_targets(single, form, roots);
            return if set.is_empty() || set.is_any() {
                set
            } else if form.width() == self.abi.pointer_bits() {
                set.shift(offset)
            } else {
                TargetSet::any()
            };
        }

        for (root, _) in form.terms().iter() {
            if !self.root_targets(*root, form, roots).is_empty() {
                return TargetSet::any();
            }
        }

        TargetSet::none()
    }

    fn root_targets(
        &self,
        root: OriginRoot,
        within: &LinearForm,
        roots: &IndexMap<OriginRoot, TargetSet>,
    ) -> TargetSet {
        match root.kind {
            OriginRootKind::EntryStack => {
                if self.is_dynamic(within) {
                    TargetSet::none()
                } else {
                    TargetSet::of(0)
                }
            }
            OriginRootKind::SignExtended | OriginRootKind::ZeroExtended => {
                let described = self.facts.method().values.get(&root.value);
                if described.is_some_and(|described| described.constant.is_none())
                    && !self
                        .targets_of_form(&self.facts.form_of(root.value), roots)
                        .is_empty()
                {
                    TargetSet::any()
                } else {
                    TargetSet::none()
                }
            }
            _ => roots.get(&root).cloned().unwrap_or_else(TargetSet::none),
        }
    }

    fn retained_at_operation(&self, operation: &SsaOperation) -> bool {
        !self.flow_only && self.retained_at.contains(&operation_key(operation))
    }

    fn close_targets_flow(&mut self) {
        self.close_targets();
    }

    /// 「必然等于什么」：必然等于哪个帧地址（`_exactRoots`），或必然等于哪个常数（`_constantRoots`）。
    fn close_exact(&mut self) {
        let mut exact: IndexMap<OriginRoot, i64> = IndexMap::default();
        let mut constants: IndexMap<OriginRoot, i64> = IndexMap::default();
        let mut refuted: IndexSet<OriginRoot> = IndexSet::default();

        let mut changed = true;
        while changed {
            changed = false;
            let method = self.facts.method_arc();
            for (block_id, block) in &method.blocks {
                let mut state: Option<State> = if self.solved {
                    self.entry
                        .get(*block_id)
                        .map(|state| state.clone_state())
                } else {
                    None
                };
                for operation in block.operations.iter() {
                    match operation.opcode {
                        MachineOpcode::Phi => {
                            for output in operation.outputs.iter().copied() {
                                let root = OriginRoot {
                                    kind: OriginRootKind::Phi,
                                    value: output,
                                };
                                if refuted.contains(&root) {
                                    continue;
                                }

                                let width = self
                                    .facts
                                    .method()
                                    .values
                                    .get(&output)
                                    .map(|joined| joined.width)
                                    .unwrap_or(64);
                                let mut agreed: Option<(i32, i64)> = None;
                                let mut refute = operation.phi_inputs.is_empty();
                                if !refute {
                                    for input in operation.phi_inputs.iter() {
                                        let (verdict, held) = self.probe(
                                            input.value,
                                            width,
                                            &exact,
                                            &constants,
                                            &refuted,
                                        );
                                        if verdict == 0
                                            || (verdict != 2
                                                && agreed
                                                    .is_some_and(|other| other != (verdict, held)))
                                        {
                                            refute = true;
                                            break;
                                        }

                                        if verdict != 2 {
                                            agreed = Some((verdict, held));
                                        }
                                    }
                                }

                                let (verdict, value) = if refute {
                                    (0, 0)
                                } else {
                                    agreed.unwrap_or((2, 0))
                                };
                                changed |= Self::settle(
                                    root,
                                    verdict,
                                    value,
                                    &mut exact,
                                    &mut constants,
                                    &mut refuted,
                                );
                            }
                        }
                        MachineOpcode::Load => {
                            let site = self.facts.site_of_operation(operation);
                            let (lane_verdict, lanes) = match &site {
                                Some(site) => {
                                    self.probe_lanes(site, &exact, &constants, &refuted)
                                }
                                None => (0, None),
                            };
                            for output in operation.outputs.iter().copied() {
                                let root = OriginRoot {
                                    kind: OriginRootKind::Memory,
                                    value: output,
                                };
                                if refuted.contains(&root) {
                                    continue;
                                }

                                let index = site
                                    .as_ref()
                                    .and_then(|site| {
                                        site.values.iter().position(|value| *value == output)
                                    })
                                    .map(|index| index as i32)
                                    .unwrap_or(-1);
                                let mut verdict = 0;
                                let mut value: i64 = 0;
                                if state.is_some() && lane_verdict == 2 && index >= 0 {
                                    verdict = 2;
                                } else if let Some(state) = &state
                                    && lane_verdict == 1
                                    && let Some(lanes) = &lanes
                                    && index >= 0
                                    && (index as usize) < lanes.len()
                                    && let Some(loaded) =
                                        self.facts.method().values.get(&output)
                                {
                                    let lane = &lanes[index as usize];
                                    let lane_bits = ((lane.end - lane.start) * 8) as i32;
                                    if loaded.width == lane_bits {
                                        let (v, held) = self.stored_probe(
                                            state,
                                            lane,
                                            &exact,
                                            &constants,
                                            &refuted,
                                        );
                                        verdict = v;
                                        value = held;
                                    } else if loaded.width > lane_bits
                                        && matches!(lane_bits, 8 | 16 | 32)
                                    {
                                        let (mut v, held) = self.stored_probe(
                                            state,
                                            lane,
                                            &exact,
                                            &constants,
                                            &refuted,
                                        );
                                        if v == 1 {
                                            v = 0;
                                        } else if v == 3 {
                                            let mnemonic = site.as_ref().and_then(|site| {
                                                ssa_attribute(&site.operation, "mnemonic")
                                            });
                                            let signed_attr = site.as_ref().is_some_and(|site| {
                                                ssa_attribute(&site.operation, "signedness")
                                                    .is_some_and(|value| {
                                                        value.eq_ignore_ascii_case("signed")
                                                    })
                                            });
                                            let is_signed = signed_attr
                                                || mnemonic.is_some_and(|mnemonic| {
                                                    mnemonic
                                                        .to_ascii_lowercase()
                                                        .starts_with("ldrs")
                                                        || mnemonic.eq_ignore_ascii_case("ldpsw")
                                                });
                                            value = if is_signed {
                                                LinearForm::const_value(held, loaded.width)
                                                    .constant()
                                            } else {
                                                LinearForm::const_value(
                                                    held & ((1i64 << lane_bits) - 1),
                                                    loaded.width,
                                                )
                                                .constant()
                                            };
                                        }
                                        verdict = v;
                                    }
                                }

                                changed |= Self::settle(
                                    root,
                                    verdict,
                                    value,
                                    &mut exact,
                                    &mut constants,
                                    &mut refuted,
                                );
                            }
                        }
                        _ => {}
                    }

                    if let Some(state) = &mut state {
                        self.transfer(operation, state, false);
                    }
                }
            }
        }

        self.exact_roots = exact;
        self.constant_roots = constants;
        let exact_roots = self.exact_roots.clone();
        let constant_roots = self.constant_roots.clone();
        let mut indirect: IndexMap<usize, Arc<[Lane]>> = IndexMap::default();
        for site in self.facts.sites().to_vec() {
            if !self.lanes.contains_key(&site.key) {
                let (verdict, lanes) =
                    self.probe_lanes(&site, &exact_roots, &constant_roots, &refuted);
                if verdict == 1 && let Some(lanes) = lanes {
                    indirect.insert(site.key, lanes);
                }
            }
        }

        self.exact_lanes = indirect;

        // 搬 / 填内存的调用：字节数不是字面常数、却必然等于某个常数时，就是那个常数。
        let declared: Vec<(usize, FrameMemoryCall)> = self
            .memory_declared
            .iter()
            .map(|(key, shape)| (*key, *shape))
            .collect();
        for (call_key, declared_shape) in declared {
            let mut size = declared_shape.size;
            if size.is_none()
                && declared_shape.count >= 0
                && let Some(call) = self.operation_by_key(call_key).cloned()
                && (declared_shape.count as usize) < call.inputs.len()
            {
                let form = self
                    .facts
                    .form_of(call.inputs[declared_shape.count as usize]);
                let (verdict, bytes) = self.evaluate(&form, &exact_roots, &constant_roots, None, 0);
                if verdict == 3 && bytes >= 0 {
                    size = Some(bytes);
                }
            }

            self.memory_shapes.insert(
                call_key,
                FrameMemoryCall {
                    size,
                    ..declared_shape
                },
            );
        }
    }

    fn probe(
        &self,
        value: SsaValueId,
        width: i32,
        exact: &IndexMap<OriginRoot, i64>,
        constants: &IndexMap<OriginRoot, i64>,
        refuted: &IndexSet<OriginRoot>,
    ) -> (i32, i64) {
        if !self.facts.method().values.contains_key(&value) {
            return (0, 0);
        }
        let form = self.facts.form_as(value, width);
        self.evaluate(&form, exact, constants, Some(refuted), 0)
    }

    fn probe_lanes(
        &self,
        site: &MemorySite,
        exact: &IndexMap<OriginRoot, i64>,
        constants: &IndexMap<OriginRoot, i64>,
        refuted: &IndexSet<OriginRoot>,
    ) -> (i32, Option<Arc<[Lane]>>) {
        if let Some(direct) = self.lanes.get(&site.key) {
            return (1, Some(direct.clone()));
        }

        if self.frame_offset_form(&site.address).is_some()
            || site.size <= 0
            || site.values.is_empty()
            || site.size % site.values.len() as i32 != 0
        {
            return (0, None);
        }

        let (verdict, at) = self.evaluate(&site.address, exact, constants, Some(refuted), 0);
        if verdict == 2 {
            return (2, None);
        }
        if verdict != 1 {
            return (0, None);
        }

        let width = site.size / site.values.len() as i32;
        let lanes: Vec<Lane> = site
            .values
            .iter()
            .enumerate()
            .map(|(index, value)| Lane {
                start: at + index as i64 * width as i64,
                end: at + (index as i64 + 1) * width as i64,
                value: Some(*value),
            })
            .collect();
        (1, Some(Arc::from(lanes)))
    }

    /// 一格帧上那一刻的内容：0 说不清；1 必然是帧地址 value；2 还没定；3 必然是常数 value。
    fn stored_probe(
        &self,
        state: &State,
        lane: &Lane,
        exact: &IndexMap<OriginRoot, i64>,
        constants: &IndexMap<OriginRoot, i64>,
        refuted: &IndexSet<OriginRoot>,
    ) -> (i32, i64) {
        let bits = ((lane.end - lane.start) * 8) as i32;
        let mut agreed: Option<(i32, i64)> = None;
        let mut pending = false;
        for atom in 0..self.boundaries.len().saturating_sub(1) {
            if self.boundaries[atom] >= lane.end {
                break;
            }
            if self.boundaries[atom + 1] <= lane.start {
                continue;
            }

            for id in state.atoms[atom].iter() {
                let definition = &self.definitions[*id as usize];
                let Some(stored) = definition.value else {
                    return (0, 0);
                };
                if definition.kind != FrameDefinitionKind::Store
                    || definition.start > lane.start
                    || definition.end < lane.end
                {
                    return (0, 0);
                }

                let (verdict, held): (i32, i64);
                if definition.start == lane.start && definition.end == lane.end {
                    let (v, h) = self.probe(stored, bits, exact, constants, refuted);
                    verdict = v;
                    held = h;
                } else {
                    let store_bytes = definition.end - definition.start;
                    if store_bytes <= 0 || store_bytes > 8 {
                        return (0, 0);
                    }
                    let store_bits = (store_bytes * 8) as i32;
                    let (v, raw_held) = self.probe(stored, store_bits, exact, constants, refuted);
                    if v == 1 {
                        // 帧地址指针不能按子字节切片。
                        return (0, 0);
                    }
                    if v == 3 {
                        let byte_shift = if self.abi.is_little_endian() {
                            lane.start - definition.start
                        } else {
                            definition.end - lane.end
                        };
                        let shifted = (raw_held as u64) >> (byte_shift * 8);
                        held = LinearForm::const_value(shifted as i64, bits).constant();
                        verdict = 3;
                    } else {
                        held = 0;
                        verdict = v;
                    }
                }

                if verdict == 0
                    || (verdict != 2 && agreed.is_some_and(|other| other != (verdict, held)))
                {
                    return (0, 0);
                }

                if verdict == 2 {
                    pending = true;
                } else {
                    agreed = Some((verdict, held));
                }
            }
        }

        match agreed {
            Some((verdict, held)) => (verdict, held),
            None => {
                if pending {
                    (2, 0)
                } else {
                    (0, 0)
                }
            }
        }
    }

    fn settle(
        root: OriginRoot,
        verdict: i32,
        value: i64,
        exact: &mut IndexMap<OriginRoot, i64>,
        constants: &mut IndexMap<OriginRoot, i64>,
        refuted: &mut IndexSet<OriginRoot>,
    ) -> bool {
        if verdict == 0 {
            refuted.insert(root);
            exact.shift_remove(&root);
            constants.shift_remove(&root);
            return true;
        }

        if verdict == 2 || exact.contains_key(&root) || constants.contains_key(&root) {
            return false;
        }

        if verdict == 1 {
            exact.insert(root, value);
        } else {
            constants.insert(root, value);
        }
        true
    }

    /// 「可能等于哪些帧地址」从头闭合到不动。
    fn close_targets(&mut self) {
        self.root_targets.clear();
        self.copied_targets.clear();
        self.frame_holds = false;
        self.dynamic_holds = false;

        let mut changed = true;
        while changed {
            C_CLOSE_TARGET_ITERS.count();
            changed = false;
            let method = self.facts.method_arc();
            for (block_id, block) in &method.blocks {
                let mut state: Option<State> = if self.solved {
                    self.entry
                        .get(*block_id)
                        .map(|state| state.clone_state())
                } else {
                    None
                };
                for operation in block.operations.iter() {
                    match operation.opcode {
                        MachineOpcode::Phi => {
                            let mut joined = TargetSet::none();
                            for input in operation.phi_inputs.iter() {
                                joined = joined.union(&self.targets_of_value(input.value));
                            }

                            for output in operation.outputs.iter().copied() {
                                let root = OriginRoot {
                                    kind: OriginRootKind::Phi,
                                    value: output,
                                };
                                changed |= self.add_target(root, joined.clone());
                            }
                        }
                        MachineOpcode::Load => {
                            let site = self.facts.site_of_operation(operation);
                            for output in operation.outputs.iter().copied() {
                                let targets = self.loaded_targets(
                                    operation,
                                    site.as_ref(),
                                    output,
                                    state.as_ref(),
                                );
                                let root = OriginRoot {
                                    kind: OriginRootKind::Memory,
                                    value: output,
                                };
                                changed |= self.add_target(root, targets);
                            }
                        }
                        MachineOpcode::Store => {
                            let site = self.facts.site_of_operation(operation);
                            let holds = match &site {
                                None => operation
                                    .inputs
                                    .iter()
                                    .any(|input| self.tainted_value(*input)),
                                Some(site) => {
                                    site.values.iter().any(|value| self.tainted_value(*value))
                                }
                            };
                            if holds {
                                let is_dynamic_site = site.as_ref().is_some_and(|site| {
                                    self.lanes_of(operation).is_none()
                                        && self.frame_offset_form(&site.address).is_none()
                                        && self.is_dynamic(&site.address)
                                });
                                if is_dynamic_site {
                                    if !self.dynamic_holds {
                                        changed = true;
                                    }
                                    self.dynamic_holds = true;
                                } else if site.is_none()
                                    || self.lanes_of(operation).is_some()
                                    || self
                                        .frame_offset_form(&site.as_ref().unwrap().address)
                                        .is_some()
                                    || site
                                        .as_ref()
                                        .is_some_and(|site| self.tainted_form(&site.address))
                                {
                                    if !self.frame_holds {
                                        changed = true;
                                    }
                                    self.frame_holds = true;
                                }
                            }
                        }
                        MachineOpcode::Call | MachineOpcode::TailCall => {
                            let op_key = operation_key(operation);
                            if let Some(shape) = self.memory_shapes.get(&op_key).copied() {
                                // 搬进来的内容：源在帧上看那一刻源上存着什么；源在帧外，地址流出去之后才可能搬回。
                                if !shape.fills
                                    && shape.source >= 0
                                    && (shape.source as usize) < operation.inputs.len()
                                {
                                    let source = operation.inputs[shape.source as usize];
                                    let mut held = if self.retained_at_operation(operation) {
                                        TargetSet::any()
                                    } else {
                                        TargetSet::none()
                                    };
                                    let from = match self.exact_of_value(source) {
                                        Some(at) => TargetSet::of(at),
                                        None => self.targets_of_value(source),
                                    };
                                    if from.is_any() {
                                        held = held.union(&if self.frame_holds
                                            || (!self.flow_only && self.any_clobber)
                                        {
                                            TargetSet::any()
                                        } else {
                                            TargetSet::none()
                                        });
                                    } else if let Some(state) = &state {
                                        for start in from.offsets() {
                                            let end = shape
                                                .size
                                                .filter(|bytes| *bytes > 0)
                                                .map(|bytes| start + bytes)
                                                .unwrap_or_else(|| self.high());
                                            held =
                                                held.union(&self.cell_targets(state, *start, end));
                                        }
                                    }

                                    if !held.is_empty() {
                                        let old = self
                                            .copied_targets
                                            .get(&op_key)
                                            .cloned()
                                            .unwrap_or_else(TargetSet::none);
                                        let merged = old.union(&held);
                                        if merged != old {
                                            self.copied_targets.insert(op_key, merged);
                                            changed = true;
                                        }
                                    }
                                }
                            } else {
                                // 调用之后只有结果寄存器里有值；x0 / x1 里可能是它拿到的帧地址之一。
                                let returned = if self.flow_only {
                                    TargetSet::none()
                                } else {
                                    self.returned_targets(operation, state.as_ref())
                                };
                                if !returned.is_empty() {
                                    for value in operation
                                        .outputs
                                        .iter()
                                        .copied()
                                        .chain(operation.kills.iter().copied())
                                        .collect::<Vec<_>>()
                                    {
                                        let described = self.facts.method().values.get(&value);
                                        let register_ok = described.is_some_and(|described| {
                                            self.facts.is_return_register(&described.variable)
                                                && self
                                                    .facts
                                                    .is_general_purpose_register(&described.variable)
                                        });
                                        let not_address = described.is_some_and(|described| {
                                            self.callbacks
                                                .result_is_not_an_address
                                                .as_ref()
                                                .is_some_and(|check| {
                                                    check(operation, &described.variable)
                                                })
                                        });
                                        if register_ok && !not_address {
                                            let root = OriginRoot {
                                                kind: OriginRootKind::Call,
                                                value,
                                            };
                                            changed |= self.add_target(root, returned.clone());
                                        }
                                    }
                                }
                            }
                        }
                        MachineOpcode::Select => {
                            let mut either = TargetSet::none();
                            for input in operation.inputs.iter() {
                                either = either.union(&self.targets_of_value(*input));
                            }

                            for output in operation.outputs.iter().copied() {
                                let root = OriginRoot {
                                    kind: OriginRootKind::Select,
                                    value: output,
                                };
                                changed |= self.add_target(root, either.clone());
                            }
                        }
                        _ => {
                            if !operation.outputs.is_empty()
                                && operation
                                    .inputs
                                    .iter()
                                    .any(|input| self.tainted_value(*input))
                            {
                                for output in operation.outputs.iter().copied() {
                                    let root = OriginRoot {
                                        kind: OriginRootKind::Computed,
                                        value: output,
                                    };
                                    changed |= self.add_target(root, TargetSet::any());
                                }
                            }
                        }
                    }

                    if let Some(state) = &mut state {
                        self.transfer(operation, state, false);
                    }
                }
            }
        }
    }

    fn add_target(&mut self, root: OriginRoot, set: TargetSet) -> bool {
        if set.is_empty() {
            return false;
        }

        let old = self
            .root_targets
            .get(&root)
            .cloned()
            .unwrap_or_else(TargetSet::none);
        let merged = old.union(&set);
        if merged == old {
            return false;
        }

        self.root_targets.insert(root, merged);
        true
    }

    /// 一次调用之后结果寄存器里可能有的帧地址。
    fn returned_targets(&self, call: &SsaOperation, before: Option<&State>) -> TargetSet {
        if self.retained_at_operation(call) {
            return TargetSet::any();
        }

        let mut result = TargetSet::none();
        let skipped = self.not_passed.get(&operation_key(call));
        for (index, input) in call.inputs.iter().enumerate() {
            if skipped.is_none_or(|skipped| !skipped.contains(&(index as i32))) {
                result = result.union(&self.targets_of_value(*input));
            }
        }

        if result.is_any() {
            return result;
        }

        if let Some(effect) = self.effects.get(&operation_key(call)) {
            if !result.is_empty() && (effect.clobbers_all || effect.retains) {
                return TargetSet::any();
            }

            if let Some(before) = before {
                let (reached, _, unclear) = self.reach(effect, before);
                if unclear {
                    return TargetSet::any();
                }

                for (start, end) in &reached {
                    result = result.union(&self.cell_targets(before, *start, *end));
                }

                for (start, end, _, _) in &effect.arrays {
                    result = result.union(&self.cell_targets(before, *start, *end));
                }
            }
        }

        result
    }

    /// 这次读读出来的那颗值可能等于哪些帧地址。
    fn loaded_targets(
        &self,
        operation: &SsaOperation,
        site: Option<&MemorySite>,
        output: SsaValueId,
        before: Option<&State>,
    ) -> TargetSet {
        let unclear = if self.frame_holds || (!self.flow_only && self.any_clobber) {
            TargetSet::any()
        } else {
            TargetSet::none()
        };
        let Some(site) = site else {
            return if operation
                .inputs
                .iter()
                .any(|input| self.tainted_value(*input))
                || self.retained_at_operation(operation)
            {
                TargetSet::any()
            } else {
                TargetSet::none()
            };
        };

        let index = site
            .values
            .iter()
            .position(|value| *value == output)
            .map(|index| index as i32)
            .unwrap_or(-1);
        if let Some(lanes) = self.lanes_of(operation) {
            // 正好读帧上的一段：看这一刻到达它的定义存的是什么。
            return match (before, index) {
                (Some(before), index) if index >= 0 && (index as usize) < lanes.len() => self
                    .cell_targets(
                        before,
                        lanes[index as usize].start,
                        lanes[index as usize].end,
                    ),
                _ => TargetSet::none(),
            };
        }

        if self.frame_offset_form(&site.address).is_some() {
            // 落在帧上、宽度说不清。
            return unclear;
        }

        if self.is_dynamic(&site.address) {
            return if self.dynamic_holds {
                TargetSet::any()
            } else {
                TargetSet::none()
            };
        }

        // 帧以外的内存：只有帧地址流出去之后才可能读回一个帧地址。
        // 不足指针宽度的标量读装不下栈帧指针；从运行时只读元数据读出的指针也不是当前栈帧地址。
        let lane_width = if site.size > 0
            && !site.values.is_empty()
            && site.size % site.values.len() as i32 == 0
        {
            site.size / site.values.len() as i32
        } else {
            0
        };
        if lane_width > 0 && lane_width < self.abi.pointer_size {
            return TargetSet::none();
        }

        let load_not_address = self
            .callbacks
            .load_is_not_an_address
            .as_ref()
            .is_some_and(|check| check(operation, site));
        let mut result = if self.retained_at_operation(operation) && !load_not_address {
            TargetSet::any()
        } else {
            TargetSet::none()
        };
        let address = self.targets_of_form(&site.address, &self.root_targets);
        if address.is_empty() || result.is_any() {
            return result;
        }

        if address.is_any() || lane_width <= 0 || index < 0 {
            return unclear;
        }

        if let Some(before) = before {
            for target in address.offsets() {
                result = result.union(&self.cell_targets(
                    before,
                    target + index as i64 * lane_width as i64,
                    target + (index as i64 + 1) * lane_width as i64,
                ));
            }
        }

        result
    }

    /// 经指针的访问用到而切分里还没有的边界。
    fn missing_points(&self) -> Vec<i64> {
        let mut missing: Vec<i64> = Vec::new();
        let need = |point: i64, missing: &mut Vec<i64>| {
            if self.boundaries.binary_search(&point).is_err() && !missing.contains(&point) {
                missing.push(point);
            }
        };

        for lanes in self.exact_lanes.values() {
            for lane in lanes.iter() {
                need(lane.start, &mut missing);
                need(lane.end, &mut missing);
            }
        }

        for site in self.facts.sites() {
            if !site.is_store
                || self.lanes_of(&site.operation).is_some()
                || self.frame_offset_form(&site.address).is_some()
                || self.is_dynamic(&site.address)
                || site.size <= 0
            {
                continue;
            }
            let targets = self.targets_of_form(&site.address, &self.root_targets);
            if targets.is_any() || targets.is_empty() {
                continue;
            }

            for target in targets.offsets() {
                need(*target, &mut missing);
                need(*target + site.size as i64, &mut missing);
            }
        }

        for (call_key, shape) in self.memory_shapes.clone() {
            let Some(call) = self.operation_by_key(call_key) else {
                continue;
            };
            let pointers: Vec<i32> = if shape.fills {
                vec![shape.destination]
            } else {
                vec![shape.destination, shape.source]
            };
            for pointer in pointers {
                if self
                    .frame_offset_value(call.inputs[pointer as usize])
                    .is_none()
                    && let Some(at) = self.exact_of_value(call.inputs[pointer as usize])
                {
                    need(at, &mut missing);
                    if let Some(bytes) = shape.size.filter(|bytes| *bytes > 0) {
                        need(at + bytes, &mut missing);
                    }
                }
            }
        }

        missing.sort();
        missing
    }

    /// 按当前的事实给每条指令定它对帧的作用。
    fn build_effects(&mut self) {
        self.effects.clear();
        self.memory.clear();
        let facts = self.facts.clone_for_frame();
        for operation in facts
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if let Some(effect) = self.effect_of(operation) {
                self.effects.insert(operation_key(operation), Arc::new(effect));
            }
        }
    }

    /// 被调方拿到帧地址 `入口 sp + offset`、签名答的是 `known`：记进作用。
    fn hand(
        &self,
        effect: &mut Effect,
        offset: i64,
        known: Option<(FrameCallEffect, i32)>,
        weak: bool,
        call: Option<&SsaOperation>,
        input: i32,
    ) {
        // 字节数说不出的：到帧顶为止。
        let end_of = |size: i32| -> i64 {
            if size == UNKNOWN_EXTENT {
                std::cmp::max(offset, self.high())
            } else {
                offset + size as i64
            }
        };
        match known {
            // 指针列：知道是哪次调用的哪个输入才逐格处理；否则就是一段被读的字节。
            Some((FrameCallEffect::ReadsPointers, size))
                if size != UNKNOWN_EXTENT && call.is_some() && input >= 0 =>
            {
                effect.arrays.push((
                    offset,
                    offset + size as i64,
                    operation_key(call.unwrap()),
                    input,
                ));
            }
            Some((FrameCallEffect::ReadsPointers, size)) => {
                effect.checked.push((offset, end_of(size)));
            }
            Some((FrameCallEffect::Reads, size)) => {
                effect.checked.push((offset, end_of(size)));
            }
            Some((FrameCallEffect::Defines, size)) if size != UNKNOWN_EXTENT => {
                effect.writes.push((
                    offset,
                    offset + size as i64,
                    if weak {
                        FrameDefinitionKind::Clobbered
                    } else {
                        FrameDefinitionKind::CallResult
                    },
                    None,
                    weak,
                ));
            }
            Some((FrameCallEffect::MayWrite | FrameCallEffect::Defines, size)) => {
                effect.writes.push((
                    offset,
                    end_of(size),
                    FrameDefinitionKind::Clobbered,
                    None,
                    true,
                ));
                effect.checked.push((offset, end_of(size)));
            }
            _ => {
                // 签名答不出：被调方拿着地址能走到哪里不知道，也可能把它留下。
                effect.clobbers_all = true;
                effect.retains = true;
            }
        }
    }

    fn effect_of(&mut self, operation: &SsaOperation) -> Option<Effect> {
        match operation.opcode {
            MachineOpcode::Store => {
                let mut effect = Effect::default();
                let Some(site) = self.facts.site_of_operation(operation) else {
                    // 地址算不出：能不能落在帧上只看输入里有没有可能是帧地址的（或地址已经流出去）。
                    let any = operation
                        .inputs
                        .iter()
                        .any(|input| self.tainted_value(*input));
                    effect.clobbers_all = any;
                    effect.clobbers_if_retained = true;
                    effect.retains = any;
                    return Some(effect);
                };

                let holds = site.values.iter().any(|value| self.tainted_value(*value));
                if let Some(lanes) = self.lanes_of(operation) {
                    // 字面上的帧地址，或经必然等于某个帧地址的指针：写的就是那几个字节。
                    for lane in lanes.iter() {
                        effect.writes.push((
                            lane.start,
                            lane.end,
                            FrameDefinitionKind::Store,
                            lane.value,
                            false,
                        ));
                    }
                } else if self.frame_offset_form(&site.address).is_some() {
                    // 落在帧上、宽度说不清。
                    effect.clobbers_all = true;
                } else if self.is_dynamic(&site.address) {
                    // alloca 块 / 动态出参区：碰不到静态帧。
                    effect.retains = holds;
                } else {
                    let targets = self.targets_of_form(&site.address, &self.root_targets);
                    let width = if site.size > 0
                        && !site.values.is_empty()
                        && site.size % site.values.len() as i32 == 0
                    {
                        site.size / site.values.len() as i32
                    } else {
                        0
                    };
                    if targets.is_any() || (!targets.is_empty() && width <= 0) {
                        // 说不出是哪一格的帧指针。
                        effect.clobbers_all = true;
                    } else {
                        // 可能指着帧上这几格之一：各格可能被写成这颗值（旧内容也还可能在）。
                        for target in targets.offsets() {
                            for (index, value) in site.values.iter().enumerate() {
                                effect.writes.push((
                                    target + index as i64 * width as i64,
                                    target + (index as i64 + 1) * width as i64,
                                    FrameDefinitionKind::Store,
                                    Some(*value),
                                    true,
                                ));
                            }
                        }

                        // 也可能根本没指着帧（汇合里别的路是堆上的地址）：那就是一次帧外的写。
                        effect.clobbers_if_retained = true;
                        effect.retains = holds;
                    }
                }

                Some(effect)
            }
            MachineOpcode::Call | MachineOpcode::TailCall => {
                let op_key = operation_key(operation);
                if let Some(shape) = self.memory_shapes.get(&op_key).copied() {
                    return Some(self.memory_effect(operation, shape));
                }

                let mut effect = Effect {
                    clobbers_if_retained: true,
                    ..Effect::default()
                };
                let exact = self.passed.get(&op_key).cloned().unwrap_or_default();
                let skipped = self.not_passed.get(&op_key).cloned().unwrap_or_default();
                for index in 0..operation.inputs.len() {
                    if skipped.contains(&(index as i32)) {
                        continue;
                    }

                    let position = exact
                        .iter()
                        .position(|(input, _, _)| *input == index as i32);
                    if let Some(position) = position {
                        let (_, offset, known) = exact[position];
                        self.hand(
                            &mut effect,
                            offset,
                            known,
                            false,
                            Some(operation),
                            index as i32,
                        );
                    } else if let Some(pointed) = self.exact_of_value(operation.inputs[index]) {
                        // 经指针交出去的、必然是这一格的地址。
                        let known = self.callback_answer(operation, index as i32, pointed);
                        self.hand(
                            &mut effect,
                            pointed,
                            known,
                            false,
                            Some(operation),
                            index as i32,
                        );
                    } else {
                        let targets = self.targets_of_value(operation.inputs[index]);
                        if targets.is_any() {
                            // 说不出是哪一格的帧指针交给了调用。
                            effect.clobbers_all = true;
                            effect.retains = true;
                        } else if !targets.is_empty() {
                            for target in targets.offsets() {
                                let known = self.callback_answer(operation, index as i32, *target);
                                self.hand(
                                    &mut effect,
                                    *target,
                                    known,
                                    true,
                                    Some(operation),
                                    index as i32,
                                );
                            }
                        }
                    }
                }

                if let Some(window) = self.windows.get(&op_key).copied() {
                    effect.checked.push(window);
                }

                Some(effect)
            }
            MachineOpcode::Load => {
                // 获取加载与独占加载建立跨线程同步屏障。
                let attributes = operation.attributes.as_ref();
                if attributes.is_some_and(|attributes| {
                    attributes.contains_key("memory-order") || attributes.contains_key("atomic")
                }) {
                    Some(Effect {
                        clobbers_if_retained: true,
                        ..Effect::default()
                    })
                } else {
                    None
                }
            }
            MachineOpcode::Phi => None,
            _ => {
                if operation.memory_output.is_none() {
                    return None;
                }

                // 别的会写内存的指令（没建模成存储的）：输入里有可能是帧地址的就可能写帧。
                let tainted = operation
                    .inputs
                    .iter()
                    .any(|input| self.tainted_value(*input));
                Some(Effect {
                    clobbers_all: tainted,
                    clobbers_if_retained: true,
                    retains: tainted,
                    ..Effect::default()
                })
            }
        }
    }

    /// memcpy / memmove / memset 的帧作用。
    fn memory_effect(&mut self, call: &SsaOperation, shape: FrameMemoryCall) -> Effect {
        let mut effect = Effect::default();
        if shape.destination < 0
            || (shape.destination as usize) >= call.inputs.len()
            || (!shape.fills
                && (shape.source < 0 || (shape.source as usize) >= call.inputs.len()))
        {
            return effect;
        }
        let destination = call.inputs[shape.destination as usize];
        let exact_destination = self.exact_of_value(destination);
        let exact_source = if shape.fills {
            None
        } else {
            self.exact_of_value(call.inputs[shape.source as usize])
        };
        self.memory.insert(
            operation_key(call),
            (shape, exact_destination, exact_source),
        );
        let kind = if shape.fills {
            FrameDefinitionKind::Filled
        } else {
            FrameDefinitionKind::Copied
        };
        if let Some(to) = exact_destination {
            if let Some(bytes) = shape.size.filter(|bytes| *bytes > 0) {
                effect.writes.push((to, to + bytes, kind, None, false));
            } else if shape.size.is_none() {
                effect.writes.push((
                    to,
                    std::cmp::max(to, self.high()),
                    FrameDefinitionKind::Clobbered,
                    None,
                    true,
                ));
            }
        } else {
            let targets = self.targets_of_value(destination);
            if !targets.is_empty() {
                if targets.is_any() {
                    effect.clobbers_all = true;
                } else {
                    for target in targets.offsets() {
                        let end = shape
                            .size
                            .filter(|bytes| *bytes > 0)
                            .map(|bytes| target + bytes)
                            .unwrap_or_else(|| std::cmp::max(*target, self.high()));
                        effect.writes.push((
                            *target,
                            end,
                            FrameDefinitionKind::Clobbered,
                            None,
                            true,
                        ));
                    }
                }

                // 也可能根本没指着帧：那就是一次帧外的写。
                effect.clobbers_if_retained = true;
                effect.retains = self.copied_targets.contains_key(&operation_key(call));
            } else {
                // 目的在帧外：搬过去的内容里有帧地址，地址就流出去了。
                effect.clobbers_if_retained = !self.is_dynamic(&self.facts.form_of(destination));
                effect.retains = self.copied_targets.contains_key(&operation_key(call));
            }
        }

        effect
    }

    /// 这段字节里可能存着哪些帧地址。
    fn cell_targets(&self, state: &State, start: i64, end: i64) -> TargetSet {
        let mut result = TargetSet::none();
        for atom in 0..self.boundaries.len().saturating_sub(1) {
            if self.boundaries[atom] >= end {
                break;
            }
            if self.boundaries[atom + 1] <= start {
                continue;
            }

            for id in state.atoms[atom].iter() {
                let definition = &self.definitions[*id as usize];
                match definition.kind {
                    FrameDefinitionKind::Store => {
                        if let Some(value) = definition.value {
                            result = result.union(&self.targets_of_value(value));
                        }
                    }
                    FrameDefinitionKind::Copied => {
                        if let Some(operation) = definition.operation.as_ref() {
                            let copied = self
                                .copied_targets
                                .get(&operation_key(operation))
                                .cloned()
                                .unwrap_or_else(TargetSet::none);
                            result = result.union(&copied);
                        }
                    }
                    FrameDefinitionKind::Clobbered => {
                        if self.wild.contains(id) && !self.flow_only {
                            return TargetSet::any();
                        }
                        if !self.flow_only
                            && definition.operation.as_ref().is_some_and(|operation| {
                                self.result_may_hold_frame_address(operation)
                            })
                        {
                            return TargetSet::any();
                        }
                    }
                    FrameDefinitionKind::CallResult => {
                        if !self.flow_only
                            && definition.operation.as_ref().is_some_and(|operation| {
                                self.result_may_hold_frame_address(operation)
                            })
                        {
                            return TargetSet::any();
                        }
                    }
                    _ => {}
                }

                if result.is_any() {
                    return result;
                }
            }
        }

        result
    }

    fn holds_frame_address(&self, state: &State, start: i64, end: i64) -> bool {
        !self.cell_targets(state, start, end).is_empty()
    }

    /// 这次调用在这一刻够得着帧上的哪些字节。
    fn reach(
        &self,
        effect: &Effect,
        state: &State,
    ) -> (
        smallvec::SmallVec<[(i64, i64); 4]>,
        smallvec::SmallVec<[(i64, i64); 4]>,
        bool,
    ) {
        let mut read: smallvec::SmallVec<[(i64, i64); 4]> =
            smallvec::SmallVec::from_slice(&effect.checked);
        let mut changed: smallvec::SmallVec<[(i64, i64); 4]> = smallvec::SmallVec::new();
        let pointer_size = self.abi.pointer_size as i64;
        for (start, end, call_key, input) in &effect.arrays {
            let Some(call) = self.operation_by_key(*call_key) else {
                continue;
            };
            let mut cell = *start;
            while cell + pointer_size <= *end {
                let targets = self.cell_targets(state, cell, cell + pointer_size);
                if targets.is_empty() {
                    cell += pointer_size;
                    continue;
                }

                if targets.is_any() {
                    return (read, changed, true);
                }

                match self
                    .callbacks
                    .pointees
                    .as_ref()
                    .and_then(|pointees| pointees(call, *input, cell - *start))
                {
                    Some((FrameCallEffect::Reads, size)) if size > 0 && size != UNKNOWN_EXTENT => {
                        read.extend(
                            targets
                                .offsets()
                                .iter()
                                .map(|target| (*target, *target + size as i64)),
                        );
                    }
                    Some((FrameCallEffect::MayWrite, size))
                        if size > 0 && size != UNKNOWN_EXTENT =>
                    {
                        read.extend(
                            targets
                                .offsets()
                                .iter()
                                .map(|target| (*target, *target + size as i64)),
                        );
                        changed.extend(
                            targets
                                .offsets()
                                .iter()
                                .map(|target| (*target, *target + size as i64)),
                        );
                    }
                    _ => return (read, changed, true),
                }
                cell += pointer_size;
            }
        }

        (read, changed, false)
    }

    /// 一次调用按签名写进帧的内容里可能有帧地址。
    fn result_may_hold_frame_address(&self, call: &SsaOperation) -> bool {
        self.retained_at.contains(&operation_key(call))
            || self
                .effects
                .get(&operation_key(call))
                .is_some_and(|effect| effect.retains)
    }

    fn transfer(&mut self, operation: &SsaOperation, state: &mut State, exceptional: bool) {
        let Some(effect) = self.effects.get(&operation_key(operation)).cloned() else {
            return;
        };

        if self.hopeful {
            // 起步的那一份：只算确定的写。
            for (start, end, written, value, may) in &effect.writes {
                if *may
                    || *written == FrameDefinitionKind::Clobbered
                    || (exceptional
                        && matches!(
                            written,
                            FrameDefinitionKind::CallResult
                                | FrameDefinitionKind::Copied
                                | FrameDefinitionKind::Filled
                        ))
                {
                    continue;
                }

                let id = self.definition(
                    Some(operation),
                    *start,
                    *end,
                    *written,
                    if *written == FrameDefinitionKind::Store {
                        *value
                    } else {
                        None
                    },
                );
                for atom in 0..self.boundaries.len().saturating_sub(1) {
                    if self.boundaries[atom] < *end && self.boundaries[atom + 1] > *start {
                        let whole =
                            self.boundaries[atom] >= *start && self.boundaries[atom + 1] <= *end;
                        let next = if whole {
                            self.single(id)
                        } else {
                            let current = state.atoms[atom].clone();
                            self.with(&current, id)
                        };
                        Arc::make_mut(&mut state.atoms)[atom] = next;
                    }
                }
            }

            return;
        }

        let (reached, changed_ranges, unclear) = self.reach(&effect, state);
        let mut all =
            effect.clobbers_all || (effect.clobbers_if_retained && state.retained) || unclear;
        let mut retain = effect.retains || unclear;
        for (start, end) in &reached {
            if self.holds_frame_address(state, *start, *end) {
                // 被调方读得到的段里存着帧地址：它能顺着走到别的帧格，也可能把地址留下。
                all = true;
                retain = true;
                break;
            }
        }

        if all {
            let id = self.definition(
                Some(operation),
                self.low(),
                self.high(),
                FrameDefinitionKind::Clobbered,
                None,
            );
            if self.solving_in_progress {
                self.any_clobber = true;
            }
            self.wild.insert(id);
            for atom in 0..state.atoms.len() {
                let current = state.atoms[atom].clone();
                let next = self.with(&current, id);
                Arc::make_mut(&mut state.atoms)[atom] = next;
            }
        }

        // 顺着指针列走到的、可能被改的值（形参是 ref / out）：旧内容也还可能在。
        if !all {
            for (start, end) in &changed_ranges {
                let id = self.definition(
                    Some(operation),
                    *start,
                    *end,
                    FrameDefinitionKind::Clobbered,
                    None,
                );
                if self.solving_in_progress {
                    self.any_clobber = true;
                }
                for atom in 0..self.boundaries.len().saturating_sub(1) {
                    if self.boundaries[atom] < *end && self.boundaries[atom + 1] > *start {
                        let current = state.atoms[atom].clone();
                        let next = self.with(&current, id);
                        Arc::make_mut(&mut state.atoms)[atom] = next;
                    }
                }
            }
        }

        for (start, end, written, value, may) in &effect.writes {
            // 可能改 / 可能写：旧内容也还可能在；确定的写 / 调用结果：只剩它。
            let weak = *may
                || *written == FrameDefinitionKind::Clobbered
                || (exceptional
                    && matches!(
                        written,
                        FrameDefinitionKind::CallResult
                            | FrameDefinitionKind::Copied
                            | FrameDefinitionKind::Filled
                    ));
            let kind = if weak && *written != FrameDefinitionKind::Store {
                FrameDefinitionKind::Clobbered
            } else {
                *written
            };
            let id = self.definition(
                Some(operation),
                *start,
                *end,
                kind,
                if kind == FrameDefinitionKind::Store {
                    *value
                } else {
                    None
                },
            );
            if self.solving_in_progress && kind == FrameDefinitionKind::Clobbered {
                self.any_clobber = true;
            }
            for atom in 0..self.boundaries.len().saturating_sub(1) {
                if self.boundaries[atom] >= *end {
                    break;
                }

                if self.boundaries[atom + 1] <= *start {
                    continue;
                }

                // 只盖住原子段的一部分时，没盖住的那部分旧内容还在。
                let whole = self.boundaries[atom] >= *start && self.boundaries[atom + 1] <= *end;
                let current = state.atoms[atom].clone();
                let next = if weak || !whole {
                    self.with(&current, id)
                } else {
                    self.single(id)
                };
                Arc::make_mut(&mut state.atoms)[atom] = next;
            }
        }

        if retain {
            state.retained = true;
        }
    }

    fn solve(&mut self) {
        let atoms_count = self.boundaries.len().saturating_sub(1);
        self.entry.clear();
        self.solved = false;

        // 「整段帧可能被改」的定义按这一轮的作用重记（上一轮有、这一轮没有了的不留）。
        self.wild.clear();
        self.any_clobber = false;
        let facts = self.facts.clone_for_frame();
        let entry_block = facts.method().entry_block;
        if !facts.method().blocks.contains_key(&entry_block) {
            return;
        }

        self.solving_in_progress = true;
        if self.block_edges.is_none() {
            let method = facts.method();
            let mut built_edges: IndexMap<BlockId, (Vec<BlockId>, Vec<BlockId>)> =
                IndexMap::default();
            for (block_id, blk) in method.blocks.iter() {
                let mut handler_set: Option<IndexSet<BlockId>> = None;
                for edge in blk.edges.iter() {
                    if edge.kind == ControlFlowEdgeKind::Exception
                        && let Some(handler) = edge.target
                    {
                        handler_set
                            .get_or_insert_with(IndexSet::default)
                            .insert(handler);
                    }
                }

                let mut normal_set: IndexSet<BlockId> = IndexSet::default();
                for edge in blk.edges.iter() {
                    if edge.kind != ControlFlowEdgeKind::Exception
                        && let Some(normal) = edge.target
                    {
                        normal_set.insert(normal);
                    }
                }

                for successor in blk.successors.iter() {
                    if handler_set
                        .as_ref()
                        .is_none_or(|handlers| !handlers.contains(successor))
                    {
                        normal_set.insert(*successor);
                    }
                }

                built_edges.insert(
                    *block_id,
                    (
                        normal_set.into_iter().collect(),
                        handler_set
                            .map(|handlers| handlers.into_iter().collect())
                            .unwrap_or_default(),
                    ),
                );
            }

            // 一次计算并缓存反向后序（RPO），使多轮迭代里的每次 Solve() 均按拓扑数据流序推进，显著减少回边重访。
            let mut post_order: Vec<BlockId> = Vec::with_capacity(method.blocks.len());
            let mut visited: IndexSet<BlockId> = IndexSet::default();
            let mut dfs: Vec<(BlockId, usize, Vec<BlockId>)> = Vec::new();
            let push_block = |start_id: BlockId,
                              visited: &mut IndexSet<BlockId>,
                              dfs: &mut Vec<(BlockId, usize, Vec<BlockId>)>| {
                if !visited.insert(start_id) {
                    return;
                }
                if let Some((normal, handlers)) = built_edges.get(&start_id) {
                    let mut successors = normal.clone();
                    successors.extend(handlers.iter().copied());
                    dfs.push((start_id, 0, successors));
                }
            };

            push_block(entry_block, &mut visited, &mut dfs);
            while let Some((id, next_index, successors)) = dfs.pop() {
                if next_index < successors.len() {
                    let successor = successors[next_index];
                    dfs.push((id, next_index + 1, successors));
                    push_block(successor, &mut visited, &mut dfs);
                } else {
                    post_order.push(id);
                }
            }
            drop(push_block);

            post_order.reverse();
            let mut rpo_rank: IndexMap<BlockId, usize> = IndexMap::default();
            for (rank, id) in post_order.iter().enumerate() {
                rpo_rank.insert(*id, rank);
            }
            self.rpo_order = Some(post_order);
            self.rpo_rank = Some(rpo_rank);
            self.block_edges = Some(built_edges);
        }

        let rpo_order = self.rpo_order.clone().unwrap_or_default();
        let rpo_rank = self.rpo_rank.clone().unwrap_or_default();

        let entry_definition = self.definition(
            None,
            self.low(),
            self.high(),
            FrameDefinitionKind::Entry,
            None,
        );
        let initial = self.single(entry_definition);
        self.entry.set(
            entry_block,
            State {
                atoms: Arc::from(vec![initial; atoms_count]),
                retained: false,
            },
        );
        let mut pending: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        if let Some(entry_rank) = rpo_rank.get(&entry_block).copied() {
            pending.insert(entry_rank);
        }
        while let Some(rank) = pending.iter().next().copied() {
            pending.remove(&rank);
            let Some(&block_id) = rpo_order.get(rank) else {
                continue;
            };
            let Some(block) = facts.method().blocks.get(&block_id) else {
                continue;
            };

            let (normal, handlers) = self
                .block_edges
                .as_ref()
                .and_then(|edges| edges.get(&block_id))
                .map(|(normal, handlers)| (normal.clone(), handlers.clone()))
                .unwrap_or_default();

            let Some(mut state) = self.entry.get(block_id).map(|state| state.clone_state()) else {
                continue;
            };
            let mut thrown: Option<State> = None;
            for operation in block.operations.iter() {
                if !handlers.is_empty() && operation.opcode == MachineOpcode::Call {
                    // 异常从这次调用里出来：处理器看到的是调用执行到一半的帧。
                    let mut during = state.clone_state();
                    self.transfer(operation, &mut during, true);
                    match &mut thrown {
                        None => thrown = Some(during),
                        Some(existing) => {
                            Self::join(existing, &during);
                        }
                    }
                }

                self.transfer(operation, &mut state, false);
            }

            if !handlers.is_empty() && thrown.is_none() {
                // 有异常边却没有调用：保守取块头与块尾之并。
                let mut merged = self
                    .entry
                    .get(block_id)
                    .expect("entry block state")
                    .clone_state();
                Self::join(&mut merged, &state);
                thrown = Some(merged);
            }

            for successor in &normal {
                if self.flow(*successor, &state)
                    && let Some(successor_rank) = rpo_rank.get(successor).copied()
                {
                    pending.insert(successor_rank);
                }
            }

            if let Some(thrown) = &thrown {
                for handler in &handlers {
                    if self.flow(*handler, thrown)
                        && let Some(handler_rank) = rpo_rank.get(handler).copied()
                    {
                        pending.insert(handler_rank);
                    }
                }
            }
        }

        self.solved = true;
        self.solving_in_progress = false;
    }

    fn flow(&mut self, target: BlockId, state: &State) -> bool {
        if !self.facts.method().blocks.contains_key(&target) {
            return false;
        }

        match self.entry.get_mut(target) {
            None => {
                self.entry.set(target, state.clone_state());
                true
            }
            Some(existing) => Self::join(existing, state),
        }
    }

    /// 把 `other` 并进 `into`；有变化返回 true。
    fn join(into: &mut State, other: &State) -> bool {
        let mut changed = false;
        if !Arc::ptr_eq(&into.atoms, &other.atoms) {
            for atom in 0..into.atoms.len() {
                if Arc::ptr_eq(&into.atoms[atom], &other.atoms[atom]) {
                    continue;
                }

                let merged = Self::union(&into.atoms[atom], &other.atoms[atom]);
                if merged.len() != into.atoms[atom].len() {
                    Arc::make_mut(&mut into.atoms)[atom] = merged;
                    changed = true;
                }
            }
        }

        if other.retained && !into.retained {
            into.retained = true;
            changed = true;
        }

        changed
    }

    /// 记下执行之前帧地址已可能流出去的读与调用。
    fn update_retained(&mut self) {
        let mut retained: IndexSet<usize> = IndexSet::default();
        let facts = self.facts.clone_for_frame();
        let entries: Vec<(BlockId, State)> = self
            .entry
            .iter()
            .map(|(id, entry)| (id, entry.clone_state()))
            .collect();
        for (id, entry) in entries {
            let mut state = entry;
            let operations = &facts.method().blocks[&id].operations;
            for operation in operations.iter() {
                if state.retained
                    && matches!(
                        operation.opcode,
                        MachineOpcode::Load | MachineOpcode::Call | MachineOpcode::TailCall
                    )
                {
                    retained.insert(operation_key(operation));
                }

                self.transfer(operation, &mut state, false);
            }
        }

        self.retained_at = retained;
    }

    /// `operation` 执行之前的状态；它所在的块走不到时为空。
    /// Before-states are precomputed at the end of `run()` (transfers mutate
    /// definitions, so query-time paths read the cache).
    fn before(&self, operation: &SsaOperation) -> Option<&State> {
        self.before_states
            .as_ref()
            .and_then(|cache| cache.get(&operation_key(operation)))
    }

    fn definition(
        &mut self,
        operation: Option<&SsaOperation>,
        start: i64,
        end: i64,
        kind: FrameDefinitionKind,
        value: Option<SsaValueId>,
    ) -> i32 {
        let key = (operation.map(operation_key), start, end, kind);
        if let Some(id) = self.ids.get(&key) {
            return *id;
        }

        let id = self.definitions.len() as i32;
        self.ids.insert(key, id);
        self.definitions.push(FrameDefinition {
            id,
            kind,
            operation: operation.cloned(),
            start,
            end,
            value,
        });
        id
    }

    fn single(&mut self, id: i32) -> Arc<[i32]> {
        self.singles
            .entry(id)
            .or_insert_with(|| Arc::from(vec![id]))
            .clone()
    }

    fn with(&mut self, set: &Arc<[i32]>, id: i32) -> Arc<[i32]> {
        if set.is_empty() {
            return self.single(id);
        }

        match set.binary_search(&id) {
            Ok(_) => return set.clone(),
            Err(position) => {
                let mut result: Vec<i32> = Vec::with_capacity(set.len() + 1);
                result.extend_from_slice(&set[..position]);
                result.push(id);
                result.extend_from_slice(&set[position..]);
                Arc::from(result)
            }
        }
    }

    fn union(left: &Arc<[i32]>, right: &Arc<[i32]>) -> Arc<[i32]> {
        if left.is_empty() {
            return right.clone();
        }
        if right.is_empty() {
            return left.clone();
        }

        let mut result: Vec<i32> = Vec::with_capacity(left.len() + right.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < left.len() && j < right.len() {
            if left[i] == right[j] {
                result.push(left[i]);
                i += 1;
                j += 1;
            } else if left[i] < right[j] {
                result.push(left[i]);
                i += 1;
            } else {
                result.push(right[j]);
                j += 1;
            }
        }
        result.extend_from_slice(&left[i..]);
        result.extend_from_slice(&right[j..]);

        if result.len() == left.len() {
            left.clone()
        } else {
            Arc::from(result)
        }
    }

    /// After a successful solve, precompute before-states and reader caches
    /// (query-time `Before`/`Reach` need transfers, which mutate definitions).
    fn finalize_caches(&mut self) {
        // Before-states for every operation.
        let mut before_states: IndexMap<usize, State> = IndexMap::default();
        let method = self.facts.method_arc();
        for (block_id, block) in &method.blocks {
            let Some(entry) = self.entry.get(*block_id).cloned() else {
                continue;
            };
            let mut state = entry.clone_state();
            for operation in block.operations.iter() {
                before_states.insert(operation_key(operation), state.clone_state());
                self.transfer(operation, &mut state, false);
            }
        }
        self.before_states = Some(before_states);

        let readers = self.collect_readers_inner();
        *self.readers_cache.borrow_mut() = Some(readers);
        let indirect = self.collect_indirect_reads();
        *self.indirect_reads_cache.borrow_mut() = Some(indirect);
    }
}
