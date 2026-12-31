//! Port of `Khymics.Decompiler/Structuring/TerminalTailDuplication.cs` (2363 lines):
//! 共享尾块复制（tail duplication），把共享出口还给各自的检查边。
//!
//! NOTE(port): C# 实例字段 `_method`/`_switches`/`_jumpTables` 以引用持有；Rust 以
//! 生命周期 `'s`（switches 提供者）/`'m`（原方法）的借用面承接，`_jumpTables`
//! 因登记表内部共享（`Arc<Mutex<…>>`）取拥有克隆。`_switchAddresses` 缓存用
//! `RefCell` 保 `&self` 计数。`DecompilerCancellation.ThrowIfCancellationRequested()`
//! 在本仓波次无对应环境面（同 `type_constraint_propagation` 等文件口径），仅注释。
//! `Trace`/`TraceSkips` 的静态环境开关每次调用现读（C# 为进程静态初始化一次读，
//! 行为等价，除非运行中改环境变量）。块图用 `IndexMap`（插入序），凡 C# 显式
//! `OrderBy(Id)` 处均按 Id 排序迭代。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpressionKind, SemanticMethod, SemanticStatement, SemanticStatementKind,
};
use khymics_frontend::disasm::arm64_jump_table_resolver::{JumpTableRegistry, ResolvedJumpTable};

use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::ISwitchStructureProvider;

type BlockMap = IndexMap<i32, SemanticBlock>;
type PredecessorsMap = IndexMap<i32, Vec<i32>>;
type DominatorsMap = IndexMap<i32, HashSet<i32>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyMode {
    ThinJoin,
    WorkChain,
    Terminal,
    Epilogue,
    CrossJump,
    SwitchThread,
}

fn copy_mode_name(mode: CopyMode) -> &'static str {
    match mode {
        CopyMode::ThinJoin => "ThinJoin",
        CopyMode::WorkChain => "WorkChain",
        CopyMode::Terminal => "Terminal",
        CopyMode::Epilogue => "Epilogue",
        CopyMode::CrossJump => "CrossJump",
        CopyMode::SwitchThread => "SwitchThread",
    }
}

fn trace_enabled() -> bool {
    matches!(
        crate::cached_env!("IL2CPP_TRACE_TAILDUP"),
        Some("1" | "2")
    )
}

fn trace_skips_enabled() -> bool {
    crate::cached_env!("IL2CPP_TRACE_TAILDUP") == Some("2")
}

fn distinct_i32(values: impl IntoIterator<Item = i32>) -> Vec<i32> {
    let mut result: Vec<i32> = Vec::new();
    for value in values {
        if !result.contains(&value) {
            result.push(value);
        }
    }
    result
}

fn sorted_keys(blocks: &BlockMap) -> Vec<i32> {
    let mut keys: Vec<i32> = blocks.keys().copied().collect();
    keys.sort_unstable();
    keys
}

/// C# `TerminalTailDuplication`（internal sealed）。
pub struct TerminalTailDuplication<'s, 'm> {
    jump_tables: Option<JumpTableRegistry>,
    /// 分发块（以 `br` 收尾）到它那条分支指令地址的缓存；表本身每次从登记处现取，跳板折叠改过块号也不会读到旧表。
    switch_addresses: RefCell<HashMap<i32, Option<u64>>>,
    /// 只撤销抛异常 / 返回尾巴（Terminal、Epilogue）的合并。
    tails_only: bool,
    /// 方法入口。支配树以它为根，只数从它走得到的前驱。
    entry: i32,
    /// 设了就只拆可见载荷不超过这么多句的返回尾巴。
    epilogue_budget: Option<i32>,
    switches: Option<&'s dyn ISwitchStructureProvider>,
    /// 传给 `switches` 的原方法（提供者按它与块查）。
    method: Option<&'m SemanticMethod>,
}

impl<'s, 'm> TerminalTailDuplication<'s, 'm> {
    /// il2cpp 的检查尾巴通常就一块（取类型 + 调 helper），留一点余量。
    const MAXIMUM_REGION_BLOCKS: usize = 3;
    const MAXIMUM_REGION_STATEMENTS: i32 = 16;
    /// 复制是拿体积换结构，给单个方法设个上限，避免病态图上翻倍。
    const MAXIMUM_ADDED_BLOCKS: i32 = 192;
    /// 抛异常尾巴单独记账：工作链复制不能把它的预算吃光。
    const MAXIMUM_TERMINAL_ADDED_BLOCKS: i32 = 256;
    const MAXIMUM_THIN_JOINS: i32 = 32;
    const MAXIMUM_WORK_CHAIN_BLOCKS: usize = 24;
    const MAXIMUM_WORK_CHAIN_BLOCKS_I32: i32 = 24;
    const MAXIMUM_WORK_CHAIN_STATEMENTS: i32 = 80;
    /// 共享 epilogue 比抛异常尾巴长一些。
    const MAXIMUM_EPILOGUE_BLOCKS: usize = 8;
    const MAXIMUM_EPILOGUE_STATEMENTS: i32 = 32;
    const MAXIMUM_EPILOGUE_ADDED_BLOCKS: i32 = 256;
    const MAXIMUM_ROUNDS: usize = 4;
    /// 中段的 cross-jumping 段比 epilogue 短。
    const MAXIMUM_CROSS_JUMP_BLOCKS: usize = 8;
    const MAXIMUM_CROSS_JUMP_STATEMENTS: i32 = 32;
    const MAXIMUM_CROSS_JUMP_ADDED_BLOCKS: i32 = 128;
    /// 被穿进 case 的那段体。
    const MAXIMUM_SWITCH_THREAD_BLOCKS: usize = 24;
    const MAXIMUM_SWITCH_THREAD_STATEMENTS: i32 = 80;
    const MAXIMUM_SWITCH_THREAD_ADDED_BLOCKS: i32 = 96;

    fn new_internal(
        jump_tables: Option<&JumpTableRegistry>,
        tails_only: bool,
        epilogue_budget: Option<i32>,
        switches: Option<&'s dyn ISwitchStructureProvider>,
    ) -> Self {
        Self {
            jump_tables: jump_tables.cloned(),
            switch_addresses: RefCell::new(HashMap::new()),
            tails_only: tails_only || epilogue_budget.is_some(),
            entry: 0,
            epilogue_budget,
            switches,
            method: None,
        }
    }

    /// C# `Apply`。
    pub fn apply(
        method: SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
        tails_only: bool,
        epilogue_budget: Option<i32>,
        switches: Option<&'s dyn ISwitchStructureProvider>,
    ) -> SemanticMethod {
        super::control_flow_structurer::C_ST_TAIL_DUP.time(|| {
            Self::apply_inner(method, jump_tables, tails_only, epilogue_budget, switches)
        })
    }

    fn apply_inner(
        method: SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
        tails_only: bool,
        epilogue_budget: Option<i32>,
        switches: Option<&'s dyn ISwitchStructureProvider>,
    ) -> SemanticMethod {
        // 诊断开关：关掉复制，用来判断"不可约"是原图如此还是复制造出来的。
        if crate::cached_env!("IL2CPP_TAILDUP") == Some("0") {
            return method;
        }
        let mut duplication =
            Self::new_internal(jump_tables, tails_only, epilogue_budget, switches);
        duplication.run(&method)
    }

    /// C# `CaptureJumpTables`（internal static）：记下方法自己那几张跳转表，
    /// 返回把它们恢复原样的动作（`FnOnce`）。
    pub fn capture_jump_tables(
        method: &SemanticMethod,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> Box<dyn FnOnce()> {
        let Some(jump_tables) = jump_tables else {
            return Box::new(|| {});
        };
        let mut saved: Vec<ResolvedJumpTable> = Vec::new();
        for address in Self::own_switch_addresses(method.blocks.iter(), jump_tables) {
            if let Some(table) = jump_tables.try_get(address) {
                saved.push(table);
            }
        }
        let registry = jump_tables.clone();
        Box::new(move || {
            for table in saved {
                registry.add(table);
            }
        })
    }

    fn run(&mut self, method: &'m SemanticMethod) -> SemanticMethod {
        self.entry = method.entry_block_id;
        self.method = Some(method);
        let mut blocks: BlockMap = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut next_id: i32 = if blocks.is_empty() {
            0
        } else {
            *blocks.keys().max().expect("checked above") + 1
        };
        let mut added: i32 = 0;
        let mut collapsed: i32 = 0;
        // 复制薄汇合会给后面的空跳板多出一条前驱；空跳板折叠又会让新的薄汇合露出来。
        // 两步交替做，直到都不再变化。抛异常尾巴单独放在后面，避免占薄汇合的预算。
        for _round in 0..Self::MAXIMUM_ROUNDS {
            let removed = self.collapse_empty_trampolines(
                &mut blocks,
                method.entry_block_id,
                self.jump_tables.as_ref(),
            );
            let mut copied: i32 = 0;
            if !self.tails_only {
                copied += self.duplicate_regions(
                    method,
                    &mut blocks,
                    &mut next_id,
                    added,
                    Self::MAXIMUM_THIN_JOINS,
                    CopyMode::ThinJoin,
                );
                copied += self.duplicate_regions(
                    method,
                    &mut blocks,
                    &mut next_id,
                    added + copied,
                    Self::MAXIMUM_ADDED_BLOCKS,
                    CopyMode::WorkChain,
                );
            }
            collapsed += removed;
            added += copied;
            if removed == 0 && copied == 0 {
                break;
            }
        }

        added += self.duplicate_regions(
            method,
            &mut blocks,
            &mut next_id,
            0,
            Self::MAXIMUM_TERMINAL_ADDED_BLOCKS,
            CopyMode::Terminal,
        );
        added += self.duplicate_regions(
            method,
            &mut blocks,
            &mut next_id,
            0,
            Self::MAXIMUM_EPILOGUE_ADDED_BLOCKS,
            CopyMode::Epilogue,
        );
        if !self.tails_only {
            added += self.duplicate_regions(
                method,
                &mut blocks,
                &mut next_id,
                0,
                Self::MAXIMUM_CROSS_JUMP_ADDED_BLOCKS,
                CopyMode::CrossJump,
            );
            added += self.duplicate_regions(
                method,
                &mut blocks,
                &mut next_id,
                0,
                Self::MAXIMUM_SWITCH_THREAD_ADDED_BLOCKS,
                CopyMode::SwitchThread,
            );
        }

        collapsed += self.collapse_empty_trampolines(
            &mut blocks,
            method.entry_block_id,
            self.jump_tables.as_ref(),
        );

        if added == 0 && collapsed == 0 {
            return method.clone();
        }

        let mut rewritten = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rewritten.entry_block_id = method.entry_block_id;
        rewritten.copy_metadata_from(method, false);
        for id in sorted_keys(&blocks) {
            rewritten.add_block(blocks[&id].clone());
        }
        for item in method.diagnostics.items() {
            rewritten.diagnostics.add(item);
        }
        rewritten
    }

    #[allow(clippy::too_many_arguments)]
    fn duplicate_regions(
        &self,
        method: &SemanticMethod,
        blocks: &mut BlockMap,
        next_id: &mut i32,
        already_added: i32,
        maximum_added: i32,
        mode: CopyMode,
    ) -> i32 {
        let mut added: i32 = 0;
        for _round in 0..Self::MAXIMUM_ROUNDS {
            if already_added + added >= maximum_added {
                break;
            }
            let predecessors = self.predecessors(blocks);
            let landing_pads = self.landing_pads_with_handlers(blocks);
            let work_dominators = if matches!(
                mode,
                CopyMode::WorkChain
                    | CopyMode::ThinJoin
                    | CopyMode::Terminal
                    | CopyMode::Epilogue
                    | CopyMode::CrossJump
                    | CopyMode::SwitchThread
            ) {
                Some(self.build_dominators(blocks))
            } else {
                None
            };
            let mut regions: IndexMap<i32, Vec<i32>> = IndexMap::new();
            for id in sorted_keys(blocks) {
                if id == method.entry_block_id
                    || landing_pads.contains(&id)
                    || predecessors
                        .get(&id)
                        .is_none_or(|sources| sources.len() < 2)
                {
                    continue;
                }
                let Some(region) = self.try_copyable_region(
                    blocks,
                    &predecessors,
                    id,
                    mode,
                    work_dominators.as_ref(),
                ) else {
                    continue;
                };
                if region.contains(&method.entry_block_id)
                    || region.iter().any(|member| landing_pads.contains(member))
                    // 分发块的 case 目标登记在跳转表里，按分支指令地址共享。拷贝出来的分发块没有自己的表，
                    // 只能跳回原来那批 case 体，给那里凭空多出环外入口；SwitchThread 改表时又会把原块和
                    // 所有拷贝一起改走。哪种模式都不复制分发块。
                    || region
                        .iter()
                        .any(|member| Self::is_switch_dispatch(&blocks[member]))
                {
                    continue;
                }
                regions.insert(id, region);
            }

            // 外层区域已经把内层整块复制过去了，内层再复制一次只会重复膨胀。
            let mut outermost: Vec<(i32, Vec<i32>)> = regions
                .iter()
                .filter(|(entry, _region)| {
                    !regions.iter().any(|(other_key, other_value)| {
                        *other_key != **entry && other_value.contains(entry)
                    })
                })
                .map(|(entry, region)| (*entry, region.clone()))
                .collect();
            outermost.sort_by_key(|(entry, _)| *entry);
            if outermost.is_empty() {
                break;
            }

            for (entry, region) in outermost {
                let sources: Vec<i32> = if mode == CopyMode::WorkChain {
                    self.normal_predecessors(blocks, entry)
                } else {
                    predecessors[&entry].clone()
                };
                if trace_skips_enabled() && matches!(mode, CopyMode::CrossJump | CopyMode::Epilogue)
                {
                    let chosen = self.epilogue_sources(
                        blocks,
                        &sources,
                        entry,
                        work_dominators
                            .as_ref()
                            .expect("all modes build dominators"),
                        region.len(),
                    );
                    eprintln!(
                        "[taildup-sources {}] B{entry} 前驱 [{}] → 复制给 [{}]",
                        copy_mode_name(mode),
                        sources
                            .iter()
                            .map(|id| format!("B{id}"))
                            .collect::<Vec<_>>()
                            .join(","),
                        chosen
                            .iter()
                            .map(|id| format!("B{id}"))
                            .collect::<Vec<_>>()
                            .join(","),
                    );
                }

                // 循环内的边不复制：把循环之后的代码搬进循环体，break/continue 的
                // 形状就没了，循环反而归约不出来。中段重合段和 epilogue 同一个道理。
                let groups = self.copy_groups(
                    mode,
                    blocks,
                    &sources,
                    entry,
                    work_dominators
                        .as_ref()
                        .expect("all modes build dominators"),
                    region.len(),
                );
                for group in groups {
                    if already_added + added + region.len() as i32 > maximum_added {
                        break;
                    }

                    // 分发块的出边只能改它自己那张表：表不止它一个块在用（或根本找不到表）时，
                    // 改表会把别的块一起改走，不改表拷贝又没人跳，这一份不复制。
                    let members: Vec<i32> = group
                        .iter()
                        .copied()
                        .filter(|source| {
                            !(Self::is_switch_dispatch(&blocks[source])
                                && !self.owns_switch_table(blocks, *source))
                        })
                        .collect();
                    if members.is_empty() {
                        continue;
                    }

                    let allocated = *next_id;
                    let mut mapping: HashMap<i32, i32> = HashMap::new();
                    let mut cursor = allocated;
                    for id in region.iter() {
                        mapping.insert(*id, cursor);
                        cursor += 1;
                    }
                    *next_id = cursor;
                    if trace_enabled() {
                        eprintln!(
                            "[taildup {}] {}→B{entry} 复制 [{}] → B{}",
                            copy_mode_name(mode),
                            members
                                .iter()
                                .map(|id| format!("B{id}"))
                                .collect::<Vec<_>>()
                                .join(","),
                            region
                                .iter()
                                .map(|id| format!("B{id}"))
                                .collect::<Vec<_>>()
                                .join(","),
                            mapping[&entry],
                        );
                    }

                    for id in region.iter() {
                        let mut copied_block = Self::rewrite(&blocks[id], &mapping);
                        copied_block.id = mapping[id];
                        blocks.insert(mapping[&id], copied_block);
                    }

                    for source in members.iter().copied() {
                        // 分发块的边在跳转表里，不在语句上：case 目标要改登记处。
                        if Self::is_switch_dispatch(&blocks[&source]) {
                            if let Some(branch_address) =
                                self.switch_address_block(&blocks[&source])
                            {
                                if let Some(registry) = &self.jump_tables {
                                    let mut single: HashMap<i32, i32> = HashMap::new();
                                    single.insert(entry, mapping[&entry]);
                                    registry.remap_cases(branch_address, &single);
                                }
                            }
                        } else {
                            let mut single: HashMap<i32, i32> = HashMap::new();
                            single.insert(entry, mapping[&entry]);
                            let rewritten_block = Self::rewrite(&blocks[&source], &single);
                            blocks.insert(source, rewritten_block);
                        }
                    }

                    added += region.len() as i32;
                }
            }
        }
        added
    }

    /// 哪些前驱合用一份拷贝（每组一份，没列出的前驱留在原块上）。
    fn copy_groups(
        &self,
        mode: CopyMode,
        blocks: &BlockMap,
        sources: &[i32],
        entry: i32,
        dominators: &DominatorsMap,
        region_blocks: usize,
    ) -> Vec<Vec<i32>> {
        match mode {
            CopyMode::SwitchThread => {
                return sources
                    .iter()
                    .copied()
                    .filter(|source| Self::is_switch_dispatch(&blocks[source]))
                    .map(|source| vec![source])
                    .collect();
            }
            CopyMode::Terminal => {
                return sources.iter().skip(1).map(|source| vec![*source]).collect();
            }
            _ => {}
        }

        let chosen: Vec<i32> = if matches!(mode, CopyMode::Epilogue | CopyMode::CrossJump) {
            self.epilogue_sources(blocks, sources, entry, dominators, region_blocks)
        } else {
            sources.iter().skip(1).copied().collect()
        };
        // 收尾（Epilogue / CrossJump）每个前驱一份。
        if matches!(mode, CopyMode::Epilogue | CopyMode::CrossJump) {
            return chosen.iter().map(|source| vec![*source]).collect();
        }

        // 留在原块上的前驱（离开循环的边、或按惯例第一个前驱）所在的那一组整组留着。
        let keepers: HashSet<i32> = sources
            .iter()
            .copied()
            .filter(|source| !chosen.contains(source))
            .collect();
        self.group_by_subtree(sources, entry, dominators)
            .into_iter()
            .filter(|group| {
                !group.iter().any(|member| keepers.contains(member))
                    && group.iter().all(|member| chosen.contains(member))
            })
            .collect()
    }

    /// 前驱按 idom(入口) 在支配树上的哪棵子树分组，保持出现顺序。
    fn group_by_subtree(
        &self,
        sources: &[i32],
        entry: i32,
        dominators: &DominatorsMap,
    ) -> Vec<Vec<i32>> {
        let top = Self::immediate_dominator(dominators, entry);
        let above: Option<HashSet<i32>> = top.and_then(|head| dominators.get(&head).cloned());
        let mut groups: Vec<Vec<i32>> = Vec::new();
        let mut by_key: IndexMap<i32, usize> = IndexMap::new();
        for source in distinct_i32(sources.iter().copied()) {
            let mut key = source;
            if let (Some(idom), Some(above_set)) = (top, above.as_ref())
                && source != idom
                && let Some(chain) = dominators.get(&source)
                && chain.contains(&idom)
            {
                // chain 里 idom 以下的那些支配者里离 idom 最近的（支配集最小）就是 idom 在这条链上的孩子。
                let mut candidates: Vec<i32> = chain
                    .iter()
                    .copied()
                    .filter(|candidate| !above_set.contains(candidate))
                    .collect();
                candidates.sort_by(|a, b| {
                    let count_a = dominators.get(a).map_or(i32::MAX, |set| set.len() as i32);
                    let count_b = dominators.get(b).map_or(i32::MAX, |set| set.len() as i32);
                    count_a.cmp(&count_b).then_with(|| a.cmp(b))
                });
                if let Some(first) = candidates.first() {
                    key = *first;
                }
            }

            let index = match by_key.get(&key) {
                Some(index) => *index,
                None => {
                    let index = groups.len();
                    groups.push(Vec::new());
                    by_key.insert(key, index);
                    index
                }
            };
            groups[index].push(source);
        }
        groups
    }

    /// 同一个前驱可能有两条边都指向同一块，那仍然只算一个前驱。
    fn predecessors(&self, blocks: &BlockMap) -> PredecessorsMap {
        let mut result: PredecessorsMap = IndexMap::new();
        for id in sorted_keys(blocks) {
            for target in distinct_i32(self.successors(&blocks[&id])) {
                if !blocks.contains_key(&target) {
                    continue;
                }
                result.entry(target).or_default().push(id);
            }
        }
        result
    }

    fn successors(&self, block: &SemanticBlock) -> Vec<i32> {
        let mut result: Vec<i32> = Vec::new();
        if let Some(terminator) = StructuredStatementFactory::terminator(block) {
            match &terminator.kind {
                SemanticStatementKind::Branch { target_block } => {
                    result.push(*target_block);
                }
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    result.push(*true_block);
                    result.push(*false_block);
                }
                SemanticStatementKind::IndirectBranch { .. } => {
                    result.extend(self.switch_targets(block, terminator));
                }
                _ => {}
            }
        }
        result.extend(block.exception_successors.iter().copied());
        result
    }

    fn normal_targets(&self, block: &SemanticBlock) -> Vec<i32> {
        let Some(terminator) = StructuredStatementFactory::terminator(block) else {
            return Vec::new();
        };
        match &terminator.kind {
            SemanticStatementKind::Branch { target_block } => vec![*target_block],
            SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            } => vec![*true_block, *false_block],
            SemanticStatementKind::IndirectBranch { .. } => self.switch_targets(block, terminator),
            _ => Vec::new(),
        }
    }

    /// 跳转表的 case 目标；登记表里没有时按结构化用的提供者认 case 边，只为分析。
    fn switch_targets(&self, block: &SemanticBlock, indirect: &SemanticStatement) -> Vec<i32> {
        if let Some(address) = self.switch_address(block, indirect)
            && let Some(registry) = &self.jump_tables
            && let Some(table) = registry.try_get(address)
        {
            let mut targets: Vec<i32> = table.cases.iter().map(|(_, target)| target.0).collect();
            targets.push(table.default.0);
            return distinct_i32(targets);
        }
        if let (Some(method), Some(switches)) = (self.method, self.switches)
            && let Some(structure) = switches.get_switch(method, block)
        {
            let mut targets: Vec<i32> = structure
                .cases
                .iter()
                .map(|case| case.target_block)
                .collect();
            targets.push(structure.default_block);
            return distinct_i32(targets);
        }
        Vec::new()
    }

    fn switch_address_block(&self, block: &SemanticBlock) -> Option<u64> {
        match StructuredStatementFactory::terminator(block) {
            Some(terminator)
                if matches!(
                    terminator.kind,
                    SemanticStatementKind::IndirectBranch { .. }
                ) =>
            {
                self.switch_address(block, terminator)
            }
            _ => None,
        }
    }

    /// 分支指令地址在语句证据里，与 `JumpTableSwitchProvider.FindTable` 同一套规则。
    fn switch_address(&self, block: &SemanticBlock, indirect: &SemanticStatement) -> Option<u64> {
        let Some(registry) = &self.jump_tables else {
            return None;
        };
        if let Some(cached) = self.switch_addresses.borrow().get(&block.id) {
            return *cached;
        }
        let mut address: Option<u64> = None;
        for item in indirect.evidence.items() {
            if let Some(candidate) = item.address_start
                && registry.try_get(candidate).is_some()
            {
                address = Some(candidate);
                break;
            }
        }
        self.switch_addresses.borrow_mut().insert(block.id, address);
        address
    }

    fn is_switch_dispatch(block: &SemanticBlock) -> bool {
        matches!(
            StructuredStatementFactory::terminator(block).map(|statement| &statement.kind),
            Some(SemanticStatementKind::IndirectBranch { .. })
        )
    }

    /// 这个分发块的分支地址登记过表，且方法里没有别的块带着同一个地址。
    fn owns_switch_table(&self, blocks: &BlockMap, dispatch: i32) -> bool {
        let Some(address) = self.switch_address_block(&blocks[&dispatch]) else {
            return false;
        };
        blocks
            .values()
            .filter(|block| self.switch_address_block(block) == Some(address))
            .count()
            == 1
    }

    /// 空跳板（块里只有 `goto T`）不改变语义，却会制造假汇合点。把前驱改接到 T，空块删掉。
    fn collapse_empty_trampolines(
        &self,
        blocks: &mut BlockMap,
        entry: i32,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> i32 {
        let mut removed: i32 = 0;
        let mut changed = true;
        while changed {
            // NOTE(port): C# calls DecompilerCancellation.ThrowIfCancellationRequested() here (ambient).
            changed = false;
            let predecessors = self.predecessors(blocks);
            let dominators = self.build_dominators(blocks);
            let mut touched: HashSet<i32> = HashSet::new();
            let mut round_remaps: IndexMap<i32, i32> = IndexMap::new();
            let snapshot: Vec<SemanticBlock> = {
                let mut values = sorted_keys(blocks)
                    .into_iter()
                    .map(|id| blocks[&id].clone())
                    .collect::<Vec<_>>();
                values.sort_by_key(|block| block.id);
                values
            };
            for block in snapshot.iter() {
                if touched.contains(&block.id) {
                    continue;
                }
                let Some((sources, target_id)) = self.try_empty_join_trampoline(
                    blocks,
                    &predecessors,
                    &dominators,
                    entry,
                    block,
                ) else {
                    continue;
                };
                if touched.contains(&target_id)
                    || sources.iter().any(|source| touched.contains(source))
                {
                    continue;
                }
                let mut single_map: HashMap<i32, i32> = HashMap::new();
                single_map.insert(block.id, target_id);
                for pred in sources.iter() {
                    let rewritten_block = Self::rewrite(&blocks[pred], &single_map);
                    blocks.insert(*pred, rewritten_block);
                    touched.insert(*pred);
                }
                blocks.shift_remove(&block.id);
                touched.insert(block.id);
                touched.insert(target_id);
                round_remaps.insert(block.id, target_id);
                removed += 1;
                changed = true;
            }
            if !round_remaps.is_empty()
                && let Some(jump_tables) = jump_tables
            {
                // 同轮批量折叠的所有跳板一次性同步重映射到本方法跳转表。
                Self::remap_own_tables(blocks, &round_remaps, jump_tables);
            }
        }
        removed
    }

    /// 跳板折叠删掉的块号同步进跳转表，但只改本方法分发块自己的表。
    fn remap_own_tables(
        blocks: &BlockMap,
        remaps: &IndexMap<i32, i32>,
        jump_tables: &JumpTableRegistry,
    ) {
        let mut resolved: HashMap<i32, i32> = HashMap::new();
        for id in remaps.keys() {
            let mut current = *id;
            let mut seen: HashSet<i32> = HashSet::new();
            while seen.insert(current) {
                match remaps.get(&current) {
                    Some(next) => current = *next,
                    None => break,
                }
            }
            resolved.insert(*id, current);
        }
        for address in Self::own_switch_addresses(blocks.values(), jump_tables) {
            jump_tables.remap_cases(address, &resolved);
        }
    }

    /// 方法里各分发块（`br` 收尾）证据上登记过表的分支指令地址。
    fn own_switch_addresses<'a>(
        blocks: impl Iterator<Item = &'a SemanticBlock>,
        jump_tables: &JumpTableRegistry,
    ) -> HashSet<u64> {
        let mut addresses: HashSet<u64> = HashSet::new();
        for block in blocks {
            if !matches!(
                StructuredStatementFactory::terminator(block).map(|statement| &statement.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            ) {
                continue;
            }
            let Some(indirect) = StructuredStatementFactory::terminator(block) else {
                continue;
            };
            for item in indirect.evidence.items() {
                if let Some(address) = item.address_start
                    && jump_tables.try_get(address).is_some()
                {
                    addresses.insert(address);
                }
            }
        }
        addresses
    }

    fn try_empty_join_trampoline(
        &self,
        blocks: &BlockMap,
        predecessors: &PredecessorsMap,
        dominators: &DominatorsMap,
        entry: i32,
        block: &SemanticBlock,
    ) -> Option<(Vec<i32>, i32)> {
        if block.id == entry || block.statements.len() != 1 {
            return None;
        }
        let target_id = match &block.statements[0].kind {
            SemanticStatementKind::Branch { target_block } => *target_block,
            _ => return None,
        };
        if target_id == block.id {
            return None;
        }
        let target = blocks.get(&target_id)?;
        if Self::has_exception_edges(block) {
            return None;
        }
        if matches!(
            StructuredStatementFactory::terminator(target).map(|statement| &statement.kind),
            Some(SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
        ) {
            return None;
        }
        let sources = predecessors.get(&block.id)?;
        if sources.is_empty() {
            return None;
        }
        // 空 latch / continue 跳到循环头：目标支配这块，折叠会抹掉回边身份。
        if dominators
            .get(&block.id)
            .is_some_and(|dominated| dominated.contains(&target_id))
        {
            return None;
        }
        Some((sources.clone(), target_id))
    }

    fn has_exception_edges(block: &SemanticBlock) -> bool {
        !block.exception_successors.is_empty()
    }

    /// 落地点，以及沿「纯转发块」折叠之后的真处理器。
    fn landing_pads_with_handlers(&self, blocks: &BlockMap) -> HashSet<i32> {
        let pads: HashSet<i32> = blocks
            .values()
            .flat_map(|block| block.exception_successors.iter().copied())
            .collect();
        let mut result: HashSet<i32> = pads.clone();
        for pad in pads.iter().copied().collect::<Vec<_>>() {
            let mut visited: HashSet<i32> = HashSet::new();
            let mut current = pad;
            while visited.insert(current) {
                let Some(node) = blocks.get(&current) else {
                    break;
                };
                if !node.exception_successors.is_empty() {
                    break;
                }
                let branch_target = match StructuredStatementFactory::terminator(node)
                    .map(|statement| &statement.kind)
                {
                    Some(SemanticStatementKind::Branch { target_block }) => *target_block,
                    _ => break,
                };
                if !(node.statements.len() == 1
                    || self.shares_catch_prologue(blocks, &pads, branch_target))
                {
                    break;
                }
                current = branch_target;
                result.insert(current);
            }
        }
        result
    }

    /// 汇合点的普通前驱全是落地点：那是同一个 catch 的几份序言汇到一处。
    fn shares_catch_prologue(&self, blocks: &BlockMap, pads: &HashSet<i32>, target: i32) -> bool {
        let sources = self.normal_predecessors(blocks, target);
        sources.len() > 1 && sources.iter().all(|source| pads.contains(source))
    }

    fn try_copyable_region(
        &self,
        blocks: &BlockMap,
        predecessors: &PredecessorsMap,
        entry: i32,
        mode: CopyMode,
        dominators: Option<&DominatorsMap>,
    ) -> Option<Vec<i32>> {
        match mode {
            CopyMode::ThinJoin => self.try_thin_join_block(blocks, predecessors, entry, dominators),
            CopyMode::WorkChain => self.try_work_chain_region(blocks, entry, dominators),
            CopyMode::Epilogue => self.try_epilogue_region(blocks, entry, dominators),
            CopyMode::CrossJump => self.try_cross_jump_region(blocks, entry, dominators),
            CopyMode::SwitchThread => {
                self.try_switch_thread_region(blocks, predecessors, entry, dominators)
            }
            CopyMode::Terminal => {
                let owned: DominatorsMap;
                let dominators = match dominators {
                    Some(dominators) => dominators,
                    None => {
                        owned = self.build_dominators(blocks);
                        &owned
                    }
                };
                self.try_terminal_join_region(blocks, entry, dominators)
            }
        }
    }

    fn try_terminal_join_region(
        &self,
        blocks: &BlockMap,
        entry: i32,
        dominators: &DominatorsMap,
    ) -> Option<Vec<i32>> {
        if self.is_if_else_join(blocks, entry, dominators, false) {
            return None;
        }
        self.try_terminal_region(blocks, entry)
    }

    fn try_switch_thread_region(
        &self,
        blocks: &BlockMap,
        predecessors: &PredecessorsMap,
        entry: i32,
        dominators: Option<&DominatorsMap>,
    ) -> Option<Vec<i32>> {
        let owned: DominatorsMap;
        let dominators = match dominators {
            Some(dominators) => dominators,
            None => {
                owned = self.build_dominators(blocks);
                &owned
            }
        };
        let start = blocks.get(&entry)?;
        let sources = predecessors.get(&entry)?;
        if sources
            .iter()
            .filter(|source| Self::is_switch_dispatch(&blocks[*source]))
            .count()
            != 1
            || sources
                .iter()
                .filter(|source| !Self::is_switch_dispatch(&blocks[*source]))
                .count()
                == 0
        {
            return None;
        }
        if matches!(
            StructuredStatementFactory::terminator(start).map(|statement| &statement.kind),
            Some(SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
        ) {
            return None;
        }
        // 回边跳板不是体：复制会把 latch 拆开。
        if let Some(back) = Self::unique_branch_target(start)
            && dominators
                .get(&entry)
                .is_some_and(|entry_dominators| entry_dominators.contains(&back))
        {
            return None;
        }
        let members = self.try_dominated_work_region(blocks, entry, dominators)?;
        if members.len() > Self::MAXIMUM_SWITCH_THREAD_BLOCKS
            || self.has_internal_back_edge(blocks, &members, dominators)
        {
            return None;
        }
        let mut statements: i32 = 0;
        let mut payload: i32 = 0;
        for id in members.iter() {
            let block = &blocks[id];
            if Self::has_exception_edges(block) || Self::is_switch_dispatch(block) {
                return None;
            }
            statements += block.statements.len() as i32;
            payload += block
                .statements
                .iter()
                .filter(|statement| !StructuredStatementFactory::is_terminator(statement))
                .count() as i32;
        }
        if payload == 0 || statements > Self::MAXIMUM_SWITCH_THREAD_STATEMENTS {
            return None;
        }
        Some(members)
    }

    fn try_cross_jump_region(
        &self,
        blocks: &BlockMap,
        entry: i32,
        dominators: Option<&DominatorsMap>,
    ) -> Option<Vec<i32>> {
        let owned: DominatorsMap;
        let dominators = match dominators {
            Some(dominators) => dominators,
            None => {
                owned = self.build_dominators(blocks);
                &owned
            }
        };
        let start = blocks.get(&entry)?;
        if self.normal_predecessors(blocks, entry).len() < 2 {
            return None;
        }
        if self.is_if_else_join(blocks, entry, dominators, true) {
            Self::trace_skip(entry, "if-else 汇合");
            return None;
        }
        if self.is_loop_exit_join(
            blocks,
            &self.normal_predecessors(blocks, entry),
            entry,
            dominators,
        ) {
            Self::trace_skip(entry, "循环出口汇合");
            return None;
        }
        // 回边跳板不是重合段：复制会把一条 latch 拆成多条，循环形状就认不出来了。
        if let Some(back) = Self::unique_branch_target(start)
            && dominators
                .get(&entry)
                .is_some_and(|entry_dominators| entry_dominators.contains(&back))
        {
            Self::trace_skip(entry, "回边跳板");
            return None;
        }
        let Some(members) = self.try_dominated_work_region(blocks, entry, dominators) else {
            Self::trace_skip(entry, "段太大 / 含环 / 含 latch");
            return None;
        };
        if members.len() > Self::MAXIMUM_CROSS_JUMP_BLOCKS
            || self.has_internal_back_edge(blocks, &members, dominators)
            || self.jumps_back_out_of(blocks, &members, entry, dominators)
        {
            Self::trace_skip(entry, "段太大 / 含环 / 含 latch");
            return None;
        }
        let mut statements: i32 = 0;
        let mut payload: i32 = 0;
        for id in members.iter() {
            let block = &blocks[id];
            if Self::has_exception_edges(block) {
                Self::trace_skip(entry, &format!("B{id} 挂着异常边"));
                return None;
            }
            statements += block.statements.len() as i32;
            payload += block
                .statements
                .iter()
                .filter(|statement| !StructuredStatementFactory::is_terminator(statement))
                .count() as i32;
        }
        // 段里没有载荷就不是重合出来的代码，只是个汇合点。
        if payload == 0 || statements > Self::MAXIMUM_CROSS_JUMP_STATEMENTS {
            Self::trace_skip(
                entry,
                if payload == 0 {
                    "没有载荷"
                } else {
                    "语句太多"
                },
            );
            return None;
        }
        Some(members)
    }

    /// IL2CPP_TRACE_TAILDUP=2：中段重合段（CrossJump）每个被拒的汇合块及原因。
    fn trace_skip(entry: i32, reason: &str) {
        if trace_skips_enabled() {
            eprintln!("[taildup-skip CrossJump] B{entry}：{reason}");
        }
    }

    /// 挑哪些前驱该拿到自己的一份 epilogue。
    fn epilogue_sources(
        &self,
        blocks: &BlockMap,
        sources: &[i32],
        entry: i32,
        dominators: &DominatorsMap,
        region_blocks: usize,
    ) -> Vec<i32> {
        // 返回常量的光秃 return 是 clang 的尾巴合并：每个前驱各拿一份，循环里的也一样。
        if Self::is_bare_constant_return(&blocks[&entry]) {
            return sources.iter().skip(1).copied().collect();
        }
        if self.is_loop_exit_join(blocks, sources, entry, dominators) {
            return Vec::new();
        }
        let mut outside: Vec<i32> = Vec::new();
        let mut inside: i32 = 0;
        let loops = self.natural_loops(blocks, dominators);
        // 本趟从入口走不到的块没有支配信息：当成在里面（留原块）。
        let reachable = self.reachable_from_entry(blocks);
        for source in sources.iter().copied() {
            if !reachable.contains(&source) {
                inside += 1;
                continue;
            }
            if let Some(enclosing) = loops
                .iter()
                .find(|body| body.contains(&source) && !body.contains(&entry))
            {
                if trace_skips_enabled() {
                    let mut ordered: Vec<i32> = enclosing.iter().copied().collect();
                    ordered.sort_unstable();
                    eprintln!(
                        "[taildup-loop] B{entry} 前驱 B{source} 在不含入口的循环 {{{}}} 里",
                        ordered
                            .iter()
                            .map(|id| format!("B{id}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    );
                }
                inside += 1;
            } else if region_blocks > 1
                && loops
                    .iter()
                    .any(|body| body.contains(&source) && body.contains(&entry))
            {
                if trace_skips_enabled() {
                    eprintln!(
                        "[taildup-loop] B{entry} 前驱 B{source} 与尾巴同在循环里、区域 {region_blocks} 块：不复制"
                    );
                }
                inside += 1;
            } else {
                outside.push(source);
            }
        }
        if inside > 0 {
            // 循环内的边保留原块，循环外的边可以各拿一份。
            return outside;
        }
        outside.iter().skip(1).copied().collect()
    }

    /// 各自然循环的体：每条回边 u → h（h 支配 u）圈出 h 加上不经过 h 能走到 u 的块。
    fn natural_loops(&self, blocks: &BlockMap, dominators: &DominatorsMap) -> Vec<HashSet<i32>> {
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut latches: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for id in sorted_keys(blocks) {
            for target in distinct_i32(self.normal_targets(&blocks[&id])) {
                if !blocks.contains_key(&target) {
                    continue;
                }
                predecessors.entry(target).or_default().push(id);
                if dominators
                    .get(&id)
                    .is_some_and(|dominating| dominating.contains(&target))
                {
                    latches.entry(target).or_default().push(id);
                }
            }
        }
        let mut header_keys: Vec<i32> = latches.keys().copied().collect();
        header_keys.sort_unstable();
        let mut loops: Vec<HashSet<i32>> = Vec::new();
        for header in header_keys {
            let tails = latches.get(&header).cloned().unwrap_or_default();
            let mut body: HashSet<i32> = HashSet::new();
            body.insert(header);
            let mut pending: Vec<i32> = Vec::new();
            for tail in tails.iter() {
                if body.insert(*tail) {
                    pending.push(*tail);
                }
            }
            while let Some(current) = pending.pop() {
                let sources = predecessors.get(&current).cloned().unwrap_or_default();
                for source in sources.iter() {
                    if body.insert(*source) {
                        pending.push(*source);
                    }
                }
            }
            loops.push(body);
        }
        loops
    }

    /// 段里有块跳回包住入口的循环头（支配入口的块）：段里含着 latch。
    fn jumps_back_out_of(
        &self,
        blocks: &BlockMap,
        members: &[i32],
        entry: i32,
        dominators: &DominatorsMap,
    ) -> bool {
        let Some(entry_dominators) = dominators.get(&entry) else {
            return false;
        };
        members.iter().any(|id| {
            blocks.get(id).is_some_and(|block| {
                self.normal_targets(block)
                    .iter()
                    .any(|target| entry_dominators.contains(target))
            })
        })
    }

    /// 只有一句 `return 常量` 的块。
    fn is_bare_constant_return(block: &SemanticBlock) -> bool {
        block.exception_successors.is_empty()
            && block.statements.len() == 1
            && matches!(
                &block.statements[0].kind,
                SemanticStatementKind::Return { value: Some(value) }
                    if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            )
    }

    fn try_epilogue_region(
        &self,
        blocks: &BlockMap,
        entry: i32,
        dominators: Option<&DominatorsMap>,
    ) -> Option<Vec<i32>> {
        let owned: DominatorsMap;
        let dominators = match dominators {
            Some(dominators) => dominators,
            None => {
                owned = self.build_dominators(blocks);
                &owned
            }
        };
        if self.is_if_else_join(blocks, entry, dominators, true)
            || self.is_loop_exit_join(
                blocks,
                &self.normal_predecessors(blocks, entry),
                entry,
                dominators,
            )
        {
            return None;
        }

        let mut members: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![entry];
        let mut statements: i32 = 0;
        let mut payload: i32 = 0;
        let mut visible: i32 = 0;
        let mut exits: i32 = 0;
        while let Some(current) = pending.pop() {
            if !seen.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                return None;
            };
            if members.len() >= Self::MAXIMUM_EPILOGUE_BLOCKS || Self::has_exception_edges(block) {
                return None;
            }
            let terminator = StructuredStatementFactory::terminator(block);
            let terminator_kind = terminator.map(|statement| &statement.kind);
            if !matches!(
                terminator_kind,
                Some(
                    SemanticStatementKind::Return { .. }
                        | SemanticStatementKind::Throw { .. }
                        | SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                )
            ) {
                return None;
            }
            if matches!(
                terminator_kind,
                Some(SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
            ) {
                exits += 1;
            }
            members.push(current);
            statements += block.statements.len() as i32;
            payload += block
                .statements
                .iter()
                .filter(|statement| !StructuredStatementFactory::is_terminator(statement))
                .count() as i32;
            visible += block
                .statements
                .iter()
                .filter(|statement| {
                    !StructuredStatementFactory::is_terminator(statement)
                        && !StructuredStatementFactory::is_renaming_copy(statement)
                        && (self.epilogue_budget != Some(0)
                            || StructuredStatementFactory::has_effect(statement))
                })
                .count() as i32;
            if statements > Self::MAXIMUM_EPILOGUE_STATEMENTS {
                return None;
            }
            for target in self.successors(block) {
                // 回到入口就是环；环上的块复制之后语义不再等价。
                if target == entry {
                    return None;
                }
                pending.push(target);
            }
        }

        // 段里必须真的收尾（否则不是 epilogue），且必须带载荷（否则是光秃 return）——
        // 例外是返回常量的光秃 return（见 IsBareConstantReturn）。
        if exits == 0
            || members.is_empty()
            || (payload == 0
                && !(members.len() == 1 && Self::is_bare_constant_return(&blocks[&entry])))
        {
            return None;
        }
        if let Some(budget) = self.epilogue_budget
            && visible > budget
        {
            return None;
        }
        // 确认 epilogue 区域内部完全无环。
        let member_set: HashSet<i32> = members.iter().copied().collect();
        if self.has_internal_cycle(entry, &member_set, blocks) {
            return None;
        }
        Some(members)
    }

    fn has_internal_cycle(&self, entry: i32, member_set: &HashSet<i32>, blocks: &BlockMap) -> bool {
        // 0 = 未访问，1 = 递归栈中（灰），2 = 已完成（黑）
        let mut color: HashMap<i32, i32> = HashMap::new();
        self.dfs_internal_cycle(entry, member_set, blocks, &mut color)
    }

    fn dfs_internal_cycle(
        &self,
        id: i32,
        member_set: &HashSet<i32>,
        blocks: &BlockMap,
        color: &mut HashMap<i32, i32>,
    ) -> bool {
        color.insert(id, 1);
        if let Some(block) = blocks.get(&id) {
            for target in self.successors(block) {
                if !member_set.contains(&target) {
                    continue;
                }
                let state = *color.get(&target).unwrap_or(&0);
                if state == 1
                    || (state == 0 && self.dfs_internal_cycle(target, member_set, blocks, color))
                {
                    return true;
                }
            }
        }
        color.insert(id, 2);
        false
    }

    fn try_work_chain_region(
        &self,
        blocks: &BlockMap,
        entry: i32,
        dominators: Option<&DominatorsMap>,
    ) -> Option<Vec<i32>> {
        let start = blocks.get(&entry)?;
        if matches!(
            StructuredStatementFactory::terminator(start).map(|statement| &statement.kind),
            Some(SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
        ) {
            return None;
        }
        let owned: DominatorsMap;
        let dominators = match dominators {
            Some(dominators) => dominators,
            None => {
                owned = self.build_dominators(blocks);
                &owned
            }
        };
        // 回边跳板（空 latch / i++ 后 goto 头）不是 then 工作链。
        if let Some(back) = Self::unique_branch_target(start)
            && dominators
                .get(&entry)
                .is_some_and(|entry_dom| entry_dom.contains(&back))
        {
            return None;
        }
        let sources = self.normal_predecessors(blocks, entry);
        if sources.len() < 2
            || self.is_loop_exit_join(blocks, &sources, entry, dominators)
            || !self.is_or_then_fan_in(blocks, &sources, entry, Some(dominators))
            || sources
                .iter()
                .any(|pred| self.reaches_forward(blocks, entry, *pred, dominators))
        {
            return None;
        }
        if self.is_if_else_join(blocks, entry, dominators, false) {
            return None;
        }
        let members = self.try_dominated_work_region(blocks, entry, dominators)?;
        if (sources.len() - 1) * members.len() > Self::MAXIMUM_WORK_CHAIN_BLOCKS_I32 as usize
            || self.has_internal_back_edge(blocks, &members, dominators)
            || members.iter().any(|id| {
                self.normal_targets(&blocks[id]).iter().any(|target| {
                    dominators
                        .get(&entry)
                        .is_some_and(|entry_dom| entry_dom.contains(target))
                })
            })
        {
            return None;
        }
        Some(members)
    }

    /// 从入口沿普通边走到「不再受入口支配」的前沿。
    fn try_dominated_work_region(
        &self,
        blocks: &BlockMap,
        entry: i32,
        dominators: &DominatorsMap,
    ) -> Option<Vec<i32>> {
        let mut members: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        pending.push_back(entry);
        let mut statements: i32 = 0;
        while let Some(current) = pending.pop_front() {
            if !seen.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            if current != entry
                && !dominators
                    .get(&current)
                    .is_some_and(|dominated| dominated.contains(&entry))
            {
                continue;
            }
            members.push(current);
            statements += block.statements.len() as i32;
            if members.len() > Self::MAXIMUM_WORK_CHAIN_BLOCKS
                || statements > Self::MAXIMUM_WORK_CHAIN_STATEMENTS
            {
                return None;
            }
            for next in self.normal_targets(block) {
                if dominators
                    .get(&current)
                    .is_some_and(|current_dom| current_dom.contains(&next))
                {
                    continue;
                }
                // 越界 throw 尾巴由 Terminal 模式按前驱拆；圈进工作链只会把体积撑过预算。
                if self.try_terminal_region(blocks, next).is_some() {
                    continue;
                }
                pending.push_back(next);
            }
        }
        if members.is_empty() {
            return None;
        }
        // 确认 epilogue 区域内部完全无环。
        let member_set: HashSet<i32> = members.iter().copied().collect();
        if self.has_internal_cycle(entry, &member_set, blocks) {
            return None;
        }
        Some(members)
    }

    fn has_internal_back_edge(
        &self,
        blocks: &BlockMap,
        members: &[i32],
        dominators: &DominatorsMap,
    ) -> bool {
        let region: HashSet<i32> = members.iter().copied().collect();
        for id in members.iter() {
            let Some(block) = blocks.get(id) else {
                continue;
            };
            let Some(dominating) = dominators.get(id) else {
                continue;
            };
            for target in self.normal_targets(block) {
                if region.contains(&target) && dominating.contains(&target) {
                    return true;
                }
            }
        }
        false
    }

    /// 入口是某颗 if 两臂的汇合点，不是 `if (a || b) 工作` 的 then。
    fn is_if_else_join(
        &self,
        blocks: &BlockMap,
        entry: i32,
        dominators: &DominatorsMap,
        return_is_side_exit: bool,
    ) -> bool {
        let Some(idom) = Self::immediate_dominator(dominators, entry) else {
            return false;
        };
        let Some(head) = blocks.get(&idom) else {
            return false;
        };
        let (true_block, false_block) =
            match StructuredStatementFactory::terminator(head).map(|statement| &statement.kind) {
                Some(SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) => (*true_block, *false_block),
                _ => return false,
            };
        self.all_normal_paths_hit(blocks, true_block, entry, dominators, return_is_side_exit)
            && self.all_normal_paths_hit(
                blocks,
                false_block,
                entry,
                dominators,
                return_is_side_exit,
            )
    }

    fn immediate_dominator(dominators: &DominatorsMap, id: i32) -> Option<i32> {
        let dominated = dominators.get(&id)?;
        if dominated.len() <= 1 {
            return None;
        }
        let mut candidates: Vec<i32> = dominated
            .iter()
            .copied()
            .filter(|candidate| *candidate != id)
            .collect();
        candidates.sort_by(|a, b| {
            let count_a = dominators.get(a).map_or(0, |set| set.len());
            let count_b = dominators.get(b).map_or(0, |set| set.len());
            count_b.cmp(&count_a).then_with(|| a.cmp(b))
        });
        candidates.first().copied()
    }

    fn all_normal_paths_hit(
        &self,
        blocks: &BlockMap,
        start: i32,
        join: i32,
        dominators: &DominatorsMap,
        return_is_side_exit: bool,
    ) -> bool {
        if start == join {
            return true;
        }
        let mut seen: HashSet<(i32, bool)> = HashSet::new();
        let mut pending: Vec<(i32, bool)> = vec![(start, false)];
        let mut hit = false;
        // 臂里整个包着的环不算离开钻石——除非汇合块只是一句光秃的常量 return。
        let inner_loops_stay = !(blocks.get(&join).is_some_and(Self::is_bare_constant_return));
        while let Some((current, carried)) = pending.pop() {
            if current == join {
                hit = true;
                continue;
            }
            if !seen.insert((current, carried)) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            let terminator = StructuredStatementFactory::terminator(block);
            if matches!(
                terminator.map(|statement| &statement.kind),
                Some(SemanticStatementKind::Throw { .. })
            ) {
                continue;
            }
            // 关掉开关时载荷恒为 false，去重键退化成"只按块号"。
            let payload = return_is_side_exit
                && (carried
                    || block
                        .statements
                        .iter()
                        .any(|statement| !StructuredStatementFactory::is_terminator(statement)));
            if return_is_side_exit
                && matches!(
                    terminator.map(|statement| &statement.kind),
                    Some(SemanticStatementKind::Return { .. })
                )
            {
                if payload {
                    return false;
                }
                continue;
            }
            let targets = self.normal_targets(block);
            if targets.is_empty() {
                return false;
            }
            let mut forwarded = false;
            let mut inner_loop = false;
            for next in targets.iter() {
                if dominators
                    .get(&current)
                    .is_some_and(|current_dom| current_dom.contains(next))
                {
                    // 回到这一臂自己的环头只是绕回去；回到臂外的环头才是离开了钻石。
                    inner_loop |= inner_loops_stay
                        && dominators
                            .get(next)
                            .is_some_and(|header_dom| header_dom.contains(&start));
                    continue;
                }
                forwarded = true;
                pending.push((*next, payload));
            }
            // 只剩回边、而且回的是臂外的环：这条路径没撞上 join 就离开了钻石。
            if !forwarded && !inner_loop {
                return false;
            }
        }
        hit
    }

    /// 只看无条件 `goto` / 条件真假边。调用上的异常边是侧出口，不当成工作链的后继。
    fn unique_branch_target(block: &SemanticBlock) -> Option<i32> {
        match StructuredStatementFactory::terminator(block).map(|statement| &statement.kind) {
            Some(SemanticStatementKind::Branch { target_block }) if *target_block != block.id => {
                Some(*target_block)
            }
            _ => None,
        }
    }

    fn normal_predecessors(&self, blocks: &BlockMap, id: i32) -> Vec<i32> {
        let mut result: Vec<i32> = Vec::new();
        for block_id in sorted_keys(blocks) {
            let block = &blocks[&block_id];
            let Some(terminator) = StructuredStatementFactory::terminator(block) else {
                continue;
            };
            match &terminator.kind {
                SemanticStatementKind::Branch { target_block } if *target_block == id => {
                    result.push(block.id);
                }
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } if *true_block == id || *false_block == id => {
                    result.push(block.id);
                }
                SemanticStatementKind::IndirectBranch { .. }
                    if self.switch_targets(block, terminator).contains(&id) =>
                {
                    result.push(block.id);
                }
                _ => {}
            }
        }
        result
    }

    /// 多前驱的薄赋值块（`_holdTime = 0; goto 汇合`）。只复制这一块，后继仍共享。
    fn try_thin_join_block(
        &self,
        blocks: &BlockMap,
        predecessors: &PredecessorsMap,
        entry: i32,
        dominators: Option<&DominatorsMap>,
    ) -> Option<Vec<i32>> {
        let owned: DominatorsMap;
        let dominators = match dominators {
            Some(dominators) => dominators,
            None => {
                owned = self.build_dominators(blocks);
                &owned
            }
        };
        let block = blocks.get(&entry)?;
        let branch_target =
            match StructuredStatementFactory::terminator(block).map(|statement| &statement.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => *target_block,
                _ => return None,
            };
        if branch_target == entry {
            return None;
        }
        let sources = predecessors.get(&entry)?;
        if let Some(latch) = Self::unique_branch_target(block)
            && dominators
                .get(&entry)
                .is_some_and(|entry_dom| entry_dom.contains(&latch))
        {
            return None;
        }
        if sources
            .iter()
            .any(|pred| self.reaches_forward(blocks, entry, *pred, dominators))
            || self.is_if_else_join(blocks, entry, dominators, false)
            || !self.is_duplicable_join(blocks, sources, entry)
        {
            return None;
        }
        let payload: Vec<&SemanticStatement> = block
            .statements
            .iter()
            .filter(|statement| !matches!(statement.kind, SemanticStatementKind::Branch { .. }))
            .collect();
        if payload.is_empty()
            || payload.len() > 5
            || payload.iter().any(|statement| {
                !matches!(
                    statement.kind,
                    SemanticStatementKind::Assign { .. }
                        | SemanticStatementKind::StoreIntrinsic { .. }
                )
            })
        {
            return None;
        }
        // 一侧是方法调用、一侧跳过调用落到这块：这是 if 之后的续流，不是薄赋值汇合。
        let fat = sources
            .iter()
            .filter(|pred| self.block_has_call_by_id(blocks, **pred))
            .count();
        if fat > 0 && fat < sources.len() {
            return None;
        }
        Some(vec![entry])
    }

    fn is_duplicable_join(&self, blocks: &BlockMap, sources: &[i32], entry: i32) -> bool {
        sources
            .iter()
            .any(|pred| self.is_skip_into(blocks, *pred, entry, false, None))
            || (sources.len() >= 2
                && sources
                    .iter()
                    .all(|pred| Self::is_unconditional_jump_to(blocks, *pred, entry)))
    }

    fn is_unconditional_jump_to(blocks: &BlockMap, id: i32, entry: i32) -> bool {
        let Some(block) = blocks.get(&id) else {
            return false;
        };
        matches!(
            StructuredStatementFactory::terminator(block).map(|statement| &statement.kind),
            Some(SemanticStatementKind::Branch { target_block }) if *target_block == entry
        )
    }

    /// 前驱是空跳板，或条件一侧直达本块、另一侧绕一圈也回到本块。
    fn is_skip_into(
        &self,
        blocks: &BlockMap,
        pred: i32,
        entry: i32,
        allow_call_on_other_path: bool,
        dominators: Option<&DominatorsMap>,
    ) -> bool {
        let Some(block) = blocks.get(&pred) else {
            return false;
        };
        if block.statements.len() == 1
            && matches!(
                &block.statements[0].kind,
                SemanticStatementKind::Branch { target_block } if *target_block == entry
            )
        {
            return true;
        }
        let (true_block, false_block) =
            match StructuredStatementFactory::terminator(block).map(|statement| &statement.kind) {
                Some(SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) => (*true_block, *false_block),
                _ => return false,
            };
        if true_block == entry {
            return self.forward_reach(blocks, false_block, entry, dominators)
                && (allow_call_on_other_path || !self.path_has_call(blocks, false_block, entry));
        }
        false_block == entry
            && self.forward_reach(blocks, true_block, entry, dominators)
            && (allow_call_on_other_path || !self.path_has_call(blocks, true_block, entry))
    }

    /// 另一侧若要先做方法调用再回到汇合，那是 `if (a || b) 工作; 续流` 的 then，不是薄赋值 skip-into。
    fn path_has_call(&self, blocks: &BlockMap, start: i32, target: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(current) = pending.pop() {
            if current == target || !seen.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            if Self::block_has_call(block) {
                return true;
            }
            for next in self.successors(block) {
                pending.push(next);
            }
        }
        false
    }

    fn block_has_call_by_id(&self, blocks: &BlockMap, id: i32) -> bool {
        blocks.get(&id).is_some_and(Self::block_has_call)
    }

    fn block_has_call(block: &SemanticBlock) -> bool {
        block
            .statements
            .iter()
            .any(|statement| match &statement.kind {
                SemanticStatementKind::Expression { .. } => true,
                SemanticStatementKind::Assign { value, .. } => {
                    matches!(value.kind, SemanticExpressionKind::Call { .. })
                }
                _ => false,
            })
    }

    /// `if (a || b || c) 工作` 折叠空跳板之后，每个条件都有一侧直达 then。
    fn is_or_then_fan_in(
        &self,
        blocks: &BlockMap,
        sources: &[i32],
        entry: i32,
        dominators: Option<&DominatorsMap>,
    ) -> bool {
        let mut or_arms = 0;
        let mut jumps = 0;
        for pred in sources.iter() {
            if Self::is_unconditional_jump_to(blocks, *pred, entry) {
                jumps += 1;
            } else if self.is_or_arm_into(blocks, *pred, entry, dominators) {
                or_arms += 1;
            } else {
                return false;
            }
        }
        or_arms >= 2 || jumps == sources.len()
    }

    /// 条件恰好一侧进 then。另一侧是否还能走到 then 不重要：OR 链中间臂会，最后一臂不会。
    fn is_or_arm_into(
        &self,
        blocks: &BlockMap,
        pred: i32,
        entry: i32,
        dominators: Option<&DominatorsMap>,
    ) -> bool {
        let Some(block) = blocks.get(&pred) else {
            return false;
        };
        let (true_block, false_block) =
            match StructuredStatementFactory::terminator(block).map(|statement| &statement.kind) {
                Some(SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) => (*true_block, *false_block),
                _ => return false,
            };
        if (true_block == entry) == (false_block == entry) {
            return false;
        }
        // counted for 的 latch：一侧出循环，另一侧是回边。那是循环出口，不是 OR then。
        let other = if true_block == entry {
            false_block
        } else {
            true_block
        };
        match dominators {
            None => true,
            Some(dominators) => match dominators.get(&pred) {
                None => true,
                Some(pred_dom) => !pred_dom.contains(&other),
            },
        }
    }

    /// 自然循环的 latch：某一后继支配自己，或先经过空 continue 跳板再回到支配自己的头。
    fn is_loop_latch(&self, blocks: &BlockMap, id: i32, dominators: &DominatorsMap) -> bool {
        let Some(block) = blocks.get(&id) else {
            return false;
        };
        let Some(dominating) = dominators.get(&id) else {
            return false;
        };
        for target in self.normal_targets(block) {
            let mut current = target;
            for _hops in 0..4 {
                if dominating.contains(&current) {
                    return true;
                }
                if !Self::is_empty_payload_block(blocks, current) {
                    break;
                }
                let Some(current_block) = blocks.get(&current) else {
                    break;
                };
                let Some(next) = Self::unique_branch_target(current_block) else {
                    break;
                };
                if next == current {
                    break;
                }
                current = next;
            }
        }
        false
    }

    /// counted for / while 的出口汇合：一边是 latch（或它前面的空跳板），另一边是循环没进时的跳过臂。
    fn is_loop_exit_join(
        &self,
        blocks: &BlockMap,
        sources: &[i32],
        entry: i32,
        dominators: &DominatorsMap,
    ) -> bool {
        sources
            .iter()
            .any(|source| self.comes_from_latch(blocks, *source, entry, dominators))
    }

    fn comes_from_latch(
        &self,
        blocks: &BlockMap,
        start: i32,
        join: i32,
        dominators: &DominatorsMap,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = start;
        let mut incoming = join;
        while seen.insert(current) {
            if self.is_loop_latch(blocks, current, dominators)
                || self.is_latch_exit_arm(blocks, current, incoming, dominators)
            {
                return true;
            }
            let mut preds: Vec<i32> = Vec::new();
            for pred in self.normal_predecessors(blocks, current) {
                if self.is_loop_latch(blocks, pred, dominators)
                    || self.is_latch_exit_arm(blocks, pred, current, dominators)
                    || (Self::is_empty_payload_block(blocks, pred)
                        && Self::is_unconditional_jump_to(blocks, pred, current))
                {
                    preds.push(pred);
                }
            }
            if preds.is_empty() {
                return false;
            }
            if preds.iter().any(|pred| {
                self.is_loop_latch(blocks, *pred, dominators)
                    || self.is_latch_exit_arm(blocks, *pred, current, dominators)
            }) {
                return true;
            }
            if preds.len() != 1 {
                return false;
            }
            incoming = current;
            current = preds[0];
        }
        false
    }

    /// 条件一侧进 `join`，另一侧是回边。
    fn is_latch_exit_arm(
        &self,
        blocks: &BlockMap,
        pred: i32,
        join: i32,
        dominators: &DominatorsMap,
    ) -> bool {
        let Some(block) = blocks.get(&pred) else {
            return false;
        };
        let (true_block, false_block) =
            match StructuredStatementFactory::terminator(block).map(|statement| &statement.kind) {
                Some(SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) => (*true_block, *false_block),
                _ => return false,
            };
        if (true_block == join) == (false_block == join) {
            return false;
        }
        let Some(pred_dom) = dominators.get(&pred) else {
            return false;
        };
        let other = if true_block == join {
            false_block
        } else {
            true_block
        };
        pred_dom.contains(&other)
    }

    fn is_empty_payload_block(blocks: &BlockMap, id: i32) -> bool {
        let Some(block) = blocks.get(&id) else {
            return false;
        };
        block.statements.len() == 1
            && matches!(
                block.statements[0].kind,
                SemanticStatementKind::Branch { .. }
            )
    }

    fn forward_reach(
        &self,
        blocks: &BlockMap,
        start: i32,
        target: i32,
        dominators: Option<&DominatorsMap>,
    ) -> bool {
        match dominators {
            None => self.reaches(blocks, start, target),
            Some(dominators) => self.reaches_forward(blocks, start, target, dominators),
        }
    }

    /// 顺着支配树向下走，不顺着回边。
    fn reaches_forward(
        &self,
        blocks: &BlockMap,
        start: i32,
        target: i32,
        dominators: &DominatorsMap,
    ) -> bool {
        if start == target {
            return true;
        }
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(current) = pending.pop() {
            if !seen.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            for next in self.successors(block) {
                if next == target {
                    return true;
                }
                if dominators
                    .get(&current)
                    .is_some_and(|dom| dom.contains(&next))
                {
                    continue;
                }
                pending.push(next);
            }
        }
        false
    }

    /// 普通边支配树，根是方法入口，只在入口走得到的块上算。
    fn build_dominators(&self, blocks: &BlockMap) -> DominatorsMap {
        let ids = self.reachable_from_entry(blocks);
        let mut sorted_ids: Vec<i32> = ids.iter().copied().collect();
        sorted_ids.sort_unstable();
        let count = sorted_ids.len();
        let index_of: IndexMap<i32, usize> = sorted_ids
            .iter()
            .enumerate()
            .map(|(index, id)| (*id, index))
            .collect();
        let mut predecessors: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut successors: Vec<Vec<usize>> = vec![Vec::new(); count];
        for block in blocks.values() {
            if !ids.contains(&block.id) {
                continue;
            }
            let Some(&from) = index_of.get(&block.id) else {
                continue;
            };
            let Some(terminator) = StructuredStatementFactory::terminator(block) else {
                continue;
            };
            let mut push = |target: i32,
                            predecessors: &mut Vec<Vec<usize>>,
                            successors: &mut Vec<Vec<usize>>| {
                if let Some(&to) = index_of.get(&target) {
                    predecessors[to].push(from);
                    successors[from].push(to);
                }
            };
            match &terminator.kind {
                SemanticStatementKind::Branch { target_block } => {
                    push(*target_block, &mut predecessors, &mut successors);
                }
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    push(*true_block, &mut predecessors, &mut successors);
                    push(*false_block, &mut predecessors, &mut successors);
                }
                SemanticStatementKind::IndirectBranch { .. } => {
                    for target in self.switch_targets(block, terminator) {
                        push(target, &mut predecessors, &mut successors);
                    }
                }
                _ => {}
            }
            for &exception in block.exception_successors.iter() {
                if let Some(&to) = index_of.get(&exception) {
                    successors[from].push(to);
                }
            }
        }

        let entry_index = index_of.get(&self.entry).copied();
        let mut order: Vec<usize> = Vec::with_capacity(count);
        if let Some(entry_index) = entry_index {
            let mut visited = vec![false; count];
            let mut stack: Vec<(usize, usize)> = vec![(entry_index, 0)];
            visited[entry_index] = true;
            while let Some((node, next)) = stack.last_mut() {
                if *next < successors[*node].len() {
                    let child = successors[*node][*next];
                    *next += 1;
                    if !visited[child] {
                        visited[child] = true;
                        stack.push((child, 0));
                    }
                } else {
                    let (node, _) = stack.pop().expect("stack non-empty");
                    order.push(node);
                }
            }
            order.reverse();
        }

        let words = count.div_ceil(64);
        let mut all_bits = vec![0u64; words];
        for index in 0..count {
            all_bits[index / 64] |= 1u64 << (index % 64);
        }
        let mut dominators_bits: Vec<Vec<u64>> = vec![vec![0u64; words]; count];
        for index in 0..count {
            if Some(index) == entry_index {
                dominators_bits[index][index / 64] |= 1u64 << (index % 64);
            } else {
                dominators_bits[index] = all_bits.clone();
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for &index in &order {
                if Some(index) == entry_index {
                    continue;
                }
                let sources = &predecessors[index];
                let mut next = if sources.is_empty() {
                    vec![0u64; words]
                } else {
                    dominators_bits[sources[0]].clone()
                };
                for &source in sources.iter().skip(1) {
                    let source_bits = &dominators_bits[source];
                    for word in 0..words {
                        next[word] &= source_bits[word];
                    }
                }
                next[index / 64] |= 1u64 << (index % 64);
                if next != dominators_bits[index] {
                    dominators_bits[index] = next;
                    changed = true;
                }
            }
        }

        let mut dominators: DominatorsMap = IndexMap::new();
        for id in blocks.keys() {
            let set: HashSet<i32> = if let Some(&index) = index_of.get(id) {
                let mut set: HashSet<i32> = HashSet::new();
                for (word_index, word) in dominators_bits[index].iter().enumerate() {
                    let mut bits = *word;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        set.insert(sorted_ids[word_index * 64 + bit]);
                    }
                }
                set
            } else {
                HashSet::from([*id])
            };
            dominators.insert(*id, set);
        }
        dominators
    }

    fn reachable_from_entry(&self, blocks: &BlockMap) -> HashSet<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![self.entry];
        while let Some(current) = pending.pop() {
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            if !seen.insert(current) {
                continue;
            }
            for next in self.successors(block) {
                pending.push(next);
            }
        }
        seen
    }

    fn reaches(&self, blocks: &BlockMap, start: i32, target: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(current) = pending.pop() {
            if !seen.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            for next in self.successors(block) {
                if next == target {
                    return true;
                }
                pending.push(next);
            }
        }
        false
    }

    /// 从 `entry` 出发的可达闭包必须是一段"抛异常尾巴"。
    fn try_terminal_region(&self, blocks: &BlockMap, entry: i32) -> Option<Vec<i32>> {
        let mut members: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![entry];
        let mut statements: i32 = 0;
        while let Some(current) = pending.pop() {
            if !seen.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                return None;
            };
            if members.len() >= Self::MAXIMUM_REGION_BLOCKS {
                return None;
            }
            if !matches!(
                StructuredStatementFactory::terminator(block).map(|statement| &statement.kind),
                Some(
                    SemanticStatementKind::Throw { .. }
                        | SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                )
            ) {
                return None;
            }
            members.push(current);
            statements += block.statements.len() as i32;
            if statements > Self::MAXIMUM_REGION_STATEMENTS {
                return None;
            }
            for target in self.successors(block) {
                if target == entry {
                    return None;
                }
                pending.push(target);
            }
        }
        // 确认 epilogue 区域内部完全无环。
        let member_set: HashSet<i32> = members.iter().copied().collect();
        if self.has_internal_cycle(entry, &member_set, blocks) {
            return None;
        }
        Some(members)
    }

    fn rewrite(block: &SemanticBlock, mapping: &HashMap<i32, i32>) -> SemanticBlock {
        let statements: Vec<SemanticStatement> = block
            .statements
            .iter()
            .map(|statement| match &statement.kind {
                SemanticStatementKind::Branch { target_block } => match mapping.get(target_block) {
                    Some(target) => SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: *target,
                        },
                        evidence: statement.evidence.clone(),
                    },
                    None => statement.clone(),
                },
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } => SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition: condition.clone(),
                        true_block: mapping.get(true_block).copied().unwrap_or(*true_block),
                        false_block: mapping.get(false_block).copied().unwrap_or(*false_block),
                    },
                    evidence: statement.evidence.clone(),
                },
                _ => statement.clone(),
            })
            .collect();
        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: Arc::from(
                block
                    .exception_successors
                    .iter()
                    .map(|target| mapping.get(target).copied().unwrap_or(*target))
                    .collect::<Vec<_>>(),
            ),
        }
    }
}
