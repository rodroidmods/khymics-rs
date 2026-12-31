//! Port of `Khymics.Decompiler/Semantics/PhiAddressUseSplitting.cs`.
//! NOTE(port): 全量移植（含 `NormalizeInteriorElement` / `ElementBytes` /
//! `RewriteMemoryBase` 与 `SunkPrefix` 前导搬移、`SunkBody`、`TryHoistIndependentStore`、
//! 尾合并回写上提、返回 `PhiAddressLoadSplitting.Sources(throughJoins: true)` 的来路计算）。
//! 适配点：C# `RuntimeOperation.WriteBarrier` 按内在名 `il2cpp.write_barrier` 认（core 无
//! `Operation` 字段，余趟同）；`ReachingDefinitions::new` 不带跳转表注册表，跳转表边只进
//! 前驱表（`Sources`）不进数据流回溯——整方法无认不出的间接分支时结论同，认不出时已在
//! 入口整方法放弃；`ReferenceEquals` 按扫描节点 `Arc` 同一分配认。

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::phi_address_load_splitting::{pure, sources};
use super::reaching_definitions::ReachingDefinitions;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_jump_tables::SemanticJumpTables;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::writeback_folding::{ADDRESS_WRITEBACK, STORE_WRITEBACK};

pub struct PhiAddressUseSplittingResult {
    pub method: SemanticMethod,
    pub split: i32,
}

/// 地址 φ 的使用点拆回各前驱：汇合块里对 φ 地址的读/写搬回每条臂。
/// 撤销 clang 的公共语句下沉，`PhiAddressLoadSplitting` 管读，这里管写和调用：几个来路块各自算出一个地址
/// （各自帧上的临时 `sp+0xf0` / `sp+0xc0`、各自数组的元素 `ptr.add(items, size << 1)`），汇合块里只做一次
/// `op_Implicit(φ)`（GetTaskValue 两个分支各拷一颗 40 字节的 ObscuredDouble 再共用一次转换）/
/// `strh w9, [φ, #0x20]`（RTLFixerTool 的 switch 里每个 case 内联一次 `List<char>.Add`，元素写下沉到汇合块）。
/// φ 既不是哪一格帧变量也不是哪个数组元素，帧恢复和元素折叠都解不出来。
/// 把这一句复制到每个来路块末尾、φ 换成那条路上算出的地址，汇合块里删掉。
///
/// 条件全部来自控制流与数据流：φ 只被这一句用到（下沉的是一串时——一颗值按 lane 分两次 `str`——连同紧跟着它、同样经这个地址的那几句）；
/// 每个来路块恰好给它赋一次值、只通向汇合块（经空跳板也算）；
/// 这一句是汇合块的第一句；来路块里那次赋值之后不再改写它读到的局部；方法里没有跳转表、汇合块不是异常落地点。
/// 复制过去的那句里，`ptr.add(arr, i << k)[c]`（降层把下沉的元素地址当成了数组）按元素体积还原成 `arr[i + c]`。
pub struct PhiAddressUseSplitting;

impl PhiAddressUseSplitting {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> SemanticMethod {
        apply_result(method, lookup, jump_tables).method
    }
}

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
    jump_tables: Option<&JumpTableRegistry>,
) -> PhiAddressUseSplittingResult {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let ids: IndexSet<i32> = blocks.keys().copied().collect();
    let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
    let mut exception_targets: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        // switch 跳转表的 case 目标也是前驱关系的一部分；认不出的间接分支意味着有前驱看不见，整方法不做。
        let Some(jumps) = SemanticJumpTables::targets(block, jump_tables, &ids) else {
            return PhiAddressUseSplittingResult { method, split: 0 };
        };
        let mut successors: Vec<i32> = Vec::new();
        for successor in SemanticReachability::statement_successors(block)
            .into_iter()
            .chain(jumps)
        {
            if !successors.contains(&successor) {
                successors.push(successor);
            }
        }
        for successor in successors {
            predecessors.entry(successor).or_default().push(block.id);
        }
        for target in block.exception_successors.iter() {
            exception_targets.insert(*target);
        }
    }

    let join_ids: Vec<i32> = method.blocks.iter().map(|b| b.id).collect();
    let context = method.method.declaring_type.clone();
    // 每搬一次都按当前的块重数用处和赋值点：搬过去的句子在来路块里多出赋值，汇合块搬空之后成了跳板，
    // 下一个汇合块的来路和 φ 的赋值点都跟着变了。
    let (current, split) = {
        let mut ctx = SplitCtx {
            template: &method,
            current: blocks,
            predecessors,
            exception_targets,
            uses: IndexMap::new(),
            use_blocks: IndexMap::new(),
            def_blocks: IndexMap::new(),
            definitions: IndexMap::new(),
            flow: RefCell::new(None),
        };
        ctx.scan();
        let split = ctx.run(&join_ids, lookup, &context);
        (ctx.current, split)
    };

    if split == 0 {
        return PhiAddressUseSplittingResult { method, split: 0 };
    }
    let rebuilt = with_blocks(&method, &current);
    PhiAddressUseSplittingResult {
        method: rebuilt,
        split,
    }
}

fn with_blocks(method: &SemanticMethod, current: &IndexMap<i32, SemanticBlock>) -> SemanticMethod {
    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.entry_block_id = method.entry_block_id;
    for block in &method.blocks {
        result.add_block(
            current
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.clone()),
        );
    }
    result.copy_metadata_from(method, true);
    result
}

/// 与 C# `Apply` 里 `current` / `Scan` / `Flow()` 闭包合一的状态：模板方法只借来定块序与建数据流，
/// 当前块表归本结构所有，`flow` 懒建、每次 `scan` 失效。
struct SplitCtx<'a> {
    template: &'a SemanticMethod,
    current: IndexMap<i32, SemanticBlock>,
    predecessors: IndexMap<i32, Vec<i32>>,
    exception_targets: IndexSet<i32>,
    uses: IndexMap<i32, i32>,
    use_blocks: IndexMap<i32, IndexSet<i32>>,
    def_blocks: IndexMap<i32, IndexSet<i32>>,
    definitions: IndexMap<i32, Vec<(i32, usize)>>,
    flow: RefCell<Option<ReachingDefinitions>>,
}

impl<'a> SplitCtx<'a> {
    fn block(&self, id: i32) -> &SemanticBlock {
        self.current.get(&id).expect("current block")
    }

    fn set_statements(&mut self, id: i32, statements: Vec<SemanticStatement>) {
        if let Some(block) = self.current.get_mut(&id) {
            block.statements = Arc::from(statements);
        }
    }

    fn insert_before_last(&mut self, id: i32, statement: SemanticStatement) {
        if let Some(block) = self.current.get_mut(&id) {
            let mut body: Vec<SemanticStatement> = block.statements.to_vec();
            insert_before_last_branch(&mut body, statement);
            block.statements = Arc::from(body);
        }
    }

    /// C# 局部函数 `Flow()`：按当前块表懒算整方法到达定义。
    fn flow_resolve(&self, id: i32, at: (i32, i32)) -> Option<Arc<SemanticExpression>> {
        let mut slot = self.flow.borrow_mut();
        if slot.is_none() {
            let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &self.template.blocks {
                blocks.insert(
                    block.id,
                    self.current
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone()),
                );
            }
            let built = with_blocks(self.template, &blocks);
            *slot = Some(ReachingDefinitions::new(&built));
        }
        slot.as_ref().expect("flow").try_resolve(id, at)
    }

    /// C# `Scan()`：数每颗局部的用处块 / 定义块 / 定义点。GC 写屏障读一下 φ 地址局部不计数。
    fn scan(&mut self) {
        *self.flow.borrow_mut() = None;
        self.uses.clear();
        self.use_blocks.clear();
        self.def_blocks.clear();
        self.definitions.clear();
        let order: Vec<i32> = self.template.blocks.iter().map(|b| b.id).collect();
        for block_id in order {
            let Some(block) = self.current.get(&block_id) else {
                continue;
            };
            let statements: Vec<SemanticStatement> = block.statements.to_vec();
            for (index, statement) in statements.iter().enumerate() {
                let target_arc = assign_local_target(statement);
                if let Some(target_id) = target_arc.as_ref().and_then(|t| local_id(t)) {
                    self.definitions
                        .entry(target_id)
                        .or_default()
                        .push((block_id, index));
                    self.def_blocks
                        .entry(target_id)
                        .or_default()
                        .insert(block_id);
                }
                // GC 写屏障（`il2cpp.write_barrier(addr, val)`）没有源码值语义，后续会被 BoundHelperFolding 删掉。
                // 它读一下 φ 地址局部不该把前面真正经这个 φ 的写入挡住不拆（拆分并不删来路块里对 φ 局部的定义，屏障仍合法）。
                if is_write_barrier(statement) {
                    continue;
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && !target_arc.as_ref().is_some_and(|t| Arc::ptr_eq(&node, t))
                    {
                        *self.uses.entry(*id).or_insert(0) += 1;
                        self.use_blocks.entry(*id).or_default().insert(block_id);
                    }
                }
            }
        }
    }

    fn run(
        &mut self,
        join_ids: &[i32],
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> i32 {
        let mut split = 0i32;
        // 汇合块整块搬空之后（见 SunkBody），它后面那一块的来路才数得出来：那一块排在前面时这一轮已经看过了，再看一轮。
        let mut emptied = true;
        for _round in 0..4 {
            if !emptied {
                break;
            }
            emptied = false;
            for &join in join_ids {
                let incoming = if self.exception_targets.contains(&join) {
                    None
                } else {
                    sources(
                        join,
                        &self.current,
                        &self.predecessors,
                        &self.exception_targets,
                        true,
                    )
                };
                // 复制品放在来路块的 goto 之前：来路块必须以一条无条件跳转收尾。
                let incoming = match incoming {
                    Some(list) if list.len() >= 2 => list,
                    _ => {
                        if trace()
                            && self
                                .predecessors
                                .get(&join)
                                .is_some_and(|direct| direct.len() >= 2)
                        {
                            let again = sources(
                                join,
                                &self.current,
                                &self.predecessors,
                                &self.exception_targets,
                                true,
                            )
                            .unwrap_or_default();
                            eprintln!(
                                "[phiuse] B{} 来路不成：preds={} sources={}",
                                join,
                                join_list(
                                    self.predecessors
                                        .get(&join)
                                        .map(|v| v.as_slice())
                                        .unwrap_or(&[])
                                ),
                                join_list(&again),
                            );
                        }
                        continue;
                    }
                };
                if incoming.iter().any(|source| {
                    !self.current.get(source).is_some_and(|block| {
                        matches!(
                            block.statements.last().map(|s| &s.kind),
                            Some(SemanticStatementKind::Branch { .. })
                        )
                    })
                }) {
                    continue;
                }

                // 一次只搬汇合块的第一句；搬完再看下一句（它们原样按序执行在来路块末尾）。
                for _guard in 0..8 {
                    let statements: Vec<SemanticStatement> = self.block(join).statements.to_vec();
                    let first = statements.first().cloned();

                    // 各条来路上算出来的是同一个地址：这一句不是被下沉的公共语句，不抄到各路——就在原地读那个地址。留着 φ 局部的话它有几处赋值，
                    // 后面按单一定义认帧地址的趟都看不穿（Newtonsoft JValue.Operation：装箱 BigInteger 的 `box(klass, x1, …)`，x1 在两条来路上
                    // 各 `add x1, sp, #8` 一遍——帧上那颗临时量认不出来，栈保护的存取和 decimal 的 lane 一串都成了残留）。
                    if let Some(first_stmt) = &first
                        && movable(first_stmt)
                        && let Some((shared, reaching)) =
                            choose_address(self, first_stmt, (join, 0), &incoming, true, None)
                    {
                        let definition = reaching
                            .values()
                            .next()
                            .cloned()
                            .expect("reaching non-empty");
                        let shared_id = local_id(&shared).expect("shared local");
                        if trace() {
                            eprintln!(
                                "[phiuse] B{} 各路同一个地址，原地读：{}",
                                join,
                                SemanticDump::statement(first_stmt)
                            );
                        }
                        let rebased = on_base_and_displacement(first_stmt, shared_id, &definition)
                            .unwrap_or_else(|| first_stmt.clone());
                        let new_first = SemanticExpressionMap::map_statement(
                            &rebased,
                            &|expr: Arc<SemanticExpression>| {
                                if matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if *id == shared_id)
                                {
                                    Arc::new(definition.clone())
                                } else if matches!(
                                    expr.kind,
                                    SemanticExpressionKind::ArrayElement { .. }
                                ) {
                                    Arc::new(normalize_interior_element(&expr, lookup, context))
                                } else {
                                    expr
                                }
                            },
                        );
                        let mut next = statements.clone();
                        next[0] = new_first;
                        self.set_statements(join, next);
                        self.scan();
                        split += 1;
                        continue;
                    }

                    let following: &[SemanticStatement] = if statements.len() <= 1 {
                        &[]
                    } else {
                        &statements[1..]
                    };
                    let chosen = match &first {
                        Some(first_stmt) if movable(first_stmt) => choose_address(
                            self,
                            first_stmt,
                            (join, 0),
                            &incoming,
                            false,
                            Some(following),
                        ),
                        _ => None,
                    };

                    // 下沉的不止经 φ 的那一句：先是给它算值的几句（PrepareRay 三路各写 `raycastDistance[x] = num2 + 某个 extents`，
                    // 汇合块里先 `v = num2 + φ(extents)` 再 `str v, [φ, #32]`）。这几句原样搬到各来路块末尾——每条路照样各执行
                    // 一次、次序不变——下一轮再拆经 φ 的那一句。
                    let sunk = if first.as_ref().is_some_and(movable) && chosen.is_none() {
                        sunk_prefix(self, &statements, join, &incoming)
                            .or_else(|| sunk_body(self, &statements, join, &incoming))
                    } else {
                        None
                    };
                    if let Some(prefix) = sunk {
                        emptied |= prefix == statements.len() - 1;
                        if trace() {
                            eprintln!(
                                "[phiuse] B{} 先搬 {} 句到 {}：{}",
                                join,
                                prefix,
                                join_list(&incoming),
                                first
                                    .as_ref()
                                    .map(SemanticDump::statement)
                                    .unwrap_or_default()
                            );
                        }
                        for &source in &incoming {
                            let source_body: Vec<SemanticStatement> =
                                self.block(source).statements.to_vec();
                            let inserted = substitute_block_address_defs(
                                &statements[..prefix],
                                &source_body,
                                lookup,
                                context,
                            );
                            let mut body = source_body;
                            let at = body.len().saturating_sub(1);
                            body.splice(at..at, inserted);
                            self.set_statements(source, body);
                        }
                        self.set_statements(join, statements[prefix..].to_vec());
                        self.scan();
                        continue;
                    }

                    if first.is_none() || !first.as_ref().is_some_and(movable) || chosen.is_none() {
                        // (1) 若首句无法搬动（例如被汇合块条件跳转读走的纯字段读 `x9 = obj._aligment`），但紧跟其后的 `store.unknown(v, φ)`
                        //     不依赖前面这几句、且前面这几句都是不与写目标别名的纯局部读/计算，可直接越过前导纯读将 `store.unknown` 拆回各来路块。
                        if let Some((store_index, hoisted_address, hoisted_reaching)) =
                            try_hoist_independent_store(self, &statements, join, &incoming)
                        {
                            let hoisted_stmt = statements[store_index].clone();
                            let hoisted_id = local_id(&hoisted_address).expect("hoisted local");
                            let hoisted_others =
                                other_phis(self, &hoisted_stmt, hoisted_id, &incoming);
                            if trace() {
                                eprintln!(
                                    "[phiuse] B{} 越过前导纯读拆第 {} 句到 {}：{}",
                                    join,
                                    store_index,
                                    join_list(&incoming),
                                    SemanticDump::statement(&hoisted_stmt)
                                );
                            }
                            for &source in &incoming {
                                let definition = hoisted_reaching
                                    .get(&source)
                                    .cloned()
                                    .expect("hoisted reaching");
                                let copy = map_copy(
                                    &hoisted_stmt,
                                    hoisted_id,
                                    &definition,
                                    Some(&hoisted_others),
                                    source,
                                    lookup,
                                    context,
                                );
                                self.insert_before_last(source, copy);
                            }
                            let mut next = statements.clone();
                            next.remove(store_index);
                            self.set_statements(join, next);
                            self.scan();
                            split += 1;
                            continue;
                        }

                        // (2) 尾合并的读-改-写回写：多条来路各自经同一个 φ 地址读回并算出新值（`B46: v = *p - h; goto B49`、`B48: v = h + *p; goto B49`），
                        //     汇合块里只剩共用的回写（`B49: *p = v; goto B50`）。把回写复制回各来路块末尾后，各来路块内的读+写自成一体，下一轮即可各自沿 φ 的上游定义拆开。
                        if let Some(shared_store) = shared_store_candidate(&statements)
                            && let Some(shared_phi) =
                                try_shared_store_local(self, &shared_store, &incoming)
                            && !has_later_reachable_use(
                                self,
                                local_id(&shared_phi).expect("shared phi"),
                                (join, 0),
                                0,
                            )
                        {
                            if trace() {
                                eprintln!(
                                    "[phiuse] B{} 尾合并回写上提至 {}：{}",
                                    join,
                                    join_list(&incoming),
                                    SemanticDump::statement(&shared_store)
                                );
                            }
                            for &source in &incoming {
                                self.insert_before_last(source, shared_store.clone());
                            }
                            let mut next = statements.clone();
                            next.remove(0);
                            self.set_statements(join, next);
                            emptied = true;
                            self.scan();
                            split += 1;
                            continue;
                        }

                        if trace()
                            && let Some(first_stmt) = &first
                        {
                            eprintln!(
                                "[phiuse] B{} 不拆：{}",
                                join,
                                SemanticDump::statement(first_stmt)
                            );
                        }
                        break;
                    }

                    let (address, reaching) = chosen.expect("chosen checked");
                    let address_id = local_id(&address).expect("address local");
                    let first_stmt = first.expect("first checked");
                    if trace() {
                        eprintln!(
                            "[phiuse] B{} 拆到 {}：{}",
                            join,
                            join_list(&incoming),
                            SemanticDump::statement(&first_stmt)
                        );
                    }
                    // 同一句里别的 φ（每条来路各给它一份、只在这里用）一并按来路换掉：SurfaceGenerator 里三路共用一次
                    // `WriteTris(ref φ1, ref φ2, …)`，φ2 是 TS_Mesh.triangles 的地址（拆的依据），φ1 是 this.surfaceTris / this.wallTris
                    // 的地址——只换 φ2 的话，各路的调用仍读同一个三路赋值的 φ1，ref 字段就认不出来了。
                    let others = other_phis(self, &first_stmt, address_id, &incoming);
                    for &source in &incoming {
                        let definition = reaching.get(&source).cloned().expect("reaching");
                        let copy = map_copy(
                            &first_stmt,
                            address_id,
                            &definition,
                            Some(&others),
                            source,
                            lookup,
                            context,
                        );
                        self.insert_before_last(source, copy);
                    }
                    let mut next = statements.clone();
                    next.remove(0);
                    self.set_statements(join, next);
                    self.scan();
                    split += 1;
                }
            }
        }
        split
    }
}

/// IL2CPP_TRACE_PHIUSE=1：每个候选汇合块打一行（拆了 / 为什么没拆）。
fn trace() -> bool {
    crate::cached_env!("IL2CPP_TRACE_PHIUSE") == Some("1")
}

fn join_list(ids: &[i32]) -> String {
    ids.iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn insert_before_last_branch(body: &mut Vec<SemanticStatement>, statement: SemanticStatement) {
    if body.is_empty() {
        body.push(statement);
    } else {
        let at = body.len() - 1;
        body.insert(at, statement);
    }
}

fn movable(statement: &SemanticStatement) -> bool {
    matches!(
        statement.kind,
        SemanticStatementKind::Assign { .. }
            | SemanticStatementKind::Expression { .. }
            | SemanticStatementKind::StoreIntrinsic { .. }
    ) && !SemanticExpressionWalk::all_statement(statement)
        .iter()
        .any(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
}

fn is_write_barrier(statement: &SemanticStatement) -> bool {
    matches!(&statement.kind, SemanticStatementKind::Expression { value }
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "il2cpp.write_barrier"))
}

/// 汇合块开头几句是无法搬动（例如被条件跳转读走）的纯读/计算，紧随其后的 `store.unknown(v, φ)`
/// 不依赖前导各句的结果且不与前导字段读别名时，允许越过前导纯句直接把该写拆回各来路块。
fn try_hoist_independent_store(
    ctx: &SplitCtx,
    statements: &[SemanticStatement],
    join: i32,
    incoming: &[i32],
) -> Option<(usize, SemanticExpression, IndexMap<i32, SemanticExpression>)> {
    if statements.is_empty() {
        return None;
    }
    let mut defined_by_prefix: HashSet<i32> = HashSet::new();
    let mut prefix_value_local_bases: HashSet<i32> = HashSet::new();
    let mut prefix_reads_heap = false;
    let max_index = MAXIMUM_SUNK_STATEMENTS.min(statements.len() - 1);
    for index in 0..max_index {
        let statement = &statements[index];
        if index > 0
            && is_store_statement(statement)
            && let Some((address, reaching)) = choose_address(
                ctx,
                statement,
                (join, index as i32),
                incoming,
                false,
                Some(&statements[index + 1..]),
            )
        {
            let address_id = local_id(&address).expect("address local");
            if !defined_by_prefix.contains(&address_id)
                && !SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if defined_by_prefix.contains(id))
                    })
                && !reaching.values().any(|value| {
                    walk_expr(value).iter().any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if defined_by_prefix.contains(id))
                    })
                })
                && !prefixes_may_alias(
                    prefix_reads_heap,
                    &prefix_value_local_bases,
                    reaching.values(),
                )
            {
                return Some((index, address, reaching));
            }
        }

        // 仅允许越过无副作用的纯局部赋值（不含调用、未知加载、解引用、静态字段读或存储）；字段读做保守别名检查。
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. })
            || matches!(target.ty, TypeConstraint::ManagedByRef { .. })
        {
            return None;
        }
        let target_id = local_id(target).expect("target local");
        if !is_pure_prefix_value(value, &mut prefix_value_local_bases, &mut prefix_reads_heap) {
            return None;
        }
        defined_by_prefix.insert(target_id);
    }
    None
}

fn is_pure_prefix_value(
    expression: &SemanticExpression,
    value_local_bases: &mut HashSet<i32>,
    reads_heap: &mut bool,
) -> bool {
    for node in walk_expr(expression) {
        match &node.kind {
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Dereference { .. }
            | SemanticExpressionKind::Await { .. }
            | SemanticExpressionKind::StackAlloc { .. } => return false,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                if matches!(node.ty, TypeConstraint::ManagedByRef { .. }) =>
            {
                return false;
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if !matches!(name.as_ref(), "ssa.select" | "cselect") =>
            {
                return false;
            }
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => {
                *reads_heap = true;
            }
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => {
                let mut root: &SemanticExpression = receiver;
                while let SemanticExpressionKind::Field {
                    receiver: Some(outer),
                    ..
                } = &root.kind
                {
                    root = outer;
                }
                if matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if matches!(root.ty, TypeConstraint::ManagedValue { .. }))
                {
                    if let SemanticExpressionKind::Local { id, .. } = &root.kind {
                        value_local_bases.insert(*id);
                    }
                } else if matches!(
                    root.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) {
                    // 堆对象引用局部/形参之间可能任意别名（如 `a.f` 与 `b + off`），统一按堆读处理。
                    *reads_heap = true;
                } else {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn prefixes_may_alias<'a>(
    prefix_reads_heap: bool,
    prefix_value_local_bases: &HashSet<i32>,
    store_addresses: impl Iterator<Item = &'a SemanticExpression>,
) -> bool {
    if !prefix_reads_heap && prefix_value_local_bases.is_empty() {
        return false;
    }
    // 前导含堆/静态字段读时，任意可能指向堆的 store 均不得越过它提前执行（`x = a.f; *b = v;` 中 a 与 b 可别名）。
    if prefix_reads_heap {
        return true;
    }
    for addr in store_addresses {
        let mut has_known_base = false;
        for node in walk_expr(addr) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    has_known_base = true;
                    if prefix_value_local_bases.contains(id) {
                        return true;
                    }
                }
                SemanticExpressionKind::Parameter { .. } => {
                    has_known_base = true;
                }
                _ => {}
            }
        }
        if !has_known_base {
            return true;
        }
    }
    false
}

fn shared_store_candidate(statements: &[SemanticStatement]) -> Option<SemanticStatement> {
    let first = statements.first()?;
    if !is_store_statement(first)
        || statements.len() != 2
        || !matches!(statements[1].kind, SemanticStatementKind::Branch { .. })
    {
        return None;
    }
    Some(first.clone())
}

fn is_store_statement(statement: &SemanticStatement) -> bool {
    matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, .. }
        if matches!(name.as_ref(), "store.unknown" | "store.compound"))
}

/// 尾合并写语句 `store.unknown(v, φ[, off])` 指向一个多定义地址局部 φ，且所有直接来路块均读取 φ
/// 而不重定义 φ（典型如 `B46: v = *p - h; goto B49` 与 `B48: v = h + *p; goto B49` 共用 `B49: *p = v`）。
fn try_shared_store_local(
    ctx: &SplitCtx,
    store: &SemanticStatement,
    incoming: &[i32],
) -> Option<SemanticExpression> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &store.kind
    else {
        return None;
    };
    if !(2..=4).contains(&incoming.len()) {
        return None;
    }
    let value_count = if name.as_ref() == "store.compound" && arguments.len() >= 4 {
        2
    } else if name.as_ref() == "store.compound"
        && arguments.len() == 3
        && SemanticConstants::try_int64(&arguments[2]).is_none()
    {
        2
    } else {
        1
    };
    if arguments.len() < value_count + 1 {
        return None;
    }
    let address = &arguments[value_count];
    let address_id = local_id(address)?;
    let sites = ctx.definitions.get(&address_id)?;
    if sites.len() < 2 {
        return None;
    }
    let incoming_set: HashSet<i32> = incoming.iter().copied().collect();
    if sites.iter().any(|site| incoming_set.contains(&site.0)) {
        return None;
    }
    for source in incoming {
        let block = ctx.current.get(source)?;
        let reads_address = block.statements.iter().any(|statement| {
            SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == address_id)
            })
        });
        if !reads_address {
            return None;
        }
    }
    Some(address.clone())
}

/// 汇合块开头几句（最多 3 句）之后紧跟一句拆得开的经 φ 用处时，这几句的条数。它们都要能原样搬（不含控制流、lambda），
/// 而且不改写那个 φ、也不改写各来路上地址式读到的局部：搬到来路块末尾后，地址式在 φ 用处那一点的值不变。
/// 汇合块以条件跳转 / 返回收尾、又读这几句赋的值时不搬（PrepareRay 的 `nzcv = x compare 1`）：
/// 搬走只会把同一块里的比较和跳转拆开，换来一个各路赋值的 φ。
fn sunk_prefix(
    ctx: &SplitCtx,
    statements: &[SemanticStatement],
    join: i32,
    incoming: &[i32],
) -> Option<usize> {
    for prefix in 1..=MAXIMUM_SUNK_STATEMENTS {
        if prefix >= statements.len() {
            break;
        }
        if !movable(&statements[prefix - 1]) {
            return None;
        }
        let chosen = if movable(&statements[prefix]) {
            choose_address(
                ctx,
                &statements[prefix],
                (join, prefix as i32),
                incoming,
                false,
                Some(&statements[prefix + 1..]),
            )
        } else {
            None
        };
        let Some((address, reaching)) = chosen else {
            continue;
        };
        let mut protected_locals: HashSet<i32> = reaching
            .values()
            .flat_map(|value| {
                walk_expr(value)
                    .iter()
                    .filter_map(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        protected_locals.insert(local_id(&address).expect("address local"));
        let terminator = statements.last().expect("statements non-empty");
        if !matches!(terminator.kind, SemanticStatementKind::Branch { .. }) {
            for node in SemanticExpressionWalk::all_statement(terminator) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    protected_locals.insert(*id);
                }
            }
        }
        return if statements[..prefix].iter().any(|statement| {
            assign_local_id(statement).is_some_and(|id| protected_locals.contains(&id))
        }) {
            None
        } else {
            Some(prefix)
        };
    }
    None
}

/// 经 φ 的那次写 `store.unknown(v, φ[, d])`，这条来路上 φ 是「基址 + 常数」（`add x20, x8, #0x50`）：写成访存的规范式
/// `store.unknown(v, 基址, 常数 + d)`，和不经 φ 时降层出来的一样。留成 `store.unknown(v, ptr.add(80, x8))` 的话，
/// 两寄存器值的两格写（`str x0, [x20]; str x1, [x21]`）对不上「同一基址、位移差 8」，合不
/// 成一次整颗写，第二格里除首字段之外的字段就丢了。
/// 返回 `None` 表示原样不动（C# 返回同一引用，调用方按引用判改动）。
fn on_base_and_displacement(
    statement: &SemanticStatement,
    address: i32,
    definition: &SemanticExpression,
) -> Option<SemanticStatement> {
    let SemanticStatementKind::StoreIntrinsic {
        name,
        arguments,
        access_width,
        value_count: stored_value_count,
        zero_from,
    } = &statement.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
        return None;
    }
    let value_count = if name.as_ref() == "store.compound" {
        2
    } else {
        1
    };
    if arguments.len() < value_count + 1
        || arguments.len() > value_count + 2
        || local_id(&arguments[value_count]) != Some(address)
    {
        return None;
    }
    let existing_offset = if arguments.len() == value_count + 2 {
        Some(&arguments[value_count + 1])
    } else {
        None
    };
    if let Some(offset) = existing_offset
        && SemanticConstants::try_int64(offset).is_none()
    {
        return None;
    }
    for i in 0..value_count {
        if walk_expr(&arguments[i]).iter().any(
            |item| matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == address),
        ) {
            return None;
        }
    }
    // 基址还没有引用类型时，同一条 add 降层成的是普通加法（`x8 = 32 + x9`）。
    let (left, right) = match &definition.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name: def_name,
            arguments: def_args,
            ..
        } if def_name.as_ref() == "ptr.add" && def_args.len() == 2 => {
            (def_args[0].clone(), def_args[1].clone())
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => ((**left).clone(), (**right).clone()),
        _ => return None,
    };
    let (basis, constant) = if SemanticConstants::try_int64(&left).is_some() {
        (right, left)
    } else {
        (left, right)
    };
    // 基址得是一个值（局部、形参、读出来的字段）：本身还是地址运算的（元素地址 `ptr.add(items, size << 1)` 再加数组头）留给元素折叠按原样认。
    let Some(offset) = SemanticConstants::try_int64(&constant) else {
        return None;
    };
    if !matches!(
        basis.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
    ) {
        return None;
    }
    let extra = match existing_offset {
        Some(offset_expr) => SemanticConstants::try_int64(offset_expr).unwrap_or(0),
        None => 0,
    };
    let combined_offset = if extra == 0 {
        constant.clone()
    } else {
        SemanticExpression::constant(
            ConstValue::I64(offset.wrapping_add(extra)),
            constant.ty.clone(),
            constant.evidence.clone(),
        )
    };
    let mut next_args: Vec<SemanticExpression> = arguments[..value_count].to_vec();
    next_args.push(basis);
    next_args.push(combined_offset);
    Some(SemanticStatement {
        kind: SemanticStatementKind::StoreIntrinsic {
            name: name.clone(),
            arguments: Arc::from(next_args),
            access_width: *access_width,
            value_count: *stored_value_count,
            zero_from: *zero_from,
        },
        evidence: statement.evidence.clone(),
    })
}

/// 跟着经 φ 的用处一起搬到
/// 来路块的句子，最多这么多句。搬过去只是撤销尾合并（每条路照样各执行一次、次序不变），限的是复制的代码量：
/// 读改写两个分量（advanced-platformer-2d APCharacterController.AddImpulse：两条路各取 `.x`、`.y` 的地址，汇合后读回两路、各加一次、写回）
/// 前缀就有 4 句；以前限 3 句，写回留在汇合处，φ 地址局部随后被当成一颗值，经它的写被当成给局部写删掉（x 的更新静默丢了）。
const MAXIMUM_SUNK_STATEMENTS: usize = 8;

/// 汇合块整块（最多 3 句）都是给后面算值的，经 φ 的用处在它唯一的直线后继的开头——调用把块切开了：
/// `B14: v = op_Decrement(φ 读出的值); goto B15`，`B15: str v, [φ]`（g3 ShopManager.ApplyDaily 两个分支各取一个
/// ObscuredInt 字段的地址，汇合后读、减一、写回）。整块原样搬到各来路块末尾，汇合块成了空跳板，后继的来路就是这些来路块，
/// 写回那一句照常拆开。不搬的话写回留在汇合后面、经 φ 写不到任何一个字段上，最后连同 φ 一起被当成没人读的局部删掉（减了个寂寞）。
/// 条件与 `SunkPrefix` 相同：这几句都能原样搬，不改写那个 φ、也不改写各来路上地址式读到的局部。
fn sunk_body(
    ctx: &SplitCtx,
    statements: &[SemanticStatement],
    join: i32,
    incoming: &[i32],
) -> Option<usize> {
    let body = statements.len().checked_sub(1)?;
    if body < 1
        || body > MAXIMUM_SUNK_STATEMENTS
        || !matches!(
            statements.last().map(|s| &s.kind),
            Some(SemanticStatementKind::Branch { .. })
        )
        || !statements[..body].iter().all(movable)
    {
        return None;
    }
    let mut successors = SemanticReachability::statement_successors(ctx.block(join));
    successors.sort_unstable();
    successors.dedup();
    if successors.len() != 1 {
        return None;
    }
    let immediate_next = successors[0];
    if immediate_next == join || ctx.exception_targets.contains(&immediate_next) {
        return None;
    }
    // 跳过 join 后面串联的空无条件跳板块（如 B310 -> B179(goto B302) -> B302(goto B180) -> B180(ParseEntryFromBuffer)）。
    let mut next = immediate_next;
    let mut last_hop = join;
    let mut hop_visited: HashSet<i32> = HashSet::from([join, next]);
    loop {
        let block = ctx.current.get(&next)?;
        let hop = if block.statements.len() == 1 {
            match &block.statements[0].kind {
                SemanticStatementKind::Branch { target_block } => *target_block,
                _ => break,
            }
        } else {
            break;
        };
        if ctx.exception_targets.contains(&hop) || !hop_visited.insert(hop) {
            break;
        }
        last_hop = next;
        next = hop;
    }
    let entries = ctx.predecessors.get(&next)?.clone();
    let next_block = ctx.current.get(&next)?;
    let use_stmt = next_block.statements.first()?.clone();
    if !movable(&use_stmt) {
        return None;
    }

    if entries.len() == 1 && entries[0] == last_hop && last_hop == join {
        let (address, reaching) = choose_address(
            ctx,
            &use_stmt,
            (next, 0),
            incoming,
            false,
            Some(&next_block.statements[1..]),
        )?;
        let address_id = local_id(&address).expect("address local");
        let mut protected_locals: HashSet<i32> = reaching
            .values()
            .flat_map(|value| {
                walk_expr(value)
                    .iter()
                    .filter_map(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        protected_locals.insert(address_id);
        let conflict = statements[..body].iter().any(|statement| {
            assign_local_id(statement).is_some_and(|id| protected_locals.contains(&id))
                || SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == address_id)
                })
        });
        return if conflict { None } else { Some(body) };
    }

    // 嵌套汇合（{B196, B202} → B310 → [空跳板]* → B180）：B310 只含纯局部拷贝（SSA φ 拷贝），B180 还有其它直接前驱，
    // 且 B180 首句使用的地址 φ 在 B310 的各来路（B196 / B202）上分别赋了不同地址（如 sp+40 / sp+44）。
    // 把 B310 的纯拷贝搬进 B196 / B202，B310 变成空跳板，下一轮 B180 就能经 B310 看见所有真正来路并整句拆分。
    if !entries.contains(&last_hop)
        || !statements[..body].iter().all(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(value.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Constant { .. }))
        })
    {
        return None;
    }

    let use_target = assign_local_target(&use_stmt);
    for node in SemanticExpressionWalk::all_statement(&use_stmt) {
        let SemanticExpressionKind::Local {
            id: local_id_value, ..
        } = &node.kind
        else {
            continue;
        };
        let local_id_value = *local_id_value;
        if use_target.as_ref().is_some_and(|t| Arc::ptr_eq(&node, t)) {
            continue;
        }
        let Some(sites) = ctx.definitions.get(&local_id_value) else {
            continue;
        };
        if sites.len() < incoming.len()
            || statements[..body]
                .iter()
                .any(|statement| assign_local_id(statement) == Some(local_id_value))
        {
            continue;
        }
        let sites = sites.clone();
        let mut reaching: IndexMap<i32, SemanticExpression> = IndexMap::new();
        let mut complete = true;
        for &source in incoming {
            match reaching_def(ctx, local_id_value, source, &sites, false) {
                Some(found) => {
                    reaching.insert(source, found);
                }
                None => {
                    complete = false;
                    break;
                }
            }
        }
        if !complete || reaching.len() != incoming.len() || same_on_every_path(&reaching) {
            continue;
        }
        let mut protected_locals: HashSet<i32> = reaching
            .values()
            .flat_map(|value| {
                walk_expr(value)
                    .iter()
                    .filter_map(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        protected_locals.insert(local_id_value);
        if !statements[..body].iter().any(|statement| {
            assign_local_id(statement).is_some_and(|id| protected_locals.contains(&id))
        }) {
            return Some(body);
        }
    }
    None
}

/// 每条来路上的地址式都是同一个式子。
fn same_on_every_path(reaching: &IndexMap<i32, SemanticExpression>) -> bool {
    let mut first: Option<SemanticExpression> = None;
    for address in reaching.values() {
        if first.is_none() {
            first = Some(address.clone());
        }
        if !structurally_equal(first.as_ref().expect("first"), address) {
            return false;
        }
    }
    first.is_some()
}

fn structurally_equal(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    SemanticDefinitions::structurally_equal(&Arc::new(left.clone()), &Arc::new(right.clone()))
}

/// 这一句里经 φ 用到的那个地址局部：只在这里用一次；每条来路上恰好赋它一次（赋的是地址运算），那次赋值在来路块里，
/// 或在来路块上方一串单前驱单后继的块里（φ 拷贝的边块 `x1 = x1#4008; goto` 夹在中间）；赋值之后到来路块末尾不再改写地址里读到的局部。
/// 返回那个局部和每条来路上的地址式。`common`：要的是各条来路算出同一个地址式的那种（否则要各路不同的）。
/// 同一块里排在这一句后面的句子（`following`）。下沉的经常不止一句——一颗值按 lane 分两次写（`str s0, [φ, #4]; str s1, [φ, #8]`）、
/// 先写值再写长度——紧跟着的、同样搬得动的几句也经这个地址时，它们一并算作「只在这里用」：这一句搬走之后轮到它们。
/// 这时地址式不能读内存：前一句搬到来路上是一次写，后一句的地址要在它之后再求一遍。
fn choose_address(
    ctx: &SplitCtx,
    statement: &SemanticStatement,
    at: (i32, i32),
    incoming: &[i32],
    common: bool,
    following: Option<&[SemanticStatement]>,
) -> Option<(SemanticExpression, IndexMap<i32, SemanticExpression>)> {
    let target = assign_local_target(statement);
    for node in SemanticExpressionWalk::all_statement(statement) {
        let SemanticExpressionKind::Local {
            id: local_id_value, ..
        } = &node.kind
        else {
            continue;
        };
        let local_id_value = *local_id_value;
        let following_counts: Vec<i32> = match following {
            None => Vec::new(),
            Some(nexts) => nexts
                .iter()
                .map(|next| uses_through(next, local_id_value))
                .take_while(|count| *count > 0)
                .collect(),
        };
        let together: i32 = following_counts.iter().sum();
        if target.as_ref().is_some_and(|t| Arc::ptr_eq(&node, t)) {
            continue;
        }
        let Some(sites) = ctx.definitions.get(&local_id_value) else {
            continue;
        };
        if sites.len() < incoming.len() {
            continue;
        }
        let sites = sites.clone();
        // 沿汇聚块往下不再有经此 φ 的非写屏障用处（别的互不相交的分支若因为共用一条尾合并的 write_barrier 沾上同一个局部号，
        // 或某个前驱边块里顺手把同一地址抄给了下游局部，只要从本汇聚块往下走不到，就不影响把这一句拆到各来路块里）。
        let sole_along_join = ctx.uses.get(&local_id_value).copied().unwrap_or(0) == 1 + together
            || (uses_through(statement, local_id_value) == 1
                && !has_later_reachable_use(ctx, local_id_value, at, following_counts.len()));
        if !sole_along_join {
            continue;
        }
        let mut reaching: IndexMap<i32, SemanticExpression> = IndexMap::new();
        for &source in incoming {
            match reaching_def(ctx, local_id_value, source, &sites, false) {
                Some(found) => {
                    reaching.insert(source, found);
                }
                None => break,
            }
        }
        // 各条来路上算出来的是同一个地址（每路各 `add x21, sp, #32` 一遍）：那不是被下沉的公共语句，不拆（调用方在原地把地址代进去）。
        // 拆了只是把它（连同跟着搬的汇合块）在每条来路上各抄一份：汇合的值成了各臂各写一次（AnyRPG SaveActionButtonNodeSaveData 的
        // `DisplayName = c ? string.Empty : x.ResourceName` 成了 if / else 两句、对象初始化器收不成），汇合块里的调用被抄成几份
        // （trench LTDescr.setColor 的 lambda：foreach 收尾的 `enumerator as IDisposable` 抄成四份，foreach 没了）。
        if reaching.len() == incoming.len()
            && same_on_every_path(&reaching) == common
            && (together == 0
                || !reaching.values().any(|address| {
                    walk_expr(address)
                        .iter()
                        .any(|item| matches!(item.kind, SemanticExpressionKind::Field { .. }))
                }))
        {
            return Some(((*node).clone(), reaching));
        }
    }
    None
}

/// 从 `at` 紧跟着的 `following_count` 句之后往下沿 CFG 走（遇到同一局部的重定义即止），是否还会读到 `id`。
fn has_later_reachable_use(
    ctx: &SplitCtx,
    id: i32,
    at: (i32, i32),
    following_count: usize,
) -> bool {
    let Some(start_block) = ctx.current.get(&at.0) else {
        return false;
    };
    let start = at.1.max(0) as usize + 1 + following_count;
    for statement in start_block.statements.iter().skip(start) {
        if is_write_barrier(statement) {
            continue;
        }
        if reads_local(statement, id) {
            return true;
        }
        if defines_local(statement, id) {
            return false;
        }
    }
    let Some(readers) = ctx.use_blocks.get(&id) else {
        return false;
    };
    if readers.is_empty() || (readers.len() == 1 && readers.contains(&at.0)) {
        return false;
    }
    let defs = ctx.def_blocks.get(&id);
    let mut visited: HashSet<i32> = HashSet::new();
    let mut pending: VecDeque<i32> = VecDeque::new();
    for successor in SemanticReachability::statement_successors(start_block) {
        if visited.insert(successor) {
            pending.push_back(successor);
        }
    }
    while let Some(block_id) = pending.pop_front() {
        let has_read = readers.contains(&block_id);
        let has_def = defs.is_some_and(|set| set.contains(&block_id));
        if has_read && !has_def {
            return true;
        }
        if !has_read && has_def {
            continue;
        }
        let Some(block) = ctx.current.get(&block_id) else {
            continue;
        };
        let mut redefined = false;
        if has_read {
            for statement in block.statements.iter() {
                if is_write_barrier(statement) {
                    continue;
                }
                if reads_local(statement, id) {
                    return true;
                }
                if defines_local(statement, id) {
                    redefined = true;
                    break;
                }
            }
        }
        if !redefined {
            for successor in SemanticReachability::statement_successors(block) {
                if visited.insert(successor) {
                    pending.push_back(successor);
                }
            }
        }
    }
    false
}

fn reads_local(statement: &SemanticStatement, local_id_value: i32) -> bool {
    let target = assign_local_target(statement);
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .any(|item| {
            matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id_value)
                && !target.as_ref().is_some_and(|t| Arc::ptr_eq(item, t))
        })
}

fn defines_local(statement: &SemanticStatement, local_id_value: i32) -> bool {
    assign_local_id(statement) == Some(local_id_value)
}

/// 这一句经这个地址局部用了几次。搬不动的不算；自己给这个局部赋值的也不算——那是往前走的游标（`p = p + 8`），不是下沉下来的公共语句。
fn uses_through(statement: &SemanticStatement, id: i32) -> i32 {
    if !movable(statement) || assign_local_id(statement) == Some(id) {
        0
    } else {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .filter(|item| {
                matches!(&item.kind, SemanticExpressionKind::Local { id: read, .. } if *read == id)
            })
            .count() as i32
    }
}

/// 这一句里除拆分依据之外、同样是 φ 的局部：只在这里用一次、每条来路恰好赋一次，赋的是地址运算或别的局部 / 参数
/// （φ 拷贝 `x1 = x21`），赋值之后到来路块末尾不再改写它读到的局部。返回每个这样的局部在各来路上的值。
/// 常量不换：局部带着的类型（char 之类）换成常量就丢了，留着 φ 局部也不碍事（RTLFixerTool 的 `items[size] = c`）。
fn other_phis(
    ctx: &SplitCtx,
    statement: &SemanticStatement,
    address_id: i32,
    incoming: &[i32],
) -> IndexMap<i32, IndexMap<i32, SemanticExpression>> {
    let target = assign_local_target(statement);
    let mut others: IndexMap<i32, IndexMap<i32, SemanticExpression>> = IndexMap::new();
    for node in SemanticExpressionWalk::all_statement(statement) {
        let SemanticExpressionKind::Local { id: other_id, .. } = &node.kind else {
            continue;
        };
        let other_id = *other_id;
        if other_id == address_id
            || target.as_ref().is_some_and(|t| Arc::ptr_eq(&node, t))
            || others.contains_key(&other_id)
            || ctx.uses.get(&other_id).copied().unwrap_or(0) != 1
        {
            continue;
        }
        let Some(sites) = ctx.definitions.get(&other_id) else {
            continue;
        };
        if sites.len() != incoming.len() {
            continue;
        }
        let sites = sites.clone();
        let mut reaching: IndexMap<i32, SemanticExpression> = IndexMap::new();
        for &source in incoming {
            match reaching_def(ctx, other_id, source, &sites, true) {
                Some(found) => {
                    reaching.insert(source, found);
                }
                None => break,
            }
        }
        if reaching.len() == incoming.len() {
            others.insert(other_id, reaching);
        }
    }
    others
}

/// 从来路块末尾往上找这个局部的赋值：先在来路块里，再沿单前驱单后继的链往上（最多几层）。赋值必须是地址运算
/// （`allow_copies` 时也可以是别的局部 / 参数），而且从它到来路块末尾，地址里读到的局部都没被再赋值。
fn reaching_def(
    ctx: &SplitCtx,
    id: i32,
    source: i32,
    sites: &[(i32, usize)],
    allow_copies: bool,
) -> Option<SemanticExpression> {
    let mut chain: Vec<i32> = Vec::new();
    let mut block_id = source;
    for _hops in 0..6 {
        chain.push(block_id);
        let site = sites
            .iter()
            .filter(|item| item.0 == block_id)
            .map(|item| item.1)
            .last();
        if let Some(index) = site {
            let block = ctx.current.get(&block_id)?;
            if index >= block.statements.len() {
                return None;
            }
            let SemanticStatementKind::Assign {
                value: assigned, ..
            } = &block.statements[index].kind
            else {
                return None;
            };
            let assigned = (**assigned).clone();
            let value = if allow_copies {
                assigned.clone()
            } else {
                through_copy(ctx, &advanced_base(&assigned), (block_id, index as i32))?
            };
            if !(is_address(&value, true)
                || (allow_copies
                    && matches!(
                        value.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )))
            {
                return None;
            }
            let mut read: HashSet<i32> = walk_expr(&value)
                .iter()
                .filter_map(|item| match &item.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .collect();
            read.insert(id);
            // 地址式里读了字段（`ptr.add(48, pair2.value)`）：搬到来路末尾再求值，中间不能有写内存、调用。
            let reads_memory = walk_expr(&value)
                .iter()
                .any(|item| matches!(item.kind, SemanticExpressionKind::Field { .. }));
            for position in (0..chain.len()).rev() {
                let statements_block = ctx.current.get(&chain[position])?;
                let from = if position == chain.len() - 1 {
                    index + 1
                } else {
                    0
                };
                for next in from..statements_block.statements.len() {
                    let statement = &statements_block.statements[next];
                    if assign_local_id(statement).is_some_and(|later| read.contains(&later)) {
                        return None;
                    }
                    if reads_memory && !leaves_memory(statement) {
                        return None;
                    }
                }
            }
            return Some(value);
        }
        let Some(above) = ctx.predecessors.get(&block_id) else {
            break;
        };
        if above.len() != 1 {
            break;
        }
        let single = above[0];
        let Some(single_block) = ctx.current.get(&single) else {
            break;
        };
        let mut single_successors = SemanticReachability::statement_successors(single_block);
        single_successors.sort_unstable();
        single_successors.dedup();
        if single_successors.len() != 1 {
            break;
        }
        block_id = single;
    }
    // 沿单前驱单后继的链找不到：按数据流问这条来路末尾（跳转之前）唯一到达的那次定义——定义在几条路共有的上游块里
    // （入口块算一次地址，经两条路都到条件跳转块、再从关键边进汇合块），定义读到的局部在任何一条路上都没被改写。
    let end = ctx
        .current
        .get(&source)
        .map(|block| block.statements.len() as i32 - 1)
        .unwrap_or(0)
        .max(0);
    let flowed = ctx.flow_resolve(id, (source, end))?;
    let candidate = if allow_copies {
        (*flowed).clone()
    } else {
        advanced_base(&flowed)
    };
    if is_address(&candidate, false)
        || (allow_copies
            && matches!(
                candidate.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ))
    {
        Some(candidate)
    } else {
        None
    }
}

/// 带回写的访存留下的基址（`str s1, [x8, #32]!` 之后的 x8）就是原基址加那个常数，和 `add` 算出来的地址是一回事：
/// 写成同一种式子，这条来路上经它的访存才和别的来路一样落到「基址 + 位移」上。
fn advanced_base(value: &SemanticExpression) -> SemanticExpression {
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
        && matches!(name.as_ref(), STORE_WRITEBACK | ADDRESS_WRITEBACK)
        && arguments.len() == 2
        && SemanticConstants::try_int64(&arguments[1]).is_some()
    {
        let mut advanced = value.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: new_name,
            arguments: new_args,
            ..
        } = &mut advanced.kind
        {
            *new_name = Arc::from("ptr.add");
            *new_args = arguments.clone();
        }
        advanced
    } else {
        value.clone()
    }
}

/// 地址经寄存器拷贝传过来（`x8 = x20`，x20 在入口块算好 `this + 0x44a`）：拷贝那一刻 x20 唯一到达的那次定义，
/// 或者当 x20 在多条分支上被重复赋成同一个纯形参地址式（含再转手一层拷贝）时，取该一致的纯形参地址式。
/// 只认只读形参和常量的地址式——搬到哪条来路上都是同一个值；不是拷贝的原样返回。
fn through_copy(
    ctx: &SplitCtx,
    value: &SemanticExpression,
    at: (i32, i32),
) -> Option<SemanticExpression> {
    let SemanticExpressionKind::Local {
        id: copied_id,
        preferred_name,
        ..
    } = &value.kind
    else {
        return Some(value.clone());
    };
    let copied_id = *copied_id;
    // 栈指针本身就是帧上偏移 0 的地址（如 switch 某一路直接 `x9 = sp#77`，其余路是 `sp#77 + 4/8/12`）。
    if preferred_name.as_deref() == Some("sp") {
        return Some(value.clone());
    }
    if let Some(defined) = ctx.flow_resolve(copied_id, at)
        && is_pure_parameter_address(&defined)
    {
        return Some((*defined).clone());
    }
    uniform_parameter_address(ctx, copied_id, &mut HashSet::new())
}

fn is_pure_parameter_address(expression: &SemanticExpression) -> bool {
    let nodes = walk_expr(expression);
    !nodes
        .iter()
        .any(|item| matches!(item.kind, SemanticExpressionKind::Local { .. }))
        && nodes
            .iter()
            .any(|item| matches!(item.kind, SemanticExpressionKind::Parameter { .. }))
}

fn uniform_parameter_address(
    ctx: &SplitCtx,
    local_id_value: i32,
    visiting: &mut HashSet<i32>,
) -> Option<SemanticExpression> {
    if !visiting.insert(local_id_value) {
        return None;
    }
    let sites = ctx.definitions.get(&local_id_value)?;
    if sites.is_empty() {
        return None;
    }
    let sites = sites.clone();
    let mut agreed: Option<SemanticExpression> = None;
    for (block_id, index) in sites {
        let block = ctx.current.get(&block_id)?;
        if index >= block.statements.len() {
            return None;
        }
        let SemanticStatementKind::Assign { value: rhs, .. } = &block.statements[index].kind else {
            return None;
        };
        let mut resolved = advanced_base(rhs);
        if let SemanticExpressionKind::Local { id: inner_id, .. } = &resolved.kind {
            let inner_id = *inner_id;
            if let Some(reached) = ctx.flow_resolve(inner_id, (block_id, index as i32))
                && is_pure_parameter_address(&reached)
            {
                resolved = (*reached).clone();
            } else if let Some(uniform) = uniform_parameter_address(ctx, inner_id, visiting) {
                resolved = uniform;
            } else {
                return None;
            }
        } else if !is_pure_parameter_address(&resolved) {
            return None;
        }
        match &agreed {
            None => agreed = Some(resolved),
            Some(existing) => {
                if !structurally_equal(existing, &resolved) {
                    return None;
                }
            }
        }
    }
    agreed
}

/// 地址运算：帧 / 对象 / 数组基址加常数或加按位移放大的下标；或者方法自己的 ref / out 形参——它在寄存器里就是一枚指针
/// （g3 Localize.DeserializeTranslation 两条路各写一个 out 形参，clang 把两次 `str x0, [p]` 并成汇合块里经 φ(&value, &secondary) 的一次，
/// 拆回来才是 `value = …` / `secondary = …`）。
/// `field_reads`：基址可以是读出来的实例字段（`ptr.add(48, pair2.value)`：按值传进来的 KeyValuePair 里那个对象引用，AnyRPG AuctionPanel 的排序 lambda 里
/// `pair2.Value.CurrencyAmount.CompareTo(…)` 的接收者）。调用方负责保证搬过去的路上没有写内存。
fn is_address(value: &SemanticExpression, field_reads: bool) -> bool {
    if matches!(&value.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if &**name == "sp")
    {
        return true;
    }
    if matches!(value.kind, SemanticExpressionKind::Parameter { .. })
        && (matches!(value.ty, TypeConstraint::ManagedByRef { .. })
            || ByRefParameterAccessFolding::is_by_ref(value))
    {
        return true;
    }
    let shaped = match &value.kind {
        SemanticExpressionKind::Binary { operator, .. } => {
            matches!(operator.as_ref(), "+" | "-")
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "ptr.add",
        _ => false,
    };
    shaped
        && (if field_reads {
            pure_or_field_read(value)
        } else {
            pure(value)
        })
        && walk_expr(value).iter().any(|item| {
            matches!(
                item.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
        })
}

/// 不写内存、不调用：跳转，或值里没有调用 / 分配的局部赋值。
fn leaves_memory(statement: &SemanticStatement) -> bool {
    match &statement.kind {
        SemanticStatementKind::Branch { .. } => true,
        SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
        {
            !SemanticExpressionWalk::all(Some(value)).iter().any(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call."))
            })
        }
        _ => false,
    }
}

fn pure_or_field_read(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } => pure_or_field_read(receiver),
        SemanticExpressionKind::Unary { operand, .. } => pure_or_field_read(operand),
        SemanticExpressionKind::Binary { left, right, .. } => {
            pure_or_field_read(left) && pure_or_field_read(right)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.add" | "ptr.sub") => {
            arguments.iter().all(pure_or_field_read)
        }
        _ => pure(expression),
    }
}

/// `ptr.add(arr, i << k)[c]` / `(arr + i * s)[c]`：数组地址加上按元素体积放大的下标，就是 `arr[i + c]`。
/// 放大倍数必须等于元素体积，否则留原样。
fn normalize_interior_element(
    element: &SemanticExpression,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> SemanticExpression {
    let SemanticExpressionKind::ArrayElement {
        array,
        index,
        second,
        extra_indices,
    } = &element.kind
    else {
        return element.clone();
    };
    if second.is_some() {
        return element.clone();
    }
    let pair = match &array.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            Some((arguments[0].clone(), arguments[1].clone()))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => Some(((**left).clone(), (**right).clone())),
        _ => None,
    };
    let Some(pair) = pair else {
        return element.clone();
    };
    let (array_expr, offset) = split_array_offset(pair.0, pair.1);
    let Some(array_expr) = array_expr else {
        return element.clone();
    };
    let Some(offset) = offset else {
        return element.clone();
    };
    let Some(element_type) = ManagedArrayType::try_element(&array_expr.ty) else {
        return element.clone();
    };
    let Some(stride) = element_bytes(&element_type, lookup, context) else {
        return element.clone();
    };
    let Some(scaled) = scaled_index(&offset, stride) else {
        return element.clone();
    };
    let combined = if SemanticConstants::try_int64(index) == Some(0) {
        scaled.clone()
    } else {
        SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(scaled.clone()),
                right: index.clone(),
            },
            scaled.ty.clone(),
            element.evidence.clone(),
        )
    };
    SemanticExpression::new(
        SemanticExpressionKind::ArrayElement {
            array: Arc::new(array_expr),
            index: Arc::new(combined),
            second: second.clone(),
            extra_indices: extra_indices.clone(),
        },
        element.ty.clone(),
        element.evidence.clone(),
    )
}

fn split_array_offset(
    left: SemanticExpression,
    right: SemanticExpression,
) -> (Option<SemanticExpression>, Option<SemanticExpression>) {
    if ManagedArrayType::is_array(&left.ty) {
        (Some(left), Some(right))
    } else if ManagedArrayType::is_array(&right.ty) {
        (Some(right), Some(left))
    } else {
        (None, None)
    }
}

fn scaled_index(offset: &SemanticExpression, stride: i64) -> Option<SemanticExpression> {
    match &offset.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "<<" => match SemanticConstants::try_int64(right) {
            Some(bits) if (0..32).contains(&bits) && (1i64 << bits) == stride => {
                Some((**left).clone())
            }
            _ if stride == 1 && matches!(offset.ty, TypeConstraint::Integer { .. }) => {
                Some(offset.clone())
            }
            _ => None,
        },
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "*" => {
            if SemanticConstants::try_int64(right) == Some(stride) {
                Some((**left).clone())
            } else if SemanticConstants::try_int64(left) == Some(stride) {
                Some((**right).clone())
            } else {
                None
            }
        }
        _ if stride == 1 && matches!(offset.ty, TypeConstraint::Integer { .. }) => {
            Some(offset.clone())
        }
        _ => None,
    }
}

fn element_bytes(
    element: &TypeConstraint,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<i64> {
    match element {
        TypeConstraint::Integer { width, .. } if *width <= 8 => Some(1),
        TypeConstraint::Integer { width, .. } => Some((*width / 8) as i64),
        TypeConstraint::Float { width, .. } => Some((*width / 8) as i64),
        TypeConstraint::ManagedReference { ty: Some(key), .. }
            if lookup.is_some_and(|l| l.is_value_type(key, Some(context)) == Some(true)) =>
        {
            lookup
                .and_then(|l| l.unboxed_instance_size(key, Some(context)))
                .map(|size| size as i64)
        }
        TypeConstraint::ManagedReference { .. } => Some(8),
        _ => None,
    }
}

/// `SunkPrefix` / `SunkBody` 把汇合块前导语句原样搬回各来路块末尾时，若搬过去的访存语句
/// （如 `v = load.unknown(x1#233)`）读的是本来路块前面刚算好的纯地址局部
/// （如 `x1#233 = 8 + rBoxPoint` / `x1#233 = rBoxPoint`），就地把访存基址换成该来路块里的精确基址与位移，
/// 避免多赋值地址局部因类型统一丢失常位移而被错误解成首字段（如 `rBoxPoint2.x` 替代 `rBoxPoint.z`）。
fn substitute_block_address_defs(
    moved_statements: &[SemanticStatement],
    source_body: &[SemanticStatement],
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Vec<SemanticStatement> {
    let mut reaching: IndexMap<i32, SemanticExpression> = IndexMap::new();
    let body_limit = source_body.len().saturating_sub(1);
    for statement in &source_body[..body_limit] {
        update_reaching(statement, &mut reaching);
    }
    if reaching.is_empty() {
        return moved_statements.to_vec();
    }
    let mut result: Vec<SemanticStatement> = Vec::new();
    for statement in moved_statements {
        let rewritten = rewrite_memory_base(statement, &reaching, lookup, context);
        update_reaching(&rewritten, &mut reaching);
        result.push(rewritten);
    }
    result
}

fn update_reaching(statement: &SemanticStatement, map: &mut IndexMap<i32, SemanticExpression>) {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
        {
            let written_id = local_id(target).expect("written local");
            invalidate_local(map, written_id);
            if is_pure_block_address(value, written_id) {
                map.insert(written_id, (**value).clone());
            } else {
                map.shift_remove(&written_id);
            }
            return;
        }
        SemanticStatementKind::Assign { target, .. }
            if matches!(target.kind, SemanticExpressionKind::Parameter { .. }) =>
        {
            if let SemanticExpressionKind::Parameter { index, .. } = &target.kind {
                invalidate_parameter(map, *index);
            }
            return;
        }
        _ => {}
    }
    // 若语句含调用，保守使所有经局部变量定义的地址失效（形参本身地址不变，但局部可能经 ref 改写）。
    if SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
        matches!(node.kind, SemanticExpressionKind::Call { .. })
            || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call."))
    }) {
        let stale: Vec<i32> = map
            .iter()
            .filter(|(_, value)| {
                walk_expr(value)
                    .iter()
                    .any(|node| matches!(node.kind, SemanticExpressionKind::Local { .. }))
            })
            .map(|(key, _)| *key)
            .collect();
        for key in stale {
            map.shift_remove(&key);
        }
    }
}

fn invalidate_local(map: &mut IndexMap<i32, SemanticExpression>, id: i32) {
    map.shift_remove(&id);
    let stale: Vec<i32> = map
        .iter()
        .filter(|(_, value)| {
            walk_expr(value).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id: read, .. } if *read == id)
            })
        })
        .map(|(key, _)| *key)
        .collect();
    for key in stale {
        map.shift_remove(&key);
    }
}

fn invalidate_parameter(map: &mut IndexMap<i32, SemanticExpression>, index: i32) {
    let stale: Vec<i32> = map
        .iter()
        .filter(|(_, value)| {
            walk_expr(value).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Parameter { index: param, .. } if *param == index)
            })
        })
        .map(|(key, _)| *key)
        .collect();
    for key in stale {
        map.shift_remove(&key);
    }
}

fn is_pure_block_address(expression: &SemanticExpression, target_id: i32) -> bool {
    if walk_expr(expression).iter().any(
        |node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == target_id),
    ) {
        return false;
    }
    fn is_base_plus_const(basis: &SemanticExpression, offset: &SemanticExpression) -> bool {
        matches!(
            basis.kind,
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
        ) && SemanticConstants::try_int64(offset).is_some()
    }
    match &expression.kind {
        SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            is_base_plus_const(left, right) || is_base_plus_const(right, left)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            is_base_plus_const(&arguments[0], &arguments[1])
                || is_base_plus_const(&arguments[1], &arguments[0])
        }
        _ => false,
    }
}

fn rewrite_memory_base(
    statement: &SemanticStatement,
    map: &IndexMap<i32, SemanticExpression>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> SemanticStatement {
    if map.is_empty() {
        return statement.clone();
    }
    if let SemanticStatementKind::StoreIntrinsic {
        name,
        arguments,
        access_width,
        value_count,
        zero_from,
    } = &statement.kind
        && matches!(name.as_ref(), "store.unknown" | "store.compound")
    {
        let value_count_usize = if name.as_ref() == "store.compound" {
            2usize
        } else {
            1usize
        };
        if arguments.len() > value_count_usize
            && let Some(store_addr_id) = local_id(&arguments[value_count_usize])
            && let Some(store_addr) = map.get(&store_addr_id)
        {
            if let Some(rebased) = on_base_and_displacement(statement, store_addr_id, store_addr) {
                return rebased;
            }
            let mut next_args: Vec<SemanticExpression> = arguments.to_vec();
            next_args[value_count_usize] = store_addr.clone();
            return SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(next_args),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            };
        }
    }

    SemanticExpressionMap::map_statement(statement, &|expression: Arc<SemanticExpression>| {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && !arguments.is_empty()
            && let Some(load_addr_id) = local_id(&arguments[0])
            && let Some(load_addr) = map.get(&load_addr_id)
        {
            if let Some((basis, added_offset)) = try_split_base_offset(load_addr) {
                let rest = &arguments[1..];
                if rest.is_empty() {
                    let offset_ty = TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Signed,
                        evidence: expression.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    };
                    let offset_expr = SemanticExpression::constant(
                        ConstValue::I64(added_offset),
                        offset_ty,
                        expression.evidence.clone(),
                    );
                    return with_arguments(&expression, vec![basis, offset_expr]);
                }
                if rest.len() == 1
                    && let Some(existing) = SemanticConstants::try_int64(&rest[0])
                {
                    let offset_expr = SemanticExpression::constant(
                        ConstValue::I64(existing.wrapping_add(added_offset)),
                        rest[0].ty.clone(),
                        expression.evidence.clone(),
                    );
                    return with_arguments(&expression, vec![basis, offset_expr]);
                }
            }
            let mut next_args: Vec<SemanticExpression> = arguments.to_vec();
            next_args[0] = load_addr.clone();
            return with_arguments(&expression, next_args);
        }

        if matches!(expression.kind, SemanticExpressionKind::ArrayElement { .. }) {
            return Arc::new(normalize_interior_element(&expression, lookup, context));
        }
        expression
    })
}

fn try_split_base_offset(definition: &SemanticExpression) -> Option<(SemanticExpression, i64)> {
    let (a, b) = match &definition.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
            (arguments[0].clone(), arguments[1].clone())
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => ((**left).clone(), (**right).clone()),
        _ => return None,
    };
    if let Some(offset) = SemanticConstants::try_int64(&a)
        && matches!(
            b.kind,
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
        )
    {
        return Some((b, offset));
    }
    if let Some(offset) = SemanticConstants::try_int64(&b)
        && matches!(
            a.kind,
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
        )
    {
        return Some((a, offset));
    }
    None
}

/// 把拆分依据的地址局部按本条来路换掉（别的 φ 一并换、数组内层元素规整），与 C# 三处 `Map` 闭包同式。
fn map_copy(
    statement: &SemanticStatement,
    address_id: i32,
    definition: &SemanticExpression,
    others: Option<&IndexMap<i32, IndexMap<i32, SemanticExpression>>>,
    source: i32,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> SemanticStatement {
    let rebased = on_base_and_displacement(statement, address_id, definition)
        .unwrap_or_else(|| statement.clone());
    SemanticExpressionMap::map_statement(&rebased, &|expr: Arc<SemanticExpression>| {
        if matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if *id == address_id) {
            return Arc::new(definition.clone());
        }
        if let Some(others) = others
            && let SemanticExpressionKind::Local { id: other_id, .. } = &expr.kind
            && let Some(per_source) = others.get(other_id)
            && let Some(value) = per_source.get(&source)
        {
            return Arc::new(value.clone());
        }
        if matches!(expr.kind, SemanticExpressionKind::ArrayElement { .. }) {
            return Arc::new(normalize_interior_element(&expr, lookup, context));
        }
        expr
    })
}

fn with_arguments(
    expression: &Arc<SemanticExpression>,
    arguments: Vec<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let mut next = (**expression).clone();
    if let SemanticExpressionKind::RuntimeIntrinsic {
        arguments: args, ..
    } = &mut next.kind
    {
        *args = Arc::from(arguments);
    }
    Arc::new(next)
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// 赋值目标是局部时那颗目标表达式本身（C# `ReferenceEquals` 比较用其同一引用）。
fn assign_local_target(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, .. }
            if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
        {
            Some(target.clone())
        }
        _ => None,
    }
}

fn assign_local_id(statement: &SemanticStatement) -> Option<i32> {
    assign_local_target(statement).and_then(|target| local_id(&target))
}

fn walk_expr(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
}
