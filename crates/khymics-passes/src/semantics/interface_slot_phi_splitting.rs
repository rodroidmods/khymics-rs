//! Port of `Khymics.Decompiler/Semantics/InterfaceSlotPhiSplitting.cs` (880 lines).
//!
//! clang 把几次带身份实参的运行时调用的尾巴合成一份（尾合并）：各臂只给身份实参赋值再汇合，汇合后只做一次。身份实参成了 φ，
//! C# 里写不出「对一个 φ 的类型拆箱、调一个 φ 的接口方法」，这次调用只能留成残留。
//!
//! NOTE(port): Rust IR 的 `RuntimeIntrinsic` 没有 C# 的 `Operation` 字段（见 core 的
//! `semantic_ir.rs` TODO(port)），`RuntimeOperation.Interface` / `Box` 等判据降级为
//! `RuntimeOperation::try_parse_intrinsic(name)`（`il2cpp.*` 名），与其它族一致；
//! `call.indirect` 的「Operation 为空」臂对应 `try_parse_intrinsic` 为 `None`。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::method_info_call_folding::MethodInfoCallFolding;
use super::runtime_operations::RuntimeOperation;
use super::runtime_structure_folding::INTERNAL_CALL_PREFIX;
use super::semantic_constants::SemanticConstants;
use super::semantic_flow::SemanticFlow;
use super::semantic_jump_tables::SemanticJumpTables;
use super::semantic_reachability::SemanticReachability;

/// C# `record InterfaceSlotPhiSplittingResult(SemanticMethod Method, int Split)`.
#[derive(Debug)]
pub struct InterfaceSlotPhiSplittingResult {
    pub method: SemanticMethod,
    pub split: i32,
}

pub struct InterfaceSlotPhiSplitting;

/// 一份复制里最多这么多条语句：只复制派发 / 拆箱的尾巴，不复制大段代码。
const MAX_REGION_STATEMENTS: usize = 32;

/// 一个方法最多拆这么多处汇合。
const MAX_ROUNDS: i32 = 12;

type ValuesMap = IndexMap<String, Arc<SemanticExpression>>;

impl InterfaceSlotPhiSplitting {
    pub fn apply(method: SemanticMethod) -> InterfaceSlotPhiSplittingResult {
        let mut current = method;
        let mut split: i32 = 0;
        while split < MAX_ROUNDS {
            match Self::split_one(&current) {
                Some(next) => {
                    current = SemanticReachability::keep_reachable(&next, &IndexMap::<i32, SemanticBlock>::new());
                    split += 1;
                }
                None => break,
            }
        }
        InterfaceSlotPhiSplittingResult {
            method: current,
            split,
        }
    }

    fn split_one(method: &SemanticMethod) -> Option<SemanticMethod> {
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let ids: IndexSet<i32> = blocks.keys().copied().collect();
        let registry = SemanticReachability::current_registry();
        let mut jumps: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            let targets = SemanticJumpTables::targets(block, registry.as_ref(), &ids)?;
            jumps.insert(block.id, targets);
        }

        let predecessors = SemanticFlow::predecessors(
            method,
            true,
            Some(&|block: &SemanticBlock| jumps[&block.id].clone()),
        );
        let landing_pads: IndexSet<i32> = method
            .blocks
            .iter()
            .filter(|block| !block.exception_successors.is_empty())
            .flat_map(|block| block.exception_successors.iter().copied())
            .collect();
        let single = Self::single_definitions(method);

        for slow_block in &method.blocks {
            if landing_pads.contains(&slow_block.id) {
                continue;
            }
            for helper_index in 0..slow_block.statements.len() {
                let statement = &slow_block.statements[helper_index];
                let Some(identity) = Self::identity(statement) else {
                    continue;
                };
                if identity.is_empty() {
                    continue;
                }

                // 间接调用的目标：各臂各自取得的本机函数指针（icall 解析调用的结果、缓存槽的读）也算身份，见 Values。
                let indirect_target = matches!(&statement.kind, SemanticStatementKind::Assign { value, .. } | SemanticStatementKind::Expression { value } if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.indirect"));

                for (argument_id, is_slot, is_interface) in identity {
                    let Some((line, root)) = Self::line(
                        slow_block,
                        helper_index,
                        argument_id,
                        &blocks,
                        &predecessors,
                        &landing_pads,
                    ) else {
                        continue;
                    };

                    let entries: Vec<i32> = predecessors[&line[0].id].clone();
                    if entries.len() < 2
                        || entries.iter().any(|entry| {
                            !matches!(
                                blocks[entry].statements.last().map(|last| &last.kind),
                                Some(
                                    SemanticStatementKind::Branch { .. }
                                        | SemanticStatementKind::ConditionalBranch { .. }
                                )
                            )
                        })
                    {
                        continue;
                    }

                    // 按前驱分开确实有用：每路的值都认得出，合起来不唯一，至少一路比合起来少。
                    let call_sites = indirect_target && !is_slot;
                    let mut reaching: Vec<Option<ValuesMap>> = Vec::new();
                    for entry in &entries {
                        reaching.push(Self::values(
                            root,
                            is_slot,
                            *entry,
                            blocks[entry].statements.len(),
                            &blocks,
                            &predecessors,
                            &landing_pads,
                            &single,
                            0,
                            call_sites,
                        ));
                    }
                    if reaching.iter().any(|values| values.is_none()) {
                        continue;
                    }
                    let mut union_keys: Vec<String> = Vec::new();
                    for values in reaching.iter().flatten() {
                        for key in values.keys() {
                            if !union_keys.contains(key) {
                                union_keys.push(key.clone());
                            }
                        }
                    }
                    let union_count = union_keys.len();
                    if union_count < 2 {
                        continue;
                    }
                    if reaching
                        .iter()
                        .all(|values| values.as_ref().is_some_and(|map| map.len() == union_count))
                    {
                        continue;
                    }
                    if Self::boxed_value_varies_within_an_entry(
                        &line,
                        helper_index,
                        &entries,
                        &blocks,
                        &predecessors,
                    ) {
                        continue;
                    }
                    let Some(region) = Self::region(
                        &line,
                        slow_block,
                        helper_index,
                        is_interface,
                        &blocks,
                        &landing_pads,
                    ) else {
                        continue;
                    };
                    if entries
                        .iter()
                        .any(|entry| region.iter().any(|block| block.id == *entry))
                    {
                        continue;
                    }

                    // 代进去的只能是纯值（句柄 / 槽号常数）：查找的结果是一次调用，代过去就多调一次。
                    let mut fixed_values: Vec<Option<Arc<SemanticExpression>>> = Vec::new();
                    for values in reaching.iter().flatten() {
                        let fixed = if values.len() == 1 {
                            let only = values.values().next().unwrap();
                            if (Self::handle_key(only).is_some() || Self::slot_key(only).is_some())
                                && SemanticExpressionWalk::all(Some(only)).iter().all(|node| {
                                    match &node.kind {
                                        SemanticExpressionKind::Local { id, .. } => {
                                            single.contains_key(id)
                                        }
                                        _ => true,
                                    }
                                })
                            {
                                Some(only.clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        fixed_values.push(fixed);
                    }
                    return Some(Self::duplicate(
                        method,
                        &blocks,
                        &region,
                        &entries,
                        root,
                        &fixed_values,
                    ));
                }
            }
        }

        None
    }

    /// <summary>
    /// 带身份实参的运行时调用：接口派发慢路径的接口与槽号；分配、装箱、拆箱、类型检查的局部实参（是不是句柄由到达值判，对象实参自然不算）。
    /// </summary>
    fn identity(statement: &SemanticStatement) -> Option<Vec<(i32, bool, bool)>> {
        let helper: Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => value.clone(),
            SemanticStatementKind::Expression { value } => value.clone(),
            _ => return None,
        };
        let SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } = &helper.kind else {
            return None;
        };
        let operation = helper.runtime_operation();
        match operation {
            Some(RuntimeOperation::Interface) if arguments.len() == 3 => {
                let mut identity: Vec<(i32, bool, bool)> = Vec::new();
                if let SemanticExpressionKind::Local { id, .. } = &arguments[1].kind {
                    identity.push((*id, false, true));
                }
                if let SemanticExpressionKind::Local { id, .. } = &arguments[2].kind {
                    identity.push((*id, true, true));
                }
                Some(identity)
            }
            Some(
                RuntimeOperation::ObjectNew
                | RuntimeOperation::ArrayNew
                | RuntimeOperation::Box
                | RuntimeOperation::Unbox
                | RuntimeOperation::IsInst
                | RuntimeOperation::CastClass,
            ) => Some(
                arguments
                    .iter()
                    .filter_map(|argument| match &argument.kind {
                        SemanticExpressionKind::Local { id, .. } => Some((*id, false, false)),
                        _ => None,
                    })
                    .collect(),
            ),
            None if name.as_ref() == "call.indirect" && !arguments.is_empty() => {
                // 间接调用的目标由哪几个局部算出（invoker 协议 `blr MethodInfo->invoker_method` 读的 x1）：各臂的 MethodInfo 不同，
                // 尾合并后目标就是 φ（Spine OrderedDictionary.set_Item 的 `values[index] = value` 与 `Add(key, value)`）。
                // 只看目标：实参里的 φ 句柄是数据（`F(c ? typeof(A) : typeof(B))`），调用本身是确定的，不拆。
                let target = Arc::new(arguments[arguments.len() - 1].clone());
                let mut seen: HashSet<i32> = HashSet::new();
                let mut result: Vec<(i32, bool, bool)> = Vec::new();
                for node in SemanticExpressionWalk::all(Some(&target)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && seen.insert(*id)
                    {
                        result.push((*id, false, false));
                    }
                }
                Some(result)
            }
            _ => None,
        }
    }

    /// <summary>
    /// 从 helper 往上的直线段，与 argument 在段首处的根局部：段内只经过它的拷贝（<c>x1 = x8</c>）；段内给它赋了别的值，
    /// 身份就在段里定了，返回 null。每块只从上一块跳来（条件分支的另一支出段也行），段首是第一个有多个前驱的块。
    /// </summary>
    fn line(
        slow_block: &SemanticBlock,
        helper_index: usize,
        argument: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        landing_pads: &IndexSet<i32>,
    ) -> Option<(Vec<SemanticBlock>, i32)> {
        let mut root = argument;
        if !Self::follow_copies(&slow_block.statements, helper_index, &mut root) {
            return None;
        }

        let mut line: Vec<SemanticBlock> = vec![slow_block.clone()];
        let mut top: SemanticBlock = slow_block.clone();
        loop {
            let Some(from) = predecessors.get(&top.id) else {
                break;
            };
            if from.len() != 1 {
                break;
            }
            let Some(above) = blocks.get(&from[0]) else {
                break;
            };
            if landing_pads.contains(&above.id) || line.iter().any(|block| block.id == above.id) {
                break;
            }
            let jumps_to_top = match above.statements.last().map(|last| &last.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => *target_block == top.id,
                Some(SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) => *true_block == top.id || *false_block == top.id,
                _ => false,
            };
            if !jumps_to_top {
                break;
            }
            if !Self::follow_copies(&above.statements, above.statements.len(), &mut root) {
                return None;
            }
            line.insert(0, above.clone());
            top = above.clone();
        }

        if landing_pads.contains(&top.id) {
            None
        } else {
            Some((line, root))
        }
    }

    /// 从 end 往前，把 root 换成它拷自的局部；碰到给它赋别的值返回 false。
    fn follow_copies(statements: &[SemanticStatement], end: usize, root: &mut i32) -> bool {
        for index in (0..end.min(statements.len())).rev() {
            if let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && *target_id == *root
            {
                if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind {
                    *root = *source_id;
                } else {
                    return false;
                }
            }
        }
        true
    }

    /// <summary>
    /// local 在（块, 位置）处每条路径上的值：最近一次赋值是拷贝就从那次赋值处接着找被拷的局部；按 metadata 句柄名
    /// （槽号按整数常量）分组。有一路认不出、经过落地点、或走到入口都没赋过，返回 null。
    /// </summary>
    #[allow(clippy::too_many_arguments)]
    fn values(
        local: i32,
        is_slot: bool,
        block_id: i32,
        end: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        landing_pads: &IndexSet<i32>,
        single: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
        call_sites: bool,
    ) -> Option<ValuesMap> {
        if depth > 8 {
            return None;
        }

        let mut values: ValuesMap = IndexMap::new();
        let mut visited: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(block_id, end)];
        while let Some((id, limit)) = pending.pop() {
            let block = blocks.get(&id)?;
            let mut assigned = false;
            for index in (0..limit.min(block.statements.len())).rev() {
                let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
                else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                    continue;
                };
                if *target_id != local {
                    continue;
                }

                assigned = true;
                if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind {
                    let copied = Self::values(
                        *source_id,
                        is_slot,
                        id,
                        index,
                        blocks,
                        predecessors,
                        landing_pads,
                        single,
                        depth + 1,
                        call_sites,
                    )?;
                    for (key, copied_value) in copied {
                        values.entry(key).or_insert(copied_value);
                    }
                } else if let Some(key) = if is_slot {
                    Self::slot_key(value)
                } else {
                    Self::handle_key(value)
                } {
                    values.entry(key).or_insert_with(|| value.clone());
                } else if !is_slot
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                    && MethodInfoCallFolding::is_generic_virtual_lookup_in(value, single)
                {
                    // 泛型虚派发查出来的 MethodInfo（GetGenericVirtualMethod(vtable[M->slot].method, M)）：每一处查找各算一种身份——
                    // 几条臂各查一次再汇合，blr 只剩一次（MoreMountains GetReferenceHolder 五个 case 的 GetFeedbackOfType<T>）。
                    // 复制开之后每份只到达一处查找，派发按单赋值认得出。
                    values
                        .entry(format!("lookup@{id}:{index}"))
                        .or_insert_with(|| value.clone());
                } else if call_sites
                    && let SemanticExpressionKind::RuntimeIntrinsic { name: produced, .. } =
                        &value.kind
                    && (produced.as_ref().starts_with(INTERNAL_CALL_PREFIX)
                        || produced.as_ref() == "call.unknown")
                {
                    // 间接调用的目标在各臂各自取得：extern 方法（icall）的本机函数指针是解析调用的结果或缓存槽的读，签名相同的几个 extern 方法
                    // 的尾巴被并成一次 `blr`（UnityEngine Event.KeyboardEvent 里几十处 `evt.keyCode = …` / `evt.modifiers = …`）。每一处取得算一种身份；
                    // 不代入（解析调用代过去就多调一次），复制开之后每份的目标只有一个到达定义，icall 就认得出。
                    let key = if produced.as_ref() == "call.unknown" {
                        format!("site@{id}:{index}")
                    } else {
                        produced.to_string()
                    };
                    values.entry(key).or_insert_with(|| value.clone());
                } else {
                    return None;
                }

                break;
            }

            if assigned {
                continue;
            }

            if landing_pads.contains(&id) {
                return None;
            }
            let from = predecessors.get(&id)?;
            if from.is_empty() {
                return None;
            }
            for predecessor in from {
                if visited.insert(*predecessor)
                    && let Some(predecessor_block) = blocks.get(predecessor)
                {
                    pending.push((*predecessor, predecessor_block.statements.len()));
                }
            }
        }

        Some(values)
    }

    /// <summary>
    /// 装箱的值在某条来路上仍是 φ（Newtonsoft JValue.Operation：四个十进制 case 各把结果写进 sp+8 再汇进同一条来路；IsoDateTimeConverter.ReadJson
    /// 各臂写进不同的格、地址也是 φ；JPath.TryParseValue 几个 case 把 false / true 写进 sp 再汇合）：按来路拆开的那一份里那一格仍装着好几条臂的值，
    /// 帧格成了几种类型共用（定成 BigInteger 再拿去装 Double），或读回被前递到更早的清零上（`new DateTimeOffset(dt)` 成了 `default(DateTimeOffset)`，静默错码），
    /// switch 也跟着散了。这种交给装箱折叠按臂连值带类一起分（ValueBoxFolding）。每条来路上值都唯一的照拆（ReflectionUtils.GetDefaultValue：
    /// 七个整数 case 共用一段 `store 0`，各来路只到达一处写）。
    /// 判据按值的到达定义：地址按每条来路上最近的那次赋值解成帧格，不止一格就是 φ；从来路往上找那一格最近的写（存储，或把那一格的地址交出去的调用——就地构造），
    /// 不止一处就是 φ。汇合之后、装箱之前段里自己写了那一格的，值在汇合后才定。说不清（走得太远）时按 φ 算，不拆。
    /// </summary>
    fn boxed_value_varies_within_an_entry(
        line: &[SemanticBlock],
        helper_index: usize,
        entries: &[i32],
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> bool {
        let Some(last_block) = line.last() else {
            return false;
        };
        let Some(statement) = last_block.statements.get(helper_index) else {
            return false;
        };
        let helper: Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => value.clone(),
            SemanticStatementKind::Expression { value } => value.clone(),
            _ => return false,
        };
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &helper.kind else {
            return false;
        };
        if helper.runtime_operation() != Some(RuntimeOperation::Box) || arguments.len() < 2 {
            return false;
        }
        let address = Arc::new(arguments[1].clone());

        for entry in entries {
            let cells: Option<HashSet<(i32, i64)>> =
                if let SemanticExpressionKind::Local { id, .. } = &address.kind {
                    Self::address_cells(*id, *entry, blocks, predecessors)
                } else {
                    Self::frame_cell(&address, None).map(|direct| HashSet::from([direct]))
                };
            match &cells {
                Some(found) if found.len() == 1 => {}
                Some(found) => return !found.is_empty(),
                None => return true,
            }
            let cell = cells.unwrap().into_iter().next().unwrap();

            let mut in_line = false;
            for (position, block) in line.iter().enumerate() {
                let limit = if position + 1 == line.len() {
                    helper_index.min(block.statements.len())
                } else {
                    block.statements.len()
                };
                if block.statements[..limit]
                    .iter()
                    .any(|written| Self::writes_cell(written, cell))
                {
                    in_line = true;
                    break;
                }
            }
            if !in_line {
                match Self::reaching_writes(cell, *entry, blocks, predecessors) {
                    Some(writes) if writes.len() <= 1 => {}
                    _ => return true,
                }
            }
        }

        false
    }

    /// <summary>
    /// 地址局部在 entry 末尾的值落在哪几格：每条路径上最近的赋值（拷贝接着追被拷的局部）；赋的不是「基址 + 常量」
    /// （帧基址 sp 自己在入口的定义）或走到入口都没赋过，局部本身就是基址、位移 0。走得太远说不清时为 null。
    /// </summary>
    fn address_cells(
        local: i32,
        entry: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Option<HashSet<(i32, i64)>> {
        let mut cells: HashSet<(i32, i64)> = HashSet::new();
        let mut visited: HashSet<(i32, i32)> = HashSet::new();
        let mut pending: Vec<(i32, usize, i32)> = Vec::new();
        let first = blocks.get(&entry)?;
        pending.push((entry, first.statements.len(), local));
        while let Some((block_id, end, item_local)) = pending.pop() {
            if !visited.insert((block_id, item_local)) {
                continue;
            }
            if visited.len() > 256 {
                return None;
            }
            let block = blocks.get(&block_id)?;
            let mut found = false;
            for index in (0..end.min(block.statements.len())).rev() {
                let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
                else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                    continue;
                };
                if *target_id != item_local {
                    continue;
                }
                found = true;
                if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind {
                    pending.push((block_id, index, *source_id));
                } else {
                    cells.insert(Self::frame_cell(value, None).unwrap_or((item_local, 0)));
                }
                break;
            }
            if found {
                continue;
            }
            match predecessors.get(&block_id) {
                Some(from) if !from.is_empty() => {
                    for predecessor in from {
                        if let Some(above) = blocks.get(predecessor) {
                            pending.push((*predecessor, above.statements.len(), item_local));
                        }
                    }
                }
                _ => {
                    cells.insert((item_local, 0));
                }
            }
        }
        Some(cells)
    }

    /// 从 entry 末尾往上，每条路径上写 cell 的最近一句（块, 下标）；走得太远说不清时为 null。
    fn reaching_writes(
        cell: (i32, i64),
        entry: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Option<HashSet<(i32, i32)>> {
        let mut writes: HashSet<(i32, i32)> = HashSet::new();
        let mut visited: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![entry];
        while let Some(id) = pending.pop() {
            if !visited.insert(id) {
                continue;
            }
            if visited.len() > 256 {
                return None;
            }
            let block = blocks.get(&id)?;
            let mut found = false;
            for (index, statement) in block.statements.iter().enumerate().rev() {
                if Self::writes_cell(statement, cell) {
                    writes.insert((id, index as i32));
                    found = true;
                }
            }
            if !found && let Some(from) = predecessors.get(&id) {
                for predecessor in from {
                    pending.push(*predecessor);
                }
            }
        }
        Some(writes)
    }

    /// 写这一格：存到它的存储，或把它的地址交出去的调用（就地构造写的是 this 指向的那一格）。
    fn writes_cell(statement: &SemanticStatement, cell: (i32, i64)) -> bool {
        if matches!(
            &statement.kind,
            SemanticStatementKind::StoreIntrinsic { .. }
        ) && Self::stored_cell(statement) == Some(cell)
        {
            return true;
        }
        for root in SemanticExpressionWalk::roots(statement) {
            for node in SemanticExpressionWalk::all(Some(&root)) {
                match &node.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        ..
                    } => {
                        let mut handed: Vec<&SemanticExpression> = arguments.iter().collect();
                        if let Some(receiver) = receiver {
                            handed.insert(0, receiver);
                        }
                        if handed
                            .iter()
                            .any(|argument| Self::frame_cell(argument, None) == Some(cell))
                        {
                            return true;
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.as_ref().starts_with("call.")
                        && node.runtime_operation() != Some(RuntimeOperation::Box) =>
                    {
                        if arguments
                            .iter()
                            .any(|argument| Self::frame_cell(argument, None) == Some(cell))
                        {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// 存储写到的帧格：末尾是常量位移时前一个是基址，否则末尾就是基址、位移 0（store.unknown(v, sp)）。
    fn stored_cell(store: &SemanticStatement) -> Option<(i32, i64)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };
        if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            return Self::frame_cell(
                &arguments[arguments.len() - 2],
                Some(&arguments[arguments.len() - 1]),
            );
        }
        if arguments.len() >= 2 {
            return Self::frame_cell(&arguments[arguments.len() - 1], None);
        }
        None
    }

    /// 帧格：基址局部与常量位移（8 + sp，或存储的 base / offset 两个实参）。
    fn frame_cell(
        address: &SemanticExpression,
        offset: Option<&SemanticExpression>,
    ) -> Option<(i32, i64)> {
        let mut displacement: i64 = 0;
        if let Some(offset) = offset {
            displacement = SemanticConstants::try_int64(offset)?;
        }
        match &address.kind {
            SemanticExpressionKind::Local { id, .. } => Some((*id, displacement)),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+"
                && matches!(&left.kind, SemanticExpressionKind::Local { .. })
                && SemanticConstants::try_int64(right).is_some() =>
            {
                let local_id = match &left.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                Some((
                    local_id,
                    displacement + SemanticConstants::try_int64(right).unwrap(),
                ))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+"
                && matches!(&right.kind, SemanticExpressionKind::Local { .. })
                && SemanticConstants::try_int64(left).is_some() =>
            {
                let local_id = match &right.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                Some((
                    local_id,
                    displacement + SemanticConstants::try_int64(left).unwrap(),
                ))
            }
            _ => None,
        }
    }

    fn slot_key(value: &SemanticExpression) -> Option<String> {
        SemanticConstants::try_int64(value).map(|slot| slot.to_string())
    }

    /// <summary>
    /// metadata 句柄（接口 / 类的 klass、方法的 MethodInfo……）：metadata.*，或对它零位移的搬运读（与虚分派认接口实参同一套）。
    /// 分组键是句柄的完整身份：名字里只有定义，同一个定义的不同实例（List&lt;TKey&gt;.set_Item 与 List&lt;TValue&gt;.set_Item）
    /// 靠 usage 实例与类型区分——按名字分组会把两路并成「唯一值」，代进去的是其中一路的句柄。
    /// </summary>
    fn handle_key(value: &Arc<SemanticExpression>) -> Option<String> {
        let mut current = value.clone();
        for _depth in 0..8 {
            match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, usage_method, ..
                } if name.as_ref().starts_with("metadata.") => {
                    let usage_identity = usage_method
                        .as_ref()
                        .map(Self::method_identity)
                        .unwrap_or_default();
                    return Some(format!(
                        "{}|{}|{}",
                        name,
                        usage_identity,
                        Self::own_instance(name, &current.ty)
                    ));
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref().starts_with("load.")
                    && !arguments.is_empty()
                    && arguments[1..]
                        .iter()
                        .all(|offset| SemanticConstants::try_int64(offset) == Some(0)) =>
                {
                    current = Arc::new(arguments[0].clone());
                    continue;
                }
                _ => return None,
            }
        }
        None
    }

    fn method_identity(method: &MethodKey) -> String {
        format!(
            "{}::{}<{}>",
            Self::key_identity(&method.declaring_type),
            method,
            method
                .arguments()
                .iter()
                .map(Self::key_identity)
                .collect::<Vec<_>>()
                .join(",")
        )
    }

    /// <summary>
    /// 类型 usage 说的实例写在它的类型格里（metadata.type:…List`1 的 ref List&lt;int&gt;）。只认格里就是这个句柄自己的类型（全名对得上）：
    /// 局部定型的趟会把别的类型写到表达式上，那不是句柄的身份。方法 usage 的实例在 UsageMethod 上，不看类型格。
    /// </summary>
    fn own_instance(name: &str, ty: &TypeConstraint) -> String {
        let key: Option<&TypeKey> = match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key),
            _ => None,
        };
        match key {
            Some(key)
                if key.is_constructed() && name.ends_with(&format!(":{}", key.full_name())) =>
            {
                Self::key_identity(key)
            }
            _ => String::new(),
        }
    }

    fn key_identity(key: &TypeKey) -> String {
        if key.arguments().is_empty() {
            key.to_string()
        } else {
            format!(
                "{}<{}>",
                key,
                key.arguments()
                    .iter()
                    .map(Self::key_identity)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
    }

    /// <summary>
    /// 要复制的那一段：直线段（汇合块到 helper 所在块），再往下——接口派发到第一次间接调用所在的块（含），别的到读了段内结果的那几块。
    /// 段里不重复经过同一块、语句不超过上限；段内的边只有顺着往下那一条（每块在段里的后继只能是下一块，最后一块不跳回段里）。
    /// </summary>
    fn region(
        line: &[SemanticBlock],
        slow_block: &SemanticBlock,
        helper_index: usize,
        is_interface: bool,
        blocks: &IndexMap<i32, SemanticBlock>,
        landing_pads: &IndexSet<i32>,
    ) -> Option<Vec<SemanticBlock>> {
        let below = if is_interface {
            Self::chain(slow_block, helper_index, blocks, landing_pads)?
        } else {
            Self::data_chain(line, slow_block, blocks, landing_pads)
        };

        let mut region: Vec<SemanticBlock> = line.to_vec();
        region.extend(below.iter().skip(1).cloned());
        let ids: HashSet<i32> = region.iter().map(|block| block.id).collect();
        if ids.len() != region.len()
            || region
                .iter()
                .map(|block| block.statements.len())
                .sum::<usize>()
                > MAX_REGION_STATEMENTS
        {
            return None;
        }

        for (index, block) in region.iter().enumerate() {
            for successor in SemanticReachability::successors(block) {
                if ids.contains(&successor)
                    && (index + 1 >= region.len() || successor != region[index + 1].id)
                {
                    return None;
                }
            }
        }

        Some(region)
    }

    /// 从慢路径块沿无条件跳转走到第一次间接调用所在的块（含）；中途没有落地点、不回到已走过的块。
    fn chain(
        start: &SemanticBlock,
        helper_index: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        landing_pads: &IndexSet<i32>,
    ) -> Option<Vec<SemanticBlock>> {
        let mut chain: Vec<SemanticBlock> = Vec::new();
        let mut current: SemanticBlock = start.clone();
        let mut statements: usize = 0;
        while statements <= MAX_REGION_STATEMENTS {
            if chain.iter().any(|block| block.id == current.id)
                || (current.id != start.id && landing_pads.contains(&current.id))
            {
                return None;
            }
            chain.push(current.clone());
            statements += current.statements.len();
            let from = if current.id == start.id {
                (helper_index + 1).min(current.statements.len())
            } else {
                0
            };
            if current.statements[from..]
                .iter()
                .any(Self::is_indirect_call)
            {
                return Some(chain);
            }
            let Some(SemanticStatementKind::Branch { target_block: next }) =
                current.statements.last().map(|last| &last.kind)
            else {
                return None;
            };
            let following = blocks.get(next)?;
            current = following.clone();
        }
        None
    }

    /// <summary>
    /// helper 所在块往下沿无条件跳转，经过只是跳转的块、或读了段内定义的局部的块（拆箱之后的读值）；碰到别的就停。末尾只是跳转的块不要。
    /// </summary>
    fn data_chain(
        line: &[SemanticBlock],
        start: &SemanticBlock,
        blocks: &IndexMap<i32, SemanticBlock>,
        landing_pads: &IndexSet<i32>,
    ) -> Vec<SemanticBlock> {
        let mut defined: HashSet<i32> = HashSet::new();
        for statement in line.iter().flat_map(|block| block.statements.iter()) {
            if let Some(target_id) = Self::target_id(statement) {
                defined.insert(target_id);
            }
        }
        let mut chain: Vec<SemanticBlock> = vec![start.clone()];
        let mut statements: usize = line.iter().map(|block| block.statements.len()).sum();
        let mut current: SemanticBlock = start.clone();
        while let Some(SemanticStatementKind::Branch { target_block: next }) =
            current.statements.last().map(|last| &last.kind)
            && let Some(following) = blocks.get(next)
            && !landing_pads.contains(&following.id)
            && line.iter().all(|block| block.id != following.id)
            && chain.iter().all(|block| block.id != following.id)
            && statements + following.statements.len() <= MAX_REGION_STATEMENTS
            && (Self::is_only_branch(&following.statements)
                || following.statements.iter().any(|statement| {
                    Self::reads(statement, Self::target_node(statement))
                        .iter()
                        .any(|id| defined.contains(id))
                }))
        {
            chain.push(following.clone());
            statements += following.statements.len();
            for statement in following.statements.iter() {
                if let Some(target_id) = Self::target_id(statement) {
                    defined.insert(target_id);
                }
            }
            current = following.clone();
        }

        while chain.len() > 1 && Self::is_only_branch(&chain[chain.len() - 1].statements) {
            chain.pop();
        }
        chain
    }

    fn is_only_branch(statements: &[SemanticStatement]) -> bool {
        statements.len() == 1 && matches!(statements[0].kind, SemanticStatementKind::Branch { .. })
    }

    /// 按汇合块的每个前驱各复制一份这一段，前驱改跳到自己那一份；根局部在这一份里的唯一值代进去（它与段里拷自它的局部、被重新赋值之前的读）。
    fn duplicate(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
        region: &[SemanticBlock],
        entries: &[i32],
        root: i32,
        fixed_values: &[Option<Arc<SemanticExpression>>],
    ) -> SemanticMethod {
        let internals = Self::internal_locals(method, region);
        let mut internals_sorted: Vec<i32> = internals.into_iter().collect();
        internals_sorted.sort_unstable();
        internals_sorted.dedup();
        let mut next_block: i32 = blocks.keys().max().copied().unwrap_or(0) + 1;
        let mut next_local: i32 = {
            let mut max_seen: Option<i32> = None;
            for block in &method.blocks {
                for statement in block.statements.iter() {
                    for root_expr in SemanticExpressionWalk::roots(statement) {
                        for node in SemanticExpressionWalk::all(Some(&root_expr)) {
                            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                                max_seen = Some(max_seen.map_or(*id, |best| best.max(*id)));
                            }
                        }
                    }
                }
            }
            max_seen.unwrap_or(0) + 1
        };
        let head = region[0].id;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut added: Vec<SemanticBlock> = Vec::new();
        for (entry_index, entry) in entries.iter().enumerate() {
            let fixed_value: Option<Arc<SemanticExpression>> =
                fixed_values.get(entry_index).cloned().flatten();
            // 这一份里装着根局部那个值的局部：根本身，以及段里拷自它们的（拷贝链上的 x0 = x8）。被赋别的值之后就不再是。
            let mut aliases: HashSet<i32> = HashSet::new();
            if fixed_value.is_some() {
                aliases.insert(root);
            }
            let mut block_ids: IndexMap<i32, i32> = IndexMap::new();
            for block in region {
                block_ids.insert(block.id, next_block);
                next_block += 1;
            }
            let mut locals: IndexMap<i32, i32> = IndexMap::new();
            for id in &internals_sorted {
                locals.insert(*id, next_local);
                next_local += 1;
            }

            for block in region {
                let mut statements: Vec<SemanticStatement> =
                    Vec::with_capacity(block.statements.len());
                for statement in block.statements.iter() {
                    let mapped: SemanticStatement = if !aliases.is_empty() {
                        let fixed = fixed_value.clone().unwrap();
                        SemanticExpressionMap::map_reads_without_written(
                            statement,
                            &|expression: Arc<SemanticExpression>| match &expression.kind {
                                SemanticExpressionKind::Local { id, .. }
                                    if aliases.contains(id) =>
                                {
                                    fixed.clone()
                                }
                                _ => expression,
                            },
                        )
                    } else {
                        statement.clone()
                    };
                    if let Some(assigned) = Self::target_id(statement) {
                        let copied_from_alias = matches!(&statement.kind, SemanticStatementKind::Assign { value, .. } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if aliases.contains(id)));
                        if copied_from_alias {
                            aliases.insert(assigned);
                        } else {
                            aliases.remove(&assigned);
                        }
                    }

                    let renamed =
                        SemanticExpressionMap::map_statement(&mapped, &|expression: Arc<
                            SemanticExpression,
                        >| {
                            match &expression.kind {
                                SemanticExpressionKind::Local {
                                    id,
                                    preferred_name,
                                    ssa_identity,
                                } if locals.contains_key(id) => Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Local {
                                        id: locals[id],
                                        preferred_name: preferred_name.clone(),
                                        ssa_identity: *ssa_identity,
                                    },
                                    ty: expression.ty.clone(),
                                    evidence: expression.evidence.clone(),
                                }),
                                _ => expression,
                            }
                        });
                    statements.push(Self::retarget(&renamed, &block_ids));
                }

                added.push(SemanticBlock::with_exception_successors(
                    block_ids[&block.id],
                    statements,
                    block.exception_successors.clone(),
                ));
            }

            let source: SemanticBlock = rewritten
                .get(entry)
                .cloned()
                .unwrap_or_else(|| blocks[entry].clone());
            let mut source_statements: Vec<SemanticStatement> = source.statements.to_vec();
            if let Some(last_index) = source_statements.len().checked_sub(1) {
                let head_mapping: IndexMap<i32, i32> = IndexMap::from([(head, block_ids[&head])]);
                let retargeted =
                    Self::retarget(&source_statements[last_index].clone(), &head_mapping);
                source_statements[last_index] = retargeted;
            }
            rewritten.insert(
                *entry,
                SemanticBlock::with_exception_successors(
                    source.id,
                    source_statements,
                    source.exception_successors.clone(),
                ),
            );
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            result.add_block(
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone()),
            );
        }
        for block in added {
            result.add_block(block);
        }
        result.diagnostics.extend_from(&method.diagnostics);
        result
    }

    /// 段里定义、只在段里读、段里每次读之前（按段内先后）已经赋过的局部：各份换新号，段外看不见。
    fn internal_locals(method: &SemanticMethod, region: &[SemanticBlock]) -> HashSet<i32> {
        let ids: HashSet<i32> = region.iter().map(|block| block.id).collect();
        let mut defined: HashSet<i32> = HashSet::new();
        let mut excluded: HashSet<i32> = HashSet::new();
        for statement in region.iter().flat_map(|block| block.statements.iter()) {
            let target_node = Self::target_node(statement);
            for id in Self::reads(statement, target_node) {
                if !defined.contains(&id) {
                    excluded.insert(id);
                }
            }
            if let Some(target_id) = Self::target_id(statement) {
                defined.insert(target_id);
            }
        }

        for statement in method
            .blocks
            .iter()
            .filter(|block| !ids.contains(&block.id))
            .flat_map(|block| block.statements.iter())
        {
            for id in Self::reads(statement, Self::target_node(statement)) {
                excluded.insert(id);
            }
        }

        defined.retain(|id| !excluded.contains(id));
        defined
    }

    fn target_node(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => {
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    Some(target.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn target_id(statement: &SemanticStatement) -> Option<i32> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            },
            _ => None,
        }
    }

    fn reads(statement: &SemanticStatement, target: Option<Arc<SemanticExpression>>) -> Vec<i32> {
        let mut result: Vec<i32> = Vec::new();
        for root in SemanticExpressionWalk::roots(statement) {
            for node in SemanticExpressionWalk::all(Some(&root)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && !target
                        .as_ref()
                        .is_some_and(|target_node| Arc::ptr_eq(&node, target_node))
                {
                    result.push(*id);
                }
            }
        }
        result
    }

    fn single_definitions(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                values.insert(*id, value.clone());
            }
        }
        values
            .into_iter()
            .filter(|(id, _)| counts.get(id).copied() == Some(1))
            .collect()
    }

    fn is_indirect_call(statement: &SemanticStatement) -> bool {
        for root in SemanticExpressionWalk::roots(statement) {
            for node in SemanticExpressionWalk::all(Some(&root)) {
                if matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "call.indirect")
                {
                    return true;
                }
            }
        }
        false
    }

    fn retarget(
        statement: &SemanticStatement,
        block_ids: &IndexMap<i32, i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Branch { target_block }
                if block_ids.contains_key(target_block) =>
            {
                SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: block_ids[target_block],
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: block_ids.get(true_block).copied().unwrap_or(*true_block),
                    false_block: block_ids.get(false_block).copied().unwrap_or(*false_block),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }
}
