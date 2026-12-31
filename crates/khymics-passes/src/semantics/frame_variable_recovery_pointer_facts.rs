//! Port of `Khymics.Decompiler/Semantics/FrameVariableRecovery.PointerFacts.cs` (724 lines).
//!
//! `FrameAddressResolver` 的指针事实不动点：`PointerFact`、`SolvePointers`/`Evaluate`/
//! `CellWrites` 与嵌套的 `AddressFlow`（只当地址用的局部/格判定）。
//!
//! NOTE(port): `AddressFlow.Value` 里 C# 对 `RuntimeIntrinsic.Operation == Box` 的一臂
//! 在 Rust 无对应字段（core 的 RuntimeIntrinsic 未携带 Operation），该臂略去、落到
//! 默认子表达式遍历（保守方向：box 操作数按真值用处处理）。
//! `_addressLoads` 按读节点 Arc 分配地址为键（C# 引用相等字典）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind,
};

use super::address_form::AddressForm;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::frame_variable_recovery::{FrameAddressResolver, FrameVariableRecovery};
use super::method_info_call_folding::MethodInfoCallFolding;
use super::semantic_constants::SemanticConstants;

/// 一颗指针值可能指的帧位移、可能是 NULL；`unknown` 时说不清。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerFact {
    pub offsets: IndexSet<i64>,
    pub may_be_null: bool,
    pub unknown: bool,
}

const MAXIMUM_POINTEES: usize = 8;

impl PointerFact {
    pub fn varying() -> Self {
        Self {
            offsets: IndexSet::new(),
            may_be_null: false,
            unknown: true,
        }
    }

    pub fn null() -> Self {
        Self {
            offsets: IndexSet::new(),
            may_be_null: true,
            unknown: false,
        }
    }

    pub fn at(offset: i64) -> Self {
        Self {
            offsets: IndexSet::from([offset]),
            may_be_null: false,
            unknown: false,
        }
    }

    pub fn join(&self, other: &PointerFact) -> PointerFact {
        if self.unknown || other.unknown {
            return Self::varying();
        }
        let offsets: IndexSet<i64> = self.offsets.union(&other.offsets).copied().collect();
        if offsets.len() > MAXIMUM_POINTEES {
            Self::varying()
        } else {
            PointerFact {
                offsets,
                may_be_null: self.may_be_null || other.may_be_null,
                unknown: false,
            }
        }
    }

    pub fn shift(&self, delta: i64) -> PointerFact {
        if self.unknown || self.may_be_null {
            return Self::varying();
        }
        PointerFact {
            offsets: self.offsets.iter().map(|o| o + delta).collect(),
            may_be_null: false,
            unknown: false,
        }
    }

    /// NULL 不指向任何一格：只当地址用的值里，那一路到不了用处。
    pub fn without_null(&self) -> PointerFact {
        PointerFact {
            offsets: self.offsets.clone(),
            may_be_null: false,
            unknown: self.unknown,
        }
    }

    pub fn same_as(&self, other: &PointerFact) -> bool {
        self.unknown == other.unknown
            && self.may_be_null == other.may_be_null
            && self.offsets == other.offsets
    }
}

type AssignedMap = HashMap<i32, Vec<Arc<SemanticExpression>>>;
type CellWritesMap = HashMap<i64, Vec<Option<Arc<SemanticExpression>>>>;

impl FrameAddressResolver {
    /// 帧地址经多次赋值的局部、select、溢出格转手时，它可能指哪几格：
    /// 乐观的不动点（局部与格一起解，没定下来的路不算）。
    /// C# `SolvePointers` (FrameVariableRecovery.PointerFacts.cs:58)。
    pub(crate) fn solve_pointers(&mut self, method: &SemanticMethod, counts: &HashMap<i32, i32>) {
        let mut assigned: AssignedMap = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && counts.get(id).copied().unwrap_or(0) > 1
            {
                assigned.entry(*id).or_default().push(value.clone());
            }
        }

        let cell_writes = self.cell_writes(method);
        let flow = AddressFlow::collect(method, self);
        let mut state: HashMap<i32, PointerFact> = HashMap::new();
        let mut cells: HashMap<i64, PointerFact> = HashMap::new();
        let mut singles: HashMap<i32, Option<PointerFact>> = HashMap::new();
        let mut changed = true;
        let mut round = 0;
        while changed && round < 64 {
            round += 1;
            changed = false;
            singles.clear();
            for (id, values) in &assigned {
                let Some(mut fact) = Self::join_all(
                    values,
                    &state,
                    &cells,
                    &assigned,
                    &cell_writes,
                    &mut singles,
                    self,
                ) else {
                    continue;
                };
                if flow.address_only_local(*id) {
                    fact = fact.without_null();
                }
                match state.get(id) {
                    None => {
                        state.insert(*id, fact);
                        changed = true;
                    }
                    Some(previous) if !previous.same_as(&fact) => {
                        let joined = previous.join(&fact);
                        state.insert(*id, joined);
                        changed = true;
                    }
                    _ => {}
                }
            }

            for (cell, writes) in &cell_writes {
                let mut joined: Option<PointerFact> = None;
                for value in writes {
                    let fact = match value {
                        None => Some(PointerFact::varying()),
                        Some(expr) => Self::evaluate(
                            expr,
                            &state,
                            &cells,
                            &assigned,
                            &cell_writes,
                            &mut singles,
                            &mut HashSet::new(),
                            self,
                        ),
                    };
                    if let Some(known) = fact {
                        joined = Some(match joined {
                            Some(sofar) => sofar.join(&known),
                            None => known,
                        });
                    }
                }
                let Some(mut result) = joined else {
                    continue;
                };
                if flow.address_only_cell(*cell) {
                    result = result.without_null();
                }
                match cells.get(cell) {
                    None => {
                        cells.insert(*cell, result);
                        changed = true;
                    }
                    Some(previous) if !previous.same_as(&result) => {
                        let joined = previous.join(&result);
                        cells.insert(*cell, joined);
                        changed = true;
                    }
                    _ => {}
                }
            }
        }

        if changed {
            // 没收敛（病态输入）：什么都不记。
            return;
        }

        for (id, fact) in &state {
            if !fact.unknown && !fact.may_be_null && fact.offsets.len() == 1 {
                self.agreeing.insert(*id, fact.offsets[0]);
            } else if !fact.unknown && !fact.may_be_null && fact.offsets.len() > 1 {
                self.phis
                    .insert(*id, fact.offsets.iter().copied().collect());
            }
        }
        for (cell, fact) in &cells {
            if !fact.unknown && !fact.may_be_null && fact.offsets.len() == 1 {
                self.solved_cells.insert(*cell, fact.offsets[0]);
            }
        }
    }

    fn join_all(
        values: &[Arc<SemanticExpression>],
        state: &HashMap<i32, PointerFact>,
        cells: &HashMap<i64, PointerFact>,
        assigned: &AssignedMap,
        cell_writes: &CellWritesMap,
        singles: &mut HashMap<i32, Option<PointerFact>>,
        resolver: &Self,
    ) -> Option<PointerFact> {
        let mut joined: Option<PointerFact> = None;
        for value in values {
            if let Some(fact) = Self::evaluate(
                value,
                state,
                cells,
                assigned,
                cell_writes,
                singles,
                &mut HashSet::new(),
                resolver,
            ) {
                joined = Some(match joined {
                    Some(sofar) => sofar.join(&fact),
                    None => fact,
                });
            }
        }
        joined
    }

    /// 按当前的解求一颗表达式指哪；None 表示还没定下来。
    /// C# `Evaluate` (FrameVariableRecovery.PointerFacts.cs:176)。
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        expression: &Arc<SemanticExpression>,
        state: &HashMap<i32, PointerFact>,
        cells: &HashMap<i64, PointerFact>,
        assigned: &AssignedMap,
        cell_writes: &CellWritesMap,
        singles: &mut HashMap<i32, Option<PointerFact>>,
        visiting: &mut HashSet<i32>,
        resolver: &Self,
    ) -> Option<PointerFact> {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
                if SemanticConstants::try_int64(expression) == Some(0) =>
            {
                Some(PointerFact::null())
            }
            SemanticExpressionKind::Local { id, .. } if assigned.contains_key(id) => {
                state.get(id).cloned()
            }
            SemanticExpressionKind::Local { id, .. }
                if resolver.definitions.contains_key(id)
                    && !resolver.slot_roots.borrow().contains(id) =>
            {
                if let Some(cached) = singles.get(id) {
                    return cached.clone();
                }
                if !visiting.insert(*id) {
                    return None;
                }
                let definition = resolver.definitions[id].clone();
                let resolved = Self::evaluate(
                    &definition,
                    state,
                    cells,
                    assigned,
                    cell_writes,
                    singles,
                    visiting,
                    resolver,
                );
                visiting.remove(id);
                singles.insert(*id, resolved.clone());
                resolved
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "cast"
                    | "sign_extend"
                    | "zero_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
            ) =>
            {
                Self::evaluate(
                    operand,
                    state,
                    cells,
                    assigned,
                    cell_writes,
                    singles,
                    visiting,
                    resolver,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                let left = Self::evaluate(
                    &Arc::new(arguments[1].clone()),
                    state,
                    cells,
                    assigned,
                    cell_writes,
                    singles,
                    visiting,
                    resolver,
                );
                let right = Self::evaluate(
                    &Arc::new(arguments[2].clone()),
                    state,
                    cells,
                    assigned,
                    cell_writes,
                    singles,
                    visiting,
                    resolver,
                );
                match (left, right) {
                    (Some(a), Some(b)) => Some(a.join(&b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(addend) = SemanticConstants::try_int64(right) {
                    return Self::evaluate(
                        left,
                        state,
                        cells,
                        assigned,
                        cell_writes,
                        singles,
                        visiting,
                        resolver,
                    )
                    .map(|fact| fact.shift(addend));
                }
                if let Some(addend) = SemanticConstants::try_int64(left) {
                    return Self::evaluate(
                        right,
                        state,
                        cells,
                        assigned,
                        cell_writes,
                        singles,
                        visiting,
                        resolver,
                    )
                    .map(|fact| fact.shift(addend));
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub") => {
                let subtrahend = SemanticConstants::try_int64(right)?;
                if FramePointerAddressFolding::is_lost_stack_allocation(expression) {
                    return None;
                }
                Self::evaluate(
                    left,
                    state,
                    cells,
                    assigned,
                    cell_writes,
                    singles,
                    visiting,
                    resolver,
                )
                .map(|fact| fact.shift(-subtrahend))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && (*access_width == 0 || *access_width == 8)
                && resolver
                    .address_loads
                    .contains_key(&(Arc::as_ptr(expression) as usize)) =>
            {
                Some(PointerFact::at(
                    resolver.address_loads[&(Arc::as_ptr(expression) as usize)],
                ))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && (arguments.len() == 1 || arguments.len() == 2)
                && (*access_width == 0
                    || *access_width == 8
                    || (name.as_ref() == "load.compound" && *access_width == 16)) =>
            {
                let mut shift: i64 = 0;
                if arguments.len() == 2 {
                    match SemanticConstants::try_int64(&arguments[1]) {
                        Some(d) => shift = d,
                        None => return Some(PointerFact::varying()),
                    }
                }
                let address = Self::evaluate(
                    &Arc::new(arguments[0].clone()),
                    state,
                    cells,
                    assigned,
                    cell_writes,
                    singles,
                    visiting,
                    resolver,
                )?;
                if address.unknown || address.may_be_null || address.offsets.len() != 1 {
                    return Some(PointerFact::varying());
                }
                let cell = address.offsets[0] + shift;
                if cell_writes.contains_key(&cell) {
                    return cells.get(&cell).cloned();
                }
                match resolver.try_address_cell(expression, name, arguments, 0) {
                    Some(pointee) => Some(PointerFact::at(pointee)),
                    None => Some(PointerFact::varying()),
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => {
                let lane_index = SemanticConstants::try_int64(&arguments[1])?;
                if lane_index != 0 && lane_index != 1 {
                    return None;
                }
                let whole_owned: SemanticExpression;
                let whole: &SemanticExpression = match &arguments[0].kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        match resolver.definitions.get(id) {
                            Some(definition) => {
                                whole_owned = (**definition).clone();
                                &whole_owned
                            }
                            None => &arguments[0],
                        }
                    }
                    _ => &arguments[0],
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name: pair_name,
                    arguments: pair_args,
                    ..
                } = &whole.kind
                else {
                    return Some(PointerFact::varying());
                };
                if !matches!(pair_name.as_ref(), "load.unknown" | "load.compound") {
                    return Some(PointerFact::varying());
                }
                let mut shift = lane_index * 8;
                if pair_args.len() == 2 {
                    match SemanticConstants::try_int64(&pair_args[1]) {
                        Some(disp) => shift += disp,
                        None => return Some(PointerFact::varying()),
                    }
                }
                let address = Self::evaluate(
                    &Arc::new(pair_args[0].clone()),
                    state,
                    cells,
                    assigned,
                    cell_writes,
                    singles,
                    visiting,
                    resolver,
                )?;
                if address.unknown || address.may_be_null || address.offsets.len() != 1 {
                    return Some(PointerFact::varying());
                }
                let cell = address.offsets[0] + shift;
                if cell_writes.contains_key(&cell) {
                    return cells.get(&cell).cloned();
                }
                let whole_arc = Arc::new(whole.clone());
                match resolver.try_address_cell(&whole_arc, pair_name, pair_args, lane_index * 8) {
                    Some(pointee) => Some(PointerFact::at(pointee)),
                    None => Some(PointerFact::varying()),
                }
            }
            _ => match resolver.try_offset(expression) {
                Some(offset) => Some(PointerFact::at(offset)),
                None => Some(PointerFact::varying()),
            },
        }
    }

    /// 帧上每一格（8 字节、按帧位移）的写。C# `CellWrites` (:310)。
    fn cell_writes(&self, method: &SemanticMethod) -> CellWritesMap {
        let mut writes: CellWritesMap = HashMap::new();
        let mut unclear: Vec<(i64, i64)> = Vec::new();
        let mut poison_all_cells = false;
        let definitions: IndexMap<i32, Arc<SemanticExpression>> = self
            .definitions
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(target.kind, SemanticExpressionKind::Dereference { .. })
            {
                poison_all_cells = true;
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && matches!(
                        name.as_ref(),
                        "call.memcpy"
                            | "memcpy"
                            | "call.memmove"
                            | "memmove"
                            | "call.memset"
                            | "memset"
                    )
                    && !arguments.is_empty()
                {
                    let args = MethodInfoCallFolding::without_compiler_hidden_method_info_list(
                        arguments.clone(),
                    );
                    let has_dst = !args.is_empty();
                    if has_dst && let Some(dst_start) = self.try_offset(&args[0]) {
                        let dst_end = if args.len() >= 3
                            && SemanticConstants::try_int64(&args[2]).is_some_and(|len| len > 0)
                        {
                            dst_start.wrapping_add(SemanticConstants::try_int64(&args[2]).unwrap())
                        } else {
                            i64::MAX
                        };
                        unclear.push((dst_start, dst_end));
                    } else if has_dst
                        && AddressForm::of(&Arc::new(args[0].clone()), &definitions)
                            .terms
                            .contains_key(AddressForm::FRAME_ATOM)
                    {
                        poison_all_cells = true;
                    }
                }
            }

            let SemanticStatementKind::StoreIntrinsic {
                access_width,
                arguments,
                ..
            } = &statement.kind
            else {
                continue;
            };
            match FrameVariableRecovery::try_store_access(statement, self) {
                Some((offset, values)) if !values.is_empty() => {
                    let lane = if *access_width > 0 && *access_width % values.len() as i32 == 0 {
                        *access_width / values.len() as i32
                    } else {
                        8
                    };
                    for (index, value) in values.iter().enumerate() {
                        let start = offset + index as i64 * lane as i64;
                        if lane == 8 {
                            writes
                                .entry(start)
                                .or_default()
                                .push(Some(Arc::new(value.clone())));
                        } else {
                            unclear.push((start, start + lane as i64));
                        }
                    }
                }
                _ => {
                    if arguments.len() >= 2 {
                        let has_disp = arguments.len() >= 3
                            && SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                                .is_some();
                        let addr = if has_disp {
                            &arguments[arguments.len() - 2]
                        } else {
                            &arguments[arguments.len() - 1]
                        };
                        if AddressForm::of(&Arc::new(addr.clone()), &definitions)
                            .terms
                            .contains_key(AddressForm::FRAME_ATOM)
                        {
                            poison_all_cells = true;
                        }
                    }
                }
            }
        }

        let cells: Vec<i64> = writes.keys().copied().collect();
        for cell in &cells {
            let poisoned = poison_all_cells
                || unclear
                    .iter()
                    .any(|range| range.0 < cell + 8 && *cell < range.1)
                || cells
                    .iter()
                    .any(|other| other != cell && *other < cell + 8 && *cell < other + 8);
            if poisoned {
                writes.entry(*cell).or_default().push(None);
            }
        }
        writes
    }
}

/// 哪些局部 / 帧格「只当地址用」。C# `AddressFlow` (FrameVariableRecovery.PointerFacts.cs:404)。
pub struct AddressFlow {
    value_locals: HashSet<i32>,
    value_cells: HashSet<i64>,
}

impl AddressFlow {
    pub fn address_only_local(&self, id: i32) -> bool {
        !self.value_locals.contains(&id)
    }

    pub fn address_only_cell(&self, cell: i64) -> bool {
        !self.value_cells.contains(&cell)
    }

    pub fn collect(method: &SemanticMethod, resolver: &FrameAddressResolver) -> Self {
        let mut flow = AddressFlow {
            value_locals: HashSet::new(),
            value_cells: HashSet::new(),
        };
        // 局部 s 的值流进局部 t / 帧格：t 有真值用处，s 也有。
        let mut into_local: HashMap<i32, HashSet<i32>> = HashMap::new();
        let mut into_cell: HashMap<i64, HashSet<i32>> = HashMap::new();
        // 读帧格 c 的值流进局部 t。
        let mut cell_into_local: HashMap<i32, HashSet<i64>> = HashMap::new();

        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    flow.flow_into(value, *id, &mut into_local, &mut cell_into_local, resolver);
                }
                SemanticStatementKind::StoreIntrinsic {
                    access_width,
                    arguments,
                    ..
                } if FrameVariableRecovery::try_store_access(statement, resolver)
                    .is_some_and(|(_, values)| !values.is_empty()) =>
                {
                    let (offset, values) =
                        FrameVariableRecovery::try_store_access(statement, resolver).unwrap();
                    let lane = if *access_width > 0 && *access_width % values.len() as i32 == 0 {
                        *access_width / values.len() as i32
                    } else {
                        8
                    };
                    for (index, value) in values.iter().enumerate() {
                        if lane == 8
                            && let SemanticExpressionKind::Local { id, .. } = &value.kind
                        {
                            into_cell
                                .entry(offset + index as i64 * 8)
                                .or_default()
                                .insert(*id);
                        } else {
                            flow.value(value, resolver);
                        }
                    }
                    for address in &arguments[values.len()..] {
                        flow.address(address, resolver);
                    }
                }
                // 尚未解出帧偏移的访存写：地址操作数只当地址用。
                SemanticStatementKind::StoreIntrinsic { arguments, .. } if arguments.len() >= 2 => {
                    let has_disp = arguments.len() >= 3
                        && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some();
                    let addr_index = if has_disp {
                        arguments.len() - 2
                    } else {
                        arguments.len() - 1
                    };
                    for argument in &arguments[..addr_index] {
                        flow.value(argument, resolver);
                    }
                    flow.address(&arguments[addr_index], resolver);
                    if has_disp {
                        flow.value(&arguments[arguments.len() - 1], resolver);
                    }
                }
                _ => {
                    for root in SemanticExpressionWalk::roots(statement) {
                        flow.value(&root, resolver);
                    }
                }
            }
        }

        // 往回传：真值用处顺着「流进」边传给来源。
        let mut pending: Vec<i32> = flow.value_locals.iter().copied().collect();
        let mut cell_pending: Vec<i64> = flow.value_cells.iter().copied().collect();
        while !pending.is_empty() || !cell_pending.is_empty() {
            while let Some(local) = pending.pop() {
                if let Some(sources) = into_local.get(&local).cloned() {
                    for source in sources {
                        if flow.value_locals.insert(source) {
                            pending.push(source);
                        }
                    }
                }
                if let Some(cells) = cell_into_local.get(&local).cloned() {
                    for cell in cells {
                        if flow.value_cells.insert(cell) {
                            cell_pending.push(cell);
                        }
                    }
                }
            }
            while let Some(cell) = cell_pending.pop() {
                if let Some(sources) = into_cell.get(&cell).cloned() {
                    for source in sources {
                        if flow.value_locals.insert(source) {
                            pending.push(source);
                        }
                    }
                }
            }
        }

        flow
    }

    fn flow_into(
        &mut self,
        value: &SemanticExpression,
        target: i32,
        into_local: &mut HashMap<i32, HashSet<i32>>,
        cell_into_local: &mut HashMap<i32, HashSet<i64>>,
        resolver: &FrameAddressResolver,
    ) {
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } => {
                into_local.entry(target).or_default().insert(*id);
            }
            SemanticExpressionKind::Constant { .. } => {}
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "cast"
                    | "sign_extend"
                    | "zero_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
            ) =>
            {
                self.flow_into(operand, target, into_local, cell_into_local, resolver);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                self.value(&arguments[0], resolver);
                self.flow_into(&arguments[1], target, into_local, cell_into_local, resolver);
                self.flow_into(&arguments[2], target, into_local, cell_into_local, resolver);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub")
                && SemanticConstants::try_int64(right).is_some() =>
            {
                self.flow_into(left, target, into_local, cell_into_local, resolver);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add")
                && SemanticConstants::try_int64(right).is_some() =>
            {
                self.flow_into(left, target, into_local, cell_into_local, resolver);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add")
                && SemanticConstants::try_int64(left).is_some() =>
            {
                self.flow_into(right, target, into_local, cell_into_local, resolver);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && (arguments.len() == 1
                    || (arguments.len() == 2
                        && SemanticConstants::try_int64(&arguments[1]).is_some()))
                && resolver.try_offset(&arguments[0]).is_some() =>
            {
                let basis = resolver.try_offset(&arguments[0]).unwrap();
                let shift = if arguments.len() == 2 {
                    SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                } else {
                    0
                };
                cell_into_local
                    .entry(target)
                    .or_default()
                    .insert(basis + shift);
                self.address(&arguments[0], resolver);
            }
            _ => self.value(value, resolver),
        }
    }

    /// 当地址用：局部本身不算真值用处；加减常量之后仍是地址。
    fn address(&mut self, expression: &SemanticExpression, resolver: &FrameAddressResolver) {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. } => {}
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                && SemanticConstants::try_int64(right).is_some() =>
            {
                self.address(left, resolver);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" && SemanticConstants::try_int64(left).is_some() => {
                self.address(right, resolver);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && (arguments.len() == 1
                    || (arguments.len() == 2
                        && SemanticConstants::try_int64(&arguments[1]).is_some())) =>
            {
                self.address(&arguments[0], resolver);
            }
            _ => self.value(expression, resolver),
        }
    }

    /// 真值用处：里面的局部都算有真值用处；访存地址、调用 this 与 ref 实参按地址看。
    fn value(&mut self, expression: &SemanticExpression, resolver: &FrameAddressResolver) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                self.value_locals.insert(*id);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && !arguments.is_empty() =>
            {
                if let Some(basis) = resolver.try_offset(&arguments[0])
                    && (arguments.len() == 1
                        || (arguments.len() == 2
                            && SemanticConstants::try_int64(&arguments[1]).is_some()))
                {
                    let shift = if arguments.len() == 2 {
                        SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
                    } else {
                        0
                    };
                    self.value_cells.insert(basis + shift);
                }
                self.address(&arguments[0], resolver);
                for argument in &arguments[1..] {
                    self.value(argument, resolver);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.memcpy" | "call.memmove")
                && arguments.len() >= 3 =>
            {
                self.address(&arguments[0], resolver);
                self.address(&arguments[1], resolver);
                self.value(&arguments[2], resolver);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "call.memset" && arguments.len() >= 3 => {
                self.address(&arguments[0], resolver);
                self.value(&arguments[1], resolver);
                self.value(&arguments[2], resolver);
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                if expression.runtime_operation()
                    == Some(super::runtime_operations::RuntimeOperation::Box)
                    && arguments.len() >= 2 =>
            {
                self.value(&arguments[0], resolver);
                self.address(&arguments[1], resolver);
            }
            SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                parameter_types,
                structure_return,
                ..
            } => {
                // Unsafe.IsNullRef / Unsafe.AreSame / MemoryMarshal 合法接收空引用，不能吸收 NULL 分支。
                let accepts_null_address = match method {
                    None => true,
                    Some(method) => {
                        let owner = &method.declaring_type;
                        (owner.namespace.as_ref() == "System.Runtime.CompilerServices"
                            && owner.name.as_ref() == "Unsafe")
                            || (owner.namespace.as_ref() == "System.Runtime.InteropServices"
                                && matches!(owner.name.as_ref(), "MemoryMarshal" | "Marshal"))
                    }
                };
                if let Some(receiver) = receiver {
                    if accepts_null_address
                        || matches!(
                            receiver.ty,
                            khymics_core::ir::TypeConstraint::NativePointer { .. }
                        )
                    {
                        self.value(receiver, resolver);
                    } else {
                        self.address(receiver, resolver);
                    }
                }
                for (index, argument) in arguments.iter().enumerate() {
                    let by_ref = !parameter_types.is_empty()
                        && index < parameter_types.len()
                        && matches!(
                            parameter_types[index],
                            khymics_core::ir::TypeConstraint::ManagedByRef { .. }
                        );
                    if !accepts_null_address && by_ref {
                        self.address(argument, resolver);
                    } else {
                        self.value(argument, resolver);
                    }
                }
                if let Some(buffer) = structure_return {
                    self.address(buffer, resolver);
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                for (index, argument) in arguments.iter().enumerate() {
                    let by_ref = !parameter_types.is_empty()
                        && index < parameter_types.len()
                        && matches!(
                            parameter_types[index],
                            khymics_core::ir::TypeConstraint::ManagedByRef { .. }
                        );
                    if by_ref {
                        self.address(argument, resolver);
                    } else {
                        self.value(argument, resolver);
                    }
                }
            }
            _ => {
                for child in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
                    .into_iter()
                    .skip(1)
                {
                    self.value(&child, resolver);
                }
            }
        }
    }
}
