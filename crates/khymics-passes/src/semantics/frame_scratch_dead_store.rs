//! Port of `Khymics.Decompiler/Semantics/FrameScratchDeadStore.cs` (668 lines).
//!
//! 帧暂存上的「宽访存死写」消除：待删写区段上没有别的帧访存、
//! 整个方法里没有逃逸的帧地址、删除跑到不动点。
//!
//! NOTE(port): C# 的引用相等（`ReferenceEquals` / `Consumed` 的 ReferenceEqualityComparer）
//! 在 Rust 里用「语句树内节点地址」表达：`all_nodes_refs` 直接在借用的语句树上收集
//! `&SemanticExpression` 指针，操作数与逃逸扫描遍历同一棵树，地址可比。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use super::evaluation_effects::EvaluationEffects;
use super::frame_addresses::FrameAddresses;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::stack_argument_binding::StackArgumentBinding;

/// 删掉了几条语句。C# `Outcome`。
#[derive(Debug)]
pub struct Outcome {
    pub method: SemanticMethod,
    pub removed: i32,
}

/// 单条宽访存的区段上界：`stp q, q` / `ldp q, q` = 32 字节。
const WIDE_WIDTH: i32 = 32;

#[derive(Clone)]
struct Access {
    is_store: bool,
    can_delete: bool,
    root: SemanticExpression,
    offset: i64,
    width: i32,
    start: i64,
}

struct Scope<'a> {
    site: (i32, usize),
    statement: &'a SemanticStatement,
    accesses: Vec<Access>,
    consumed: HashSet<*const SemanticExpression>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AddressShape {
    Absent,
    Constant,
    Variable,
}

pub struct FrameScratchDeadStore;

impl FrameScratchDeadStore {
    pub fn apply(method: SemanticMethod) -> Outcome {
        let mut method = method;
        let mut removed = 0;
        loop {
            let definitions = SemanticDefinitions::collect(&method);
            let plan = Self::plan(&method, &definitions);
            if plan.is_empty() {
                return Outcome { method, removed };
            }
            removed += plan.len() as i32;
            method = Self::rewrite(&method, &plan);
        }
    }

    fn plan(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, usize)> {
        let frame_address_sets = Self::collect_frame_address_sets(method, definitions);
        let mut scopes: Vec<Scope<'_>> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let Some(mut scope) = Self::describe(statement, definitions, &frame_address_sets)
                else {
                    return Vec::new();
                };
                scope.site = (block.id, index);
                scopes.push(scope);
            }
        }
        if scopes.is_empty() {
            return Vec::new();
        }

        // ① 每个帧区段都被哪些访存碰过。宽度按上界估，估大只少删。
        // 身份用 (scope 下标, access 下标) 表达，替代 C# 的对象引用相等。
        let touched: Vec<((usize, usize), Access)> = scopes
            .iter()
            .enumerate()
            .flat_map(|(si, scope)| {
                scope
                    .accesses
                    .iter()
                    .enumerate()
                    .map(move |(ai, access)| ((si, ai), access.clone()))
            })
            .collect();

        let outgoing_ranges = StackArgumentBinding::outgoing_reads(method, Some(definitions));

        let mut dead: HashSet<(i32, usize)> = HashSet::new();
        for (si, scope) in scopes.iter().enumerate() {
            if scope.accesses.is_empty() {
                continue;
            }
            let store_ids: Vec<usize> = scope
                .accesses
                .iter()
                .enumerate()
                .filter(|(_, a)| a.is_store)
                .map(|(ai, _)| ai)
                .collect();
            if !store_ids.is_empty()
                && store_ids.iter().all(|ai| {
                    let access = &scope.accesses[*ai];
                    access.can_delete
                        && !outgoing_ranges.iter().any(|range| {
                            access.start < range.1 && range.0 < access.start + access.width as i64
                        })
                        && !touched.iter().any(|(other_id, other)| {
                            *other_id != (si, *ai)
                                && (!other.is_store || !other.can_delete)
                                && Self::overlaps(access, other)
                        })
                })
            {
                dead.insert(scope.site);
            }
        }

        if dead.is_empty() {
            return Vec::new();
        }

        // ② 只为死写取值的读：`t = load(...)` 且所有引用 t 的语句都在要删的清单里。
        let mut uses: HashMap<i32, Vec<(i32, usize)>> = HashMap::new();
        let mut reads_frame: HashMap<(i32, usize), bool> = HashMap::new();
        for scope in &scopes {
            reads_frame.insert(
                scope.site,
                scope.accesses.iter().any(|access| !access.is_store),
            );
            for node in Self::all_nodes_refs_statement(scope.statement) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    uses.entry(*id).or_default().push(scope.site);
                }
            }
        }

        for scope in &scopes {
            if dead.contains(&scope.site) || !reads_frame.get(&scope.site).copied().unwrap_or(false)
            {
                continue;
            }
            let SemanticStatementKind::Assign { target, value } = &scope.statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };
            if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) {
                continue;
            }
            if EvaluationEffects::any_observable(value) {
                continue;
            }
            if let Some(referenced) = uses.get(target_id)
                && referenced
                    .iter()
                    .all(|site| *site == scope.site || dead.contains(site))
            {
                dead.insert(scope.site);
            }
        }

        let mut plan: Vec<(i32, usize)> = dead.into_iter().collect();
        plan.sort();
        if crate::cached_env!("IL2CPP_TRACE_FRAME") == Some("1") {
            eprintln!(
                "[framedse] {}::{} 删除 {} 条语句（帧暂存上的死宽写）",
                method.method.declaring_type.name,
                method.method.name,
                plan.len()
            );
        }
        plan
    }

    /// 两条区段有没有交叠。宽度都已按上界估大。
    fn overlaps(left: &Access, right: &Access) -> bool {
        left.start < right.start + right.width as i64
            && right.start < left.start + left.width as i64
    }

    fn rewrite(method: &SemanticMethod, plan: &[(i32, usize)]) -> SemanticMethod {
        let mut doomed: HashMap<i32, HashSet<usize>> = HashMap::new();
        for (block_id, index) in plan {
            doomed.entry(*block_id).or_default().insert(*index);
        }
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let Some(drop) = doomed.get(&block.id) else {
                result.add_block(block.clone());
                continue;
            };
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !drop.contains(index))
                .map(|(_, statement)| statement.clone())
                .collect();
            result.add_block(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }
        result.copy_metadata_from(method, true);
        result
    }

    /// 一条语句里的帧访存：登记区段、把地址操作数标成「已消费」，其余出现的帧地址算逃逸。
    /// 返回 None 表示这份方法不能做删除。
    fn describe<'a>(
        statement: &'a SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_address_sets: &HashMap<i32, Vec<i64>>,
    ) -> Option<Scope<'a>> {
        let mut scope = Scope {
            site: (0, 0),
            statement,
            accesses: Vec::new(),
            consumed: HashSet::new(),
        };

        // 局部定义不算逃逸：`num = sp - 688`、`num2 = num + 8` 及 phi 局部是算地址。
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
            && Self::try_frame_addresses(target, definitions, frame_address_sets).is_some()
        {
            return Some(scope);
        }

        let mut operands: Vec<&'a SemanticExpression> = Vec::new();

        // 语句级写：store.unknown / store.compound
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
            && Self::is_address_access(name)
        {
            let (shape, root_ptr, offset) = Self::address_shape_of(name, arguments);
            match shape {
                AddressShape::Variable => {
                    let root = root_ptr?;
                    if Self::try_frame_addresses(root, definitions, frame_address_sets).is_some() {
                        return None;
                    }
                }
                AddressShape::Constant => {
                    let root = root_ptr?;
                    operands.push(root);
                    scope.accesses.push(Access {
                        is_store: true,
                        can_delete: !Self::has_side_effect(statement),
                        root: (*root).clone(),
                        offset,
                        width: Self::width_of(*access_width),
                        start: 0,
                    });
                }
                AddressShape::Absent => {}
            }
        }

        // 表达式级访存：load.unknown / load.compound（lane 读的操作数是值，不是地址）。
        for node in Self::all_nodes_refs_statement(statement) {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &node.kind
            else {
                continue;
            };
            if !Self::is_address_access(name) {
                continue;
            }
            let (shape, root_ptr, offset) = Self::address_shape_of(name, arguments);
            match shape {
                AddressShape::Variable => {
                    let root = root_ptr?;
                    if Self::try_frame_addresses(root, definitions, frame_address_sets).is_some() {
                        return None;
                    }
                    continue;
                }
                AddressShape::Absent => continue,
                AddressShape::Constant => {}
            }
            let root = root_ptr?;
            operands.push(root);
            scope.accesses.push(Access {
                is_store: false,
                can_delete: false,
                root: (*root).clone(),
                offset,
                width: Self::width_of(*access_width),
                start: 0,
            });
        }

        Self::resolve(&mut scope, operands, definitions, frame_address_sets);

        // 逃逸扫描：除了已登记访存的地址操作数，别处都不许出现本帧地址。
        for node in Self::all_nodes_refs_statement(statement) {
            if scope
                .consumed
                .contains(&(node as *const SemanticExpression))
            {
                continue;
            }
            if let Some(addresses) =
                Self::try_frame_addresses(node, definitions, frame_address_sets)
            {
                if crate::cached_env!("IL2CPP_TRACE_FRAME") == Some("1") {
                    eprintln!(
                        "[framedse] 逃逸 @{}：{:?}（语句 {:?}）",
                        addresses.first().copied().unwrap_or(0),
                        node.kind,
                        statement.kind,
                    );
                }
                return None;
            }
        }

        Some(scope)
    }

    /// 把地址操作数算成绝对帧地址（多定义帧指针 phi 展开为其有限候选集）。
    fn resolve(
        scope: &mut Scope<'_>,
        operands: Vec<&SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_address_sets: &HashMap<i32, Vec<i64>>,
    ) {
        for operand in &operands {
            let mut nodes = Vec::new();
            Self::collect_nodes_refs(operand, &mut nodes);
            for node in nodes {
                scope.consumed.insert(node as *const SemanticExpression);
            }
        }

        let mut keep: Vec<Access> = Vec::new();
        for access in &scope.accesses {
            if let Some(addresses) =
                Self::try_frame_addresses(&access.root, definitions, frame_address_sets)
            {
                for address in addresses {
                    let mut expanded = access.clone();
                    expanded.start = address + access.offset;
                    keep.push(expanded);
                }
            }
        }
        scope.accesses = keep;
    }

    fn address_shape_of<'a>(
        name: &str,
        arguments: &'a [SemanticExpression],
    ) -> (AddressShape, Option<&'a SemanticExpression>, i64) {
        let mut displacement: Option<&SemanticExpression> = None;
        let root: &SemanticExpression;
        if name == "store.compound" {
            if arguments.len() == 4 {
                root = &arguments[2];
                displacement = Some(&arguments[3]);
            } else if arguments.len() == 3 {
                if SemanticConstants::try_int64(&arguments[2]).is_some() {
                    root = &arguments[1];
                    displacement = Some(&arguments[2]);
                } else {
                    root = &arguments[2];
                }
            } else {
                return (AddressShape::Absent, None, 0);
            }
        } else if matches!(name, "load.unknown" | "load.compound" | "store.unknown") {
            let base_index = if name.starts_with("store.") { 1 } else { 0 };
            if arguments.len() <= base_index || arguments.len() > base_index + 2 {
                return (AddressShape::Absent, None, 0);
            }
            root = &arguments[base_index];
            if arguments.len() == base_index + 2 {
                displacement = Some(&arguments[base_index + 1]);
            }
        } else {
            return (AddressShape::Absent, None, 0);
        }

        let Some(displacement_expr) = displacement else {
            return (AddressShape::Constant, Some(root), 0);
        };
        match SemanticConstants::try_int64(displacement_expr) {
            Some(offset) => (AddressShape::Constant, Some(root), offset),
            None => (AddressShape::Variable, Some(root), 0),
        }
    }

    fn is_address_access(name: &str) -> bool {
        matches!(
            name,
            "load.unknown" | "load.compound" | "store.unknown" | "store.compound"
        )
    }

    fn has_side_effect(statement: &SemanticStatement) -> bool {
        Self::all_nodes_refs_statement(statement)
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => !matches!(
                    name.as_ref(),
                    "load.unknown"
                        | "load.compound"
                        | "load.compound_part"
                        | "load.register_lane"
                        | "ptr.add"
                        | "ptr.subtract"
                        | "arm64.add"
                        | "arm64.sub"
                        | "Default"
                        | "Uninitialized"
                ),
                _ => false,
            })
    }

    fn width_of(access_width: i32) -> i32 {
        if access_width > WIDE_WIDTH {
            access_width
        } else {
            WIDE_WIDTH
        }
    }

    /// 为多定义帧指针局部做有限集合不动点求解（全部赋值右值都是常量本帧地址才入表）。
    fn collect_frame_address_sets(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashMap<i32, Vec<i64>> {
        let mut assigns_by_local: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigns_by_local.entry(*id).or_default().push(value.clone());
            }
        }

        let by_ref_locals: IndexSet<i32> = SemanticDefinitions::by_ref_arguments(method, None);
        let mut sets: HashMap<i32, Vec<i64>> = HashMap::new();
        for _round in 0..8 {
            let mut changed = false;
            for (id, values) in &assigns_by_local {
                if sets.contains_key(id) || by_ref_locals.contains(id) || values.is_empty() {
                    continue;
                }
                let mut combined: HashSet<i64> = HashSet::new();
                let mut all_frame = true;
                for value in values.iter() {
                    let Some(addrs) = Self::try_frame_addresses(value, definitions, &sets) else {
                        all_frame = false;
                        break;
                    };
                    for addr in addrs {
                        combined.insert(addr);
                        if combined.len() > 16 {
                            all_frame = false;
                            break;
                        }
                    }
                    if !all_frame {
                        break;
                    }
                }
                if all_frame && !combined.is_empty() {
                    let mut sorted: Vec<i64> = combined.into_iter().collect();
                    sorted.sort_unstable();
                    sets.insert(*id, sorted);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        sets
    }

    fn try_frame_addresses(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_address_sets: &HashMap<i32, Vec<i64>>,
    ) -> Option<Vec<i64>> {
        if let Some(single) = Self::try_frame_address(expression, definitions) {
            return Some(vec![single]);
        }
        let (root, offset) = FrameAddresses::try_flatten(expression, definitions, None, false);
        if let SemanticExpressionKind::Local { id, .. } = &root.kind
            && let Some(base_addresses) = frame_address_sets.get(id)
        {
            return Some(base_addresses.iter().map(|addr| addr + offset).collect());
        }
        None
    }

    /// 表达式是不是「本帧地址」。摊到丢失的入口 `sp` 开槽才算。
    fn try_frame_address(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let (root, offset) = FrameAddresses::try_flatten(expression, definitions, None, false);
        let base_offset = if let SemanticExpressionKind::Local { id, .. } = &root.kind {
            let defined = definitions.get(id)?;
            FramePointerAddressFolding::try_lost_stack_pointer(defined)?
        } else if root != *expression && FramePointerAddressFolding::is_zero_like_base(&root) {
            // 必须真的剥过一层：光秃秃的 `Default()` / `0` 是一颗值，不是帧地址。
            // (C# 用 ReferenceEquals 判「剥过」；Rust 用值不等近似。)
            0
        } else {
            return None;
        };
        Some(base_offset + offset)
    }

    /// 整棵表达式树（含 lambda 体里的语句）的先序展开（借用引用版，指针稳定）。
    fn all_nodes_refs_statement(statement: &SemanticStatement) -> Vec<&SemanticExpression> {
        let mut result = Vec::new();
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::collect_nodes_refs(target, &mut result);
                Self::collect_nodes_refs(value, &mut result);
            }
            SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Return { value: Some(value) }
            | SemanticStatementKind::Throw { value, .. }
            | SemanticStatementKind::ConditionalBranch {
                condition: value, ..
            }
            | SemanticStatementKind::IndirectBranch { target: value } => {
                Self::collect_nodes_refs(value, &mut result);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect_nodes_refs(argument, &mut result);
                }
            }
            _ => {}
        }
        result
    }

    fn collect_nodes_refs<'a>(
        expression: &'a SemanticExpression,
        out: &mut Vec<&'a SemanticExpression>,
    ) {
        out.push(expression);
        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::collect_nodes_refs(left, out);
                Self::collect_nodes_refs(right, out);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::collect_nodes_refs(operand, out);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                structure_return,
                hidden_method_info,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::collect_nodes_refs(receiver, out);
                }
                for argument in arguments.iter() {
                    Self::collect_nodes_refs(argument, out);
                }
                if let Some(sret) = structure_return {
                    Self::collect_nodes_refs(sret, out);
                }
                if let Some(hidden) = hidden_method_info {
                    Self::collect_nodes_refs(hidden, out);
                }
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                if let Some(receiver) = receiver {
                    Self::collect_nodes_refs(receiver, out);
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::collect_nodes_refs(array, out);
                Self::collect_nodes_refs(index, out);
                if let Some(second) = second {
                    Self::collect_nodes_refs(second, out);
                }
                for extra in extra_indices.iter() {
                    Self::collect_nodes_refs(extra, out);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                arguments,
                structure_return,
                float_registers,
                ..
            } => {
                for argument in arguments.iter() {
                    Self::collect_nodes_refs(argument, out);
                }
                if let Some(sret) = structure_return {
                    Self::collect_nodes_refs(sret, out);
                }
                for float_reg in float_registers.iter() {
                    Self::collect_nodes_refs(float_reg, out);
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect_nodes_refs(argument, out);
                }
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                Self::collect_nodes_refs(length, out);
                for extra in extra_lengths.iter() {
                    Self::collect_nodes_refs(extra, out);
                }
                for element in elements.iter() {
                    Self::collect_nodes_refs(element, out);
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                for body in expression.body_statements() {
                    out.extend(Self::all_nodes_refs_statement(body));
                }
            }
            SemanticExpressionKind::Await { expression } => {
                Self::collect_nodes_refs(expression, out);
            }
            SemanticExpressionKind::Dereference { pointer } => {
                Self::collect_nodes_refs(pointer, out);
            }
            SemanticExpressionKind::AddressOf { target } => {
                Self::collect_nodes_refs(target, out);
            }
            SemanticExpressionKind::StackAlloc { count, .. } => {
                Self::collect_nodes_refs(count, out);
            }
            _ => {}
        }
    }
}
