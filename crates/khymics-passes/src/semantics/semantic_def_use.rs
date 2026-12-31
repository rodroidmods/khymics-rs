//! Port of `Khymics.Decompiler/Semantics/SemanticDefUse.cs`.
//!
//! 方法级的定义-使用一致性：被读却从未被（可能）定义的局部、路径上的读早于定义、
//! 同一字段两把键。`Report*` 只打印（`IL2CPP_TRACE_*`），口径与 `UndefinedReads` 一致。
//! NOTE(port): `ReportReadsBeforeDefinition` 用 `SemanticDump.Statement` 打印语句文本——
//! SemanticDump 全量还没移植，暂用 Debug 呈现（纯诊断输出）。

use std::collections::VecDeque;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ByRefDirection, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, safe_numerics};

use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::register_lanes::LOAD as REGISTER_LANES_LOAD;
use super::semantic_reachability::SemanticReachability;

pub struct SemanticDefUse;

type LocalSet = IndexSet<i32>;

impl SemanticDefUse {
    /// 被读但从未被（可能）定义的局部号。
    pub fn undefined_reads(method: &SemanticMethod) -> LocalSet {
        let mut defined: LocalSet = IndexSet::new();
        let mut read: LocalSet = IndexSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            Self::visit(statement, &mut read, &mut defined);
        }
        read.retain(|id| !defined.contains(id));
        read
    }

    /// 同一个字段在一个方法里出现了两把键（只打印）。
    pub fn report_mixed_field_keys(method: &SemanticMethod) {
        let mut by_name: IndexMap<(String, bool), Vec<FieldKey>> = IndexMap::new();
        for field in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
        {
            let SemanticExpressionKind::Field { key, is_static, .. } = &field.kind else {
                continue;
            };
            by_name
                .entry((key.name.to_string(), *is_static))
                .or_default()
                .push(key.clone());
        }
        for keys in by_name.values() {
            let unique: Vec<&FieldKey> = keys.iter().fold(Vec::new(), |mut acc, key| {
                if !acc.contains(&key) {
                    acc.push(key);
                }
                acc
            });
            if unique.len() < 2 {
                continue;
            }
            for left in 0..unique.len() {
                for right in left + 1..unique.len() {
                    if FieldKey::same_definition(unique[left], unique[right])
                        && !(Self::known_arity(unique[left]).is_some_and(|first| {
                            Self::known_arity(unique[right]).is_some_and(|second| first != second)
                        }))
                    {
                        eprintln!(
                            "[mixed-keys] {}\t{}\t{}",
                            method.method, unique[left], unique[right]
                        );
                    }
                }
            }
        }
    }

    /// 声明类型的类型形参个数。
    fn known_arity(key: &FieldKey) -> Option<i32> {
        let ty = &key.declaring_type;
        if ty.is_constructed() {
            return Some(ty.arguments().len() as i32);
        }
        let full = ty.full_name();
        if full.contains('`') {
            let mut total: i32 = 0;
            let mut index = full.find('`').unwrap_or(usize::MAX);
            while index != usize::MAX {
                let mut end = index + 1;
                while end < full.len() && full.as_bytes()[end].is_ascii_digit() {
                    end += 1;
                }
                if end > index + 1
                    && let Some(parsed) =
                        safe_numerics::try_parse_ascii_int32(&full[index + 1..end])
                {
                    total += parsed;
                }
                index = full[index + 1..]
                    .find('`')
                    .map(|offset| index + 1 + offset)
                    .unwrap_or(usize::MAX);
            }
            return Some(total);
        }
        if let Some(constructed) = PrintedGenericTypeKeys::try_parse(ty) {
            return Some(constructed.arguments().len() as i32);
        }
        if key.token.is_none() { None } else { Some(0) }
    }

    /// 哪些候选局部存在「一条路走到读的时候还没有定义」。
    pub fn read_before_definition(method: &SemanticMethod, candidates: &LocalSet) -> LocalSet {
        let mut found: LocalSet = IndexSet::new();
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        if candidates.is_empty() || !blocks.contains_key(&method.entry_block_id) {
            return found;
        }
        let effects: IndexMap<i32, Vec<(LocalSet, LocalSet)>> = method
            .blocks
            .iter()
            .map(|block| {
                (
                    block.id,
                    block
                        .statements
                        .iter()
                        .map(|statement| Self::effect_statement(statement))
                        .collect(),
                )
            })
            .collect();
        let indirect = SemanticReachability::indirect_targets(method);
        let mut maybe_undefined: IndexMap<i32, LocalSet> =
            IndexMap::from([(method.entry_block_id, candidates.clone())]);
        let mut pending: VecDeque<i32> = VecDeque::from([method.entry_block_id]);
        while let Some(id) = pending.pop_front() {
            let entering = maybe_undefined[&id].clone();
            let mut leaving = entering.clone();
            for (_, defined) in &effects[&id] {
                leaving.retain(|local| !defined.contains(local));
            }
            let targets: Vec<i32> = if blocks[&id].statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            }) {
                indirect.clone()
            } else {
                Vec::new()
            };
            for successor in SemanticReachability::successors(blocks[&id])
                .into_iter()
                .chain(targets)
            {
                if !blocks.contains_key(&successor) {
                    continue;
                }
                let flowing = if blocks[&id].exception_successors.contains(&successor) {
                    entering.clone()
                } else {
                    leaving.clone()
                };
                match maybe_undefined.get_mut(&successor) {
                    None => {
                        maybe_undefined.insert(successor, flowing);
                        pending.push_back(successor);
                    }
                    Some(known) => {
                        if flowing.iter().any(|item| !known.contains(item)) {
                            known.extend(flowing);
                            pending.push_back(successor);
                        }
                    }
                }
            }
        }
        for (id, entering) in &maybe_undefined {
            let mut state = entering.clone();
            for (reads, defines) in &effects[id] {
                for local in reads.iter().filter(|local| state.contains(*local)) {
                    found.insert(*local);
                }
                state.retain(|local| !defines.contains(local));
            }
        }
        found
    }

    /// 路径上的定义-使用报告（只打印）。
    pub fn report_reads_before_definition(method: &SemanticMethod) {
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        if !blocks.contains_key(&method.entry_block_id) {
            return;
        }
        let effects: IndexMap<i32, Vec<(LocalSet, LocalSet)>> = method
            .blocks
            .iter()
            .map(|block| {
                (
                    block.id,
                    block
                        .statements
                        .iter()
                        .map(Self::effect_statement)
                        .collect(),
                )
            })
            .collect();
        let tracked: LocalSet = effects
            .values()
            .flat_map(|items| items.iter())
            .flat_map(|(_, defined)| defined.iter().copied())
            .collect();
        if tracked.is_empty() {
            return;
        }
        let indirect = SemanticReachability::indirect_targets(method);
        let mut maybe_undefined: IndexMap<i32, LocalSet> =
            IndexMap::from([(method.entry_block_id, tracked)]);
        let mut pending: VecDeque<i32> = VecDeque::from([method.entry_block_id]);
        while let Some(id) = pending.pop_front() {
            let entering = maybe_undefined[&id].clone();
            let mut leaving = entering.clone();
            for (_, defined) in &effects[&id] {
                leaving.retain(|local| !defined.contains(local));
            }
            let targets: Vec<i32> = if blocks[&id].statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            }) {
                indirect.clone()
            } else {
                Vec::new()
            };
            for successor in SemanticReachability::successors(blocks[&id])
                .into_iter()
                .chain(targets)
            {
                if !blocks.contains_key(&successor) {
                    continue;
                }
                // 异常可能在块里任何一处抛出，块内的定义都不算数。
                let flowing = if blocks[&id].exception_successors.contains(&successor) {
                    entering.clone()
                } else {
                    leaving.clone()
                };
                match maybe_undefined.get_mut(&successor) {
                    None => {
                        maybe_undefined.insert(successor, flowing);
                        pending.push_back(successor);
                    }
                    Some(known) => {
                        if flowing.iter().any(|item| !known.contains(item)) {
                            known.extend(flowing);
                            pending.push_back(successor);
                        }
                    }
                }
            }
        }
        let mut ordered: Vec<(&i32, &LocalSet)> = maybe_undefined.iter().collect();
        ordered.sort_by_key(|(id, _)| **id);
        for (id, entering) in ordered {
            let mut state = entering.clone();
            for (index, statement) in blocks[id].statements.iter().enumerate() {
                let (reads, defines) = &effects[id][index];
                for local in reads.iter().filter(|local| state.contains(*local)) {
                    // NOTE(port): 原用 SemanticDump.Statement，暂用 Debug（纯诊断）。
                    let text = format!("{:?}", statement.kind);
                    eprintln!(
                        "[undef-read] {} local={} B{}: {}",
                        method.method,
                        local,
                        id,
                        if text.len() > 180 {
                            &text[..180]
                        } else {
                            &text
                        }
                    );
                }
                state.retain(|item| !defines.contains(item));
            }
        }
    }

    /// 一条语句执行时读了哪些局部、（可能）定义了哪些。
    pub fn effect_statement(statement: &SemanticStatement) -> (LocalSet, LocalSet) {
        let mut read: LocalSet = IndexSet::new();
        let mut defined: LocalSet = IndexSet::new();
        Self::visit(statement, &mut read, &mut defined);
        let target = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => -1,
            },
            _ => -1,
        };
        read.retain(|id| *id == target || !defined.contains(id));
        SemanticExpressionWalk::for_each_root(statement, &mut |root| {
            Self::for_each_outside_lambdas(root, &mut |node| {
                if !matches!(&node.kind, SemanticExpressionKind::Lambda { .. }) {
                    return;
                }
                for inner in node.body_statements() {
                    SemanticExpressionWalk::for_each_statement(inner, &mut |inner_node| {
                        if let SemanticExpressionKind::Local { id, .. } = &inner_node.kind {
                            read.shift_remove(id);
                        }
                    });
                }
            });
        });
        (read, defined)
    }

    /// 语句头上的一个式子的读取 / 定义。
    pub fn effect_header(header: &Arc<SemanticExpression>) -> (LocalSet, LocalSet) {
        let mut read: LocalSet = IndexSet::new();
        let mut defined: LocalSet = IndexSet::new();
        Self::collect(header, &mut read, &mut defined);
        read.retain(|id| !defined.contains(id));
        Self::for_each_outside_lambdas(header, &mut |node| {
            if !matches!(&node.kind, SemanticExpressionKind::Lambda { .. }) {
                return;
            }
            for inner in node.body_statements() {
                SemanticExpressionWalk::for_each_statement(inner, &mut |inner_node| {
                    if let SemanticExpressionKind::Local { id, .. } = &inner_node.kind {
                        read.shift_remove(id);
                    }
                });
            }
        });
        (read, defined)
    }

    /// 一组语句与式子里被（可能）定义过的局部号。
    pub fn possibly_defined<'a>(
        statements: impl IntoIterator<Item = &'a SemanticStatement>,
        headers: impl IntoIterator<Item = &'a Arc<SemanticExpression>>,
    ) -> LocalSet {
        let mut defined: LocalSet = IndexSet::new();
        let mut read: LocalSet = IndexSet::new();
        for statement in statements {
            Self::visit(statement, &mut read, &mut defined);
        }
        for header in headers {
            Self::collect(header, &mut read, &mut defined);
        }
        defined
    }

    fn visit(statement: &SemanticStatement, read: &mut LocalSet, defined: &mut LocalSet) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            defined.insert(*id);
            Self::collect(value, read, defined);
            return;
        }

        // 写值类型局部的字段（`v.x = …`，可多层）是对它的部分定义。
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Field { .. })
            && let Some(partial) = Self::frame_root(target)
        {
            defined.insert(partial);
        }

        // 折回成属性写的内联 setter 同样是部分定义。
        if let SemanticStatementKind::Expression { value } = &statement.kind
            && let SemanticExpressionKind::Call {
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::Setter,
                receiver: Some(receiver),
                ..
            } = &value.kind
        {
            let assigned: Option<i32> = match &receiver.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    Some(*id)
                }
                SemanticExpressionKind::Field { .. }
                    if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    Self::frame_root(receiver)
                }
                _ => None,
            };
            if let Some(id) = assigned {
                defined.insert(id);
            }
        }

        // 按地址写（store 内建）：值类型局部本身就是一块帧存储，出现在 store 里按「可能定义」算。
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            let skip = statement.known_address_start().unwrap_or(0) as usize;
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
                for argument in arguments.iter().skip(skip) {
                    SemanticExpressionWalk::for_each_ref(argument, &mut |node| {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            defined.insert(*id);
                        }
                    });
                }
            }
        }

        SemanticExpressionWalk::for_each_root(statement, &mut |root| {
            Self::collect(root, read, defined);
        });
    }

    /// 一趟改写弄丢的定义：改写前有整值定义、改写后却「被读而无定义」的局部。
    pub fn lost_definitions(before: &SemanticMethod, after: &SemanticMethod) -> LocalSet {
        if std::ptr::eq(before, after) {
            return LocalSet::new();
        }
        let mut lost = Self::undefined_reads(after);
        if lost.is_empty() {
            return lost;
        }
        let before_undefined = Self::undefined_reads(before);
        lost.retain(|id| !before_undefined.contains(id));
        if lost.is_empty() {
            return lost;
        }
        let mut existing: LocalSet = IndexSet::new();
        for block in before.blocks.iter() {
            for statement in block.statements.iter() {
                SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        existing.insert(*id);
                    }
                });
            }
        }
        let wholly = Self::wholly_defined(before);
        lost.retain(|id| !(existing.contains(id) && !wholly.contains(id)));
        lost
    }

    /// 有整值定义的局部：整体赋值、sret 接收、out 实参。
    pub fn wholly_defined(method: &SemanticMethod) -> LocalSet {
        let mut defined: LocalSet = IndexSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                defined.insert(*id);
            }
            SemanticExpressionWalk::for_each_root(statement, &mut |root| {
                SemanticExpressionWalk::for_each_ref(root, &mut |node| {
                    let SemanticExpressionKind::Call {
                        structure_return,
                        arguments,
                        parameter_types,
                        ..
                    } = &node.kind
                    else {
                        return;
                    };
                    if let Some(sret) = structure_return
                        && let SemanticExpressionKind::Local { id, .. } = &sret.kind
                    {
                        defined.insert(*id);
                    }
                    for index in 0..arguments.len().min(parameter_types.len()) {
                        if let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                            && matches!(
                                &parameter_types[index],
                                TypeConstraint::ManagedByRef {
                                    direction: ByRefDirection::Out,
                                    ..
                                }
                            )
                        {
                            defined.insert(*id);
                        }
                    }
                });
            });
        }
        defined
    }

    /// 先序遍历，但不进 lambda 体：lambda 节点本身交出来。
    fn for_each_outside_lambdas(
        expression: &SemanticExpression,
        visit: &mut impl FnMut(&SemanticExpression),
    ) {
        visit(expression);
        if matches!(&expression.kind, SemanticExpressionKind::Lambda { .. }) {
            return;
        }
        SemanticExpressionWalk::for_each_child(expression, &mut |child| {
            Self::for_each_outside_lambdas(child, visit);
        });
    }

    /// 字段链一路都是值类型时，存储落在最底下那个值类型局部里。
    fn frame_root(field: &SemanticExpression) -> Option<i32> {
        match &field.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => match &receiver.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    Some(*id)
                }
                SemanticExpressionKind::Field { .. }
                    if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    Self::frame_root(receiver)
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn may_define(call: &SemanticExpression, index: usize, argument: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            parameter_types, ..
        } = &call.kind
        else {
            return false;
        };
        parameter_types.is_empty()
            || index >= parameter_types.len()
            || match &parameter_types[index] {
                TypeConstraint::ManagedByRef { direction, .. } => *direction == ByRefDirection::Out,
                TypeConstraint::ManagedValue { .. } => false,
                _ => matches!(argument.ty, TypeConstraint::ManagedValue { .. }),
            }
    }

    fn collect(root: &SemanticExpression, read: &mut LocalSet, defined: &mut LocalSet) {
        Self::for_each_outside_lambdas(root, &mut |expression| {
            match &expression.kind {
                SemanticExpressionKind::Lambda { .. } => {
                    for statement in expression.body_statements() {
                        Self::visit(statement, read, defined);
                    }
                }
                SemanticExpressionKind::Local { id, .. } => {
                    read.insert(*id);
                }
                SemanticExpressionKind::Call {
                    structure_return,
                    arguments,
                    ..
                } => {
                    if let Some(sret) = structure_return
                        && let SemanticExpressionKind::Local { id, .. } = &sret.kind
                    {
                        defined.insert(*id);
                    }
                    for (index, argument) in arguments.iter().enumerate() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && Self::may_define(expression, index, argument)
                        {
                            defined.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "insert.compound_part" | "load.compound_part")
                    || name.as_ref() == REGISTER_LANES_LOAD =>
                {
                    let _ = arguments;
                }
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                            defined.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::Unary { operand, .. } => {
                    // Unary 分支在下面按 Local 操作数判定（见 takes_address）。
                    if let SemanticExpressionKind::Local { id, .. } = &operand.kind
                        && Self::takes_address(expression, operand)
                    {
                        defined.insert(*id);
                    }
                }
                _ => {}
            }
        });
    }

    fn takes_address(unary: &SemanticExpression, operand: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Unary { operator, .. } = &unary.kind else {
            return false;
        };
        matches!(operator.as_ref(), "&" | "ref" | "out")
            || (matches!(operand.ty, TypeConstraint::ManagedValue { .. })
                && matches!(
                    unary.ty,
                    TypeConstraint::NativePointer { .. } | TypeConstraint::ManagedByRef { .. }
                ))
    }
}
