//! Port of `Khymics.Decompiler/Semantics/DeadFrameStoreElimination.cs` (673 lines).
//!
//! 写进一颗之后再没人读的帧上值类型局部的访存删掉；从这次写往后的每条路上
//! t 都不再出现、写的值又没有副作用时才删。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::address_form::AddressForm;
use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::frame_byte_intervals::FrameByteIntervals;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::stack_argument_binding::StackArgumentBinding;

pub struct DeadFrameStoreElimination;

impl DeadFrameStoreElimination {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let successors = SemanticReachability::liveness_successors(&method.blocks);
        let definitions = SemanticDefinitions::collect(&method);

        // 曾经由 `this`、byref 形参或托管引用/按引用指针赋值的局部（含传递拷贝）以及
        // 方法内被取址的局部，可能指向外部对象，绝不能按死帧写删掉。
        let mut reference_aliases: HashSet<i32> = HashSet::new();
        let mut address_taken_locals: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && (matches!(
                    &value.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) || (matches!(value.kind, SemanticExpressionKind::Parameter { .. })
                    && ByRefParameterAccessFolding::is_by_ref(value))
                    || matches!(
                        value.ty,
                        TypeConstraint::ManagedReference { .. }
                            | TypeConstraint::ManagedByRef { .. }
                    ))
            {
                reference_aliases.insert(*id);
            }

            for expr in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::AddressOf { target } = &expr.kind {
                    match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            address_taken_locals.insert(*id);
                        }
                        SemanticExpressionKind::Field { .. } => {
                            if let Some(SemanticExpressionKind::Local { id, .. }) =
                                Self::root(target).map(|r| r.kind)
                            {
                                address_taken_locals.insert(id);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // 传递闭包：若 b = a 且 a 属于外部别名，则 b 也是外部别名。
        let mut alias_changed = true;
        while alias_changed {
            alias_changed = false;
            for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: dst, .. } = &target.kind
                    && let SemanticExpressionKind::Local { id: src, .. } = &value.kind
                    && reference_aliases.contains(src)
                    && reference_aliases.insert(*dst)
                {
                    alias_changed = true;
                }
            }
        }

        let mut dead: HashSet<(i32, usize)> = HashSet::new();
        for block in &method.blocks {
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                let is_dead_store = match &statement.kind {
                    SemanticStatementKind::StoreIntrinsic { name, .. }
                        if matches!(name.as_ref(), "store.unknown" | "store.compound") =>
                    {
                        Self::base(statement).is_some_and(|base| {
                            matches!(base.ty, TypeConstraint::ManagedValue { .. })
                                && matches!(&base.kind, SemanticExpressionKind::Local { id, .. } if !reference_aliases.contains(id) && !address_taken_locals.contains(id))
                                && Self::values(statement)
                                    .iter()
                                    .all(|value| Self::pure(value, &definitions))
                                && !Self::read_after(
                                    &blocks,
                                    &successors,
                                    block.id,
                                    index,
                                    match &base.kind {
                                        SemanticExpressionKind::Local { id, .. } => *id,
                                        _ => unreachable!(),
                                    },
                                )
                        })
                    }
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Field { .. }) =>
                    {
                        Self::root(target).is_some_and(|root| {
                            matches!(root.ty, TypeConstraint::ManagedValue { .. })
                                && matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if !reference_aliases.contains(id) && !address_taken_locals.contains(id))
                                && Self::pure(value, &definitions)
                                && !Self::read_after(
                                    &blocks,
                                    &successors,
                                    block.id,
                                    index,
                                    match &root.kind {
                                        SemanticExpressionKind::Local { id, .. } => *id,
                                        _ => unreachable!(),
                                    },
                                )
                        })
                    }
                    _ => false,
                };
                if is_dead_store {
                    dead.insert((block.id, index));
                }
            }
        }

        Self::collect_dead_raw_frame_stores(&method, &definitions, &mut dead);

        if dead.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut by_block: HashMap<i32, HashSet<usize>> = HashMap::new();
        for (block_id, index) in &dead {
            by_block.entry(*block_id).or_default().insert(*index);
        }
        for (block_id, drop) in &by_block {
            let block = &blocks[block_id];
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !drop.contains(index))
                .map(|(_, statement)| statement.clone())
                .collect();
            rewritten.insert(
                *block_id,
                SemanticBlock {
                    id: *block_id,
                    statements: Arc::from(kept),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        SemanticReachability::keep_reachable(&method, &rewritten)
    }

    /// 基址实参：最后一个是常数位移时是它前面那个，否则是最后一个。
    fn base(store: &SemanticStatement) -> Option<SemanticExpression> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            Some(arguments[arguments.len() - 2].clone())
        } else {
            Some(arguments[arguments.len() - 1].clone())
        }
    }

    /// 写进去的那几路值（基址与常数位移之前的实参）。
    fn values(store: &SemanticStatement) -> Vec<SemanticExpression> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return Vec::new();
        };
        if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            arguments[..arguments.len() - 2].to_vec()
        } else if arguments.is_empty() {
            Vec::new()
        } else {
            arguments[..arguments.len() - 1].to_vec()
        }
    }

    /// 写的目标是值类型局部（或它里面嵌套的值类型字段）时给出那个局部。
    fn root(field: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Field { receiver, .. } = &field.kind else {
            return None;
        };
        let receiver = receiver.as_ref()?;
        match &receiver.kind {
            SemanticExpressionKind::Local { .. }
                if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
            {
                Some((**receiver).clone())
            }
            SemanticExpressionKind::Field { .. }
                if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
            {
                Self::root(receiver)
            }
            _ => None,
        }
    }

    fn pure(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "Default" && arguments.is_empty() => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.register_lane" && !arguments.is_empty() => {
                Self::pure(&arguments[0], definitions)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && !arguments.is_empty() =>
            {
                AddressForm::of(&Arc::new(arguments[0].clone()), definitions).is_frame()
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                receiver.as_ref().is_none_or(|r| Self::pure(r, definitions))
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::pure(operand, definitions),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::pure(left, definitions) && Self::pure(right, definitions)
            }
            _ => false,
        }
    }

    /// 从 (block, index) 之后往下走，t 会不会被读。
    fn read_after(
        blocks: &IndexMap<i32, SemanticBlock>,
        successors: &IndexMap<i32, Vec<i32>>,
        start: i32,
        index: usize,
        frame: i32,
    ) -> bool {
        if let Some(decided) = Self::scan(&blocks[&start].statements, index + 1, frame) {
            return decided;
        }

        let mut visited: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = successors.get(&start).cloned().unwrap_or_default();
        pending.extend(blocks[&start].exception_successors.iter().copied());
        while let Some(current) = pending.pop() {
            if !visited.insert(current) {
                continue;
            }
            let Some(block) = blocks.get(&current) else {
                continue;
            };
            if let Some(outcome) = Self::scan(&block.statements, 0, frame) {
                if outcome {
                    return true;
                }
                continue;
            }
            pending.extend(successors.get(&current).cloned().unwrap_or_default());
            pending.extend(block.exception_successors.iter().copied());
        }
        false
    }

    /// true：读了；false：整颗重新赋值；None：没碰到。
    fn scan(statements: &[SemanticStatement], from: usize, frame: i32) -> Option<bool> {
        for statement in &statements[from.min(statements.len())..] {
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && let Some(SemanticExpressionKind::Local { id, .. }) =
                    Self::base(statement).map(|b| b.kind)
                && id == frame
            {
                if Self::values(statement)
                    .iter()
                    .any(|argument| Self::mentions(argument, frame))
                {
                    return Some(true);
                }
                continue;
            }

            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == frame)
            {
                return Some(Self::mentions(value, frame));
            }

            // 写它的一个字段不算读它。
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(target.kind, SemanticExpressionKind::Field { .. })
                && let Some(SemanticExpressionKind::Local { id, .. }) =
                    Self::root(target).map(|r| r.kind)
                && id == frame
            {
                if Self::mentions(value, frame) {
                    return Some(true);
                }
                continue;
            }

            if SemanticExpressionWalk::roots(statement)
                .iter()
                .any(|root| Self::mentions(root, frame))
            {
                return Some(true);
            }
        }
        None
    }

    fn mentions(expression: &SemanticExpression, frame: i32) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == frame)
            })
    }

    /// 不动点消除死原始帧写（store 到 SP0 + off，off < 0）。
    fn collect_dead_raw_frame_stores(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        dead: &mut HashSet<(i32, usize)>,
    ) {
        if Self::has_potential_stack_arg_or_unknown_call(method) {
            return;
        }

        let mut local_assign_counts: HashMap<i32, usize> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *local_assign_counts.entry(*id).or_default() += 1;
            }
        }

        for _round in 0..8 {
            let mut live_ranges: Vec<(i64, i64)> = Vec::new();
            let mut candidates: Vec<(i32, usize, i64, i64)> = Vec::new();
            for block in &method.blocks {
                for (index, statement) in block.statements.iter().enumerate() {
                    if dead.contains(&(block.id, index)) {
                        continue;
                    }

                    if matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if matches!(name.as_ref(), "store.unknown" | "store.compound"))
                        && let Some((store_start, store_width)) =
                            Self::try_raw_frame_store(statement, definitions)
                    {
                        let mut values_pure = true;
                        for value in Self::values(statement) {
                            if !Self::pure(&value, definitions) {
                                values_pure = false;
                            }
                            if !Self::collect_raw_frame_uses(
                                &value,
                                definitions,
                                true,
                                &mut live_ranges,
                            ) {
                                return;
                            }
                        }
                        if values_pure && store_start < 0 {
                            candidates.push((
                                block.id,
                                index,
                                store_start,
                                store_start + store_width as i64,
                            ));
                        }
                        continue;
                    }

                    if let SemanticStatementKind::Expression { value } = &statement.kind
                        && let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &value.kind
                        && matches!(name.as_ref(), "call.memset" | "memset")
                        && arguments.len() >= 3
                        && SemanticConstants::try_int64(&SemanticDefinitions::deref(
                            &Arc::new(arguments[1].clone()),
                            definitions,
                        ))
                        .is_some()
                        && let Some(memset_bytes) =
                            SemanticConstants::try_int64(&SemanticDefinitions::deref(
                                &Arc::new(arguments[2].clone()),
                                definitions,
                            ))
                        && memset_bytes > 0
                    {
                        let form = AddressForm::of(&Arc::new(arguments[0].clone()), definitions);
                        if form.is_frame() && form.constant < 0 {
                            candidates.push((
                                block.id,
                                index,
                                form.constant,
                                form.constant.wrapping_add(memset_bytes),
                            ));
                        }
                        continue;
                    }

                    // 单赋值定义帧基址局部本身不算消费。
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && local_assign_counts.get(id).copied().unwrap_or(0) == 1
                        && AddressForm::of(value, definitions).is_frame()
                    {
                        continue;
                    }

                    if !Self::collect_statement_raw_frame_uses(
                        statement,
                        definitions,
                        &mut live_ranges,
                    ) {
                        return;
                    }
                }
            }

            let mut added = 0;
            for (block_id, index, start, end) in candidates {
                if !Self::overlaps_any(start, end, &live_ranges) && dead.insert((block_id, index)) {
                    added += 1;
                }
            }
            if added == 0 {
                break;
            }
        }
    }

    fn has_potential_stack_arg_or_unknown_call(method: &SemanticMethod) -> bool {
        for node in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &node.kind
                && name.starts_with("call.")
                && !matches!(
                    name.as_ref(),
                    "call.__cxa_begin_catch"
                        | "call.__cxa_end_catch"
                        | "call.__cxa_allocate_exception"
                        | "call.__cxa_throw"
                        | "call._Unwind_Resume"
                        | "call.memset"
                )
            {
                return true;
            }
            if matches!(node.kind, SemanticExpressionKind::Call { .. })
                && StackArgumentBinding::has_pending_stack_arguments(&node)
            {
                return true;
            }
            if let SemanticExpressionKind::NewObject { arguments, .. } = &node.kind
                && arguments
                    .iter()
                    .any(|arg| StackArgumentBinding::is_placeholder(arg).is_some())
            {
                return true;
            }
        }
        false
    }

    fn try_raw_frame_store(
        store: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i64, i32)> {
        let width = FrameByteIntervals::conservative_store_width(store, None, None);
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        let mut disp: i64 = 0;
        let has_disp = arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some_and(|d| {
                disp = d;
                true
            });
        let base_arg = if has_disp {
            &arguments[arguments.len() - 2]
        } else {
            &arguments[arguments.len() - 1]
        };
        let form = AddressForm::of(&Arc::new(base_arg.clone()), definitions);
        if !form.is_frame() {
            return None;
        }
        Some((form.constant.wrapping_add(disp), width))
    }

    fn collect_statement_raw_frame_uses(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        live_ranges: &mut Vec<(i64, i64)>,
    ) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::collect_raw_frame_uses(target, definitions, false, live_ranges)
                    && Self::collect_raw_frame_uses(value, definitions, false, live_ranges)
            }
            SemanticStatementKind::Expression { value } => {
                Self::collect_raw_frame_uses(value, definitions, false, live_ranges)
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                Self::collect_raw_frame_uses(value, definitions, false, live_ranges)
            }
            SemanticStatementKind::Throw { value, .. } => {
                Self::collect_raw_frame_uses(value, definitions, false, live_ranges)
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::collect_raw_frame_uses(condition, definitions, false, live_ranges)
            }
            SemanticStatementKind::IndirectBranch { target } => {
                Self::collect_raw_frame_uses(target, definitions, false, live_ranges)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .all(|arg| Self::collect_raw_frame_uses(arg, definitions, false, live_ranges)),
            _ => true,
        }
    }

    fn collect_raw_frame_uses(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        allow_direct_frame_value: bool,
        live_ranges: &mut Vec<(i64, i64)>,
    ) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && (arguments.len() == 1 || arguments.len() == 2)
        {
            let mut disp: i64 = 0;
            let has_disp = arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]).is_some_and(|d| {
                    disp = d;
                    true
                });
            if arguments.len() == 2 && !has_disp {
                let form0 = AddressForm::of(&Arc::new(arguments[0].clone()), definitions);
                let form1 = AddressForm::of(&Arc::new(arguments[1].clone()), definitions);
                if form0.terms.contains_key(AddressForm::FRAME_ATOM)
                    || form1.terms.contains_key(AddressForm::FRAME_ATOM)
                {
                    return false;
                }
                return Self::collect_raw_frame_uses(
                    &arguments[0],
                    definitions,
                    false,
                    live_ranges,
                ) && Self::collect_raw_frame_uses(
                    &arguments[1],
                    definitions,
                    false,
                    live_ranges,
                );
            }

            let form = AddressForm::of(&Arc::new(arguments[0].clone()), definitions);
            if form.is_frame() {
                let start = form.constant.wrapping_add(disp);
                let width = FrameByteIntervals::conservative_load_width(expression, None, None);
                live_ranges.push((start, start + width as i64));
                return true;
            }
            if form.terms.contains_key(AddressForm::FRAME_ATOM) {
                return false;
            }
            return Self::collect_raw_frame_uses(&arguments[0], definitions, false, live_ranges);
        }

        if allow_direct_frame_value {
            let direct = AddressForm::of(&Arc::new(expression.clone()), definitions);
            if direct.is_frame() {
                // 逃逸的帧指针可能承载任意大小结构体，绝不截断。
                live_ranges.push((direct.constant, i64::MAX));
                return true;
            }
        }

        let expr_form = AddressForm::of(&Arc::new(expression.clone()), definitions);
        if expr_form.terms.contains_key(AddressForm::FRAME_ATOM) {
            return false;
        }

        match &expression.kind {
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::collect_raw_frame_uses(operand, definitions, false, live_ranges)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::collect_raw_frame_uses(left, definitions, false, live_ranges)
                    && Self::collect_raw_frame_uses(right, definitions, false, live_ranges)
            }
            SemanticExpressionKind::Field {
                receiver: Some(recv),
                ..
            } => Self::collect_raw_frame_uses(recv, definitions, false, live_ranges),
            SemanticExpressionKind::Dereference { pointer } => {
                Self::collect_raw_frame_uses(pointer, definitions, false, live_ranges)
            }
            SemanticExpressionKind::AddressOf { target } => {
                Self::collect_raw_frame_uses(target, definitions, false, live_ranges)
            }
            SemanticExpressionKind::Await { expression } => {
                Self::collect_raw_frame_uses(expression, definitions, false, live_ranges)
            }
            SemanticExpressionKind::StackAlloc { count, .. } => {
                Self::collect_raw_frame_uses(count, definitions, false, live_ranges)
            }
            SemanticExpressionKind::Lambda { .. } => {
                for inner in expression.body_statements() {
                    if !Self::collect_statement_raw_frame_uses(inner, definitions, live_ranges) {
                        return false;
                    }
                }
                true
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::collect_raw_frame_uses(array, definitions, false, live_ranges)
                    && Self::collect_raw_frame_uses(index, definitions, false, live_ranges)
                    && second.as_ref().is_none_or(|s| {
                        Self::collect_raw_frame_uses(s, definitions, false, live_ranges)
                    })
                    && extra_indices.iter().all(|extra| {
                        Self::collect_raw_frame_uses(extra, definitions, false, live_ranges)
                    })
            }
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                hidden_method_info,
                arguments,
                ..
            } => {
                receiver.as_ref().is_none_or(|r| {
                    Self::collect_raw_frame_uses(r, definitions, false, live_ranges)
                }) && structure_return.as_ref().is_none_or(|s| {
                    Self::collect_raw_frame_uses(s, definitions, false, live_ranges)
                }) && hidden_method_info.as_ref().is_none_or(|h| {
                    Self::collect_raw_frame_uses(h, definitions, false, live_ranges)
                }) && arguments
                    .iter()
                    .all(|arg| Self::collect_raw_frame_uses(arg, definitions, false, live_ranges))
            }
            SemanticExpressionKind::NewObject { arguments, .. } => arguments
                .iter()
                .all(|arg| Self::collect_raw_frame_uses(arg, definitions, false, live_ranges)),
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                Self::collect_raw_frame_uses(length, definitions, false, live_ranges)
                    && extra_lengths.iter().all(|extra| {
                        Self::collect_raw_frame_uses(extra, definitions, false, live_ranges)
                    })
                    && elements.iter().all(|item| {
                        Self::collect_raw_frame_uses(item, definitions, false, live_ranges)
                    })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                structure_return,
                float_registers,
                arguments,
                ..
            } => {
                structure_return.as_ref().is_none_or(|s| {
                    Self::collect_raw_frame_uses(s, definitions, false, live_ranges)
                }) && float_registers.iter().all(|float_reg| {
                    Self::collect_raw_frame_uses(float_reg, definitions, false, live_ranges)
                }) && arguments
                    .iter()
                    .all(|arg| Self::collect_raw_frame_uses(arg, definitions, false, live_ranges))
            }
            _ => true,
        }
    }

    fn overlaps_any(start: i64, end: i64, ranges: &[(i64, i64)]) -> bool {
        ranges
            .iter()
            .any(|(r_start, r_end)| start < *r_end && *r_start < end)
    }
}
