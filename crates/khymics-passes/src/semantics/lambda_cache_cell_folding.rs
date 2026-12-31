//! Port of `Khymics.Decompiler/Semantics/LambdaCacheCellFolding.cs`.
//!
//! NOTE(port): C# `SameCreation`/`Canon` compare `SemanticDump` strings; the
//! dump layer only ports type names so far, so canonical keys here use the
//! expression's Debug form (evidence differences make keys stricter, never
//! looser). Everything else is ported.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticLocalRenumbering, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};

use super::compiler_generated_names::CompilerGeneratedNames;
use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::lambda_container_names::LambdaContainerNames;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_flow::{NonNullFlow, SemanticFlow, TrackedReachingDefinitions};
use super::semantic_reachability::SemanticReachability;

#[derive(Clone, Debug)]
pub struct LambdaCacheCellFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 无状态 lambda 的缓存单元（`<>c.<>9__M_N`）折叠。
pub struct LambdaCacheCellFolding;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

const THIS_RECEIVER: i32 = -2;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CellKey {
    type_name: Arc<str>,
    name: Arc<str>,
    receiver: i32,
}

#[derive(Default)]
struct Cell {
    stores: i32,
    hidden_occurrences: i32,
    has_unresolved_store: bool,
}

impl LambdaCacheCellFolding {
    pub fn apply(
        method: SemanticMethod,
        include_instance_cells: bool,
    ) -> LambdaCacheCellFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::CLOSURE) {
            return LambdaCacheCellFoldingResult {
                method,
                folded: 0,
            };
        }
        let mut cells = Self::collect_cells(&method, include_instance_cells);
        if cells.is_empty() {
            return LambdaCacheCellFoldingResult { method, folded: 0 };
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut values: IndexMap<CellKey, ExprRef> = IndexMap::new();
        for (key, cell) in &cells {
            if cell.hidden_occurrences > 0 || cell.stores == 0 || cell.has_unresolved_store {
                Self::trace(&format!(
                    "{}: {} 不折：隐藏出现 {}，存储 {}，未解析存储 {}",
                    method.method.name,
                    key.name,
                    cell.hidden_occurrences,
                    cell.stores,
                    cell.has_unresolved_store
                ));
                continue;
            }
            if let Some(value) =
                Self::try_stored_value(&method, key, &definitions, include_instance_cells)
            {
                values.insert(key.clone(), value);
            } else {
                Self::trace(&format!(
                    "{}: {} 不折：存储值不是同一个封闭委托创建",
                    method.method.name, key.name
                ));
            }
        }
        cells.clear();
        if values.is_empty() {
            return LambdaCacheCellFoldingResult { method, folded: 0 };
        }

        let mut next_id = Self::next_local_id(&method);
        let mut cell_locals: IndexMap<CellKey, SemanticExpression> = IndexMap::new();
        for (key, value) in &values {
            let local = SemanticExpression::local(
                next_id,
                CompilerGeneratedNames::user_capture_name(Some(&key.name)).map(Arc::from),
                value.ty.clone(),
                value.evidence.clone(),
            );
            next_id += 1;
            cell_locals.insert(key.clone(), local);
        }

        let replaced = Self::replace_reads(&method, &cell_locals);
        let by_local: IndexMap<i32, ExprRef> = cell_locals
            .iter()
            .map(|(key, local)| {
                let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                    unreachable!()
                };
                (*id, values[key].clone())
            })
            .collect();
        let folded = Self::fold_null_tests(&replaced, &by_local);
        let folded = Self::remove_dead_copies(&folded, &by_local);
        let cells_list: Vec<(SemanticExpression, ExprRef)> = cell_locals
            .iter()
            .map(|(key, local)| (local.clone(), values[key].clone()))
            .collect();
        let folded = Self::materialize(&folded, &cells_list);
        LambdaCacheCellFoldingResult {
            method: folded,
            folded: values.len() as i32,
        }
    }

    fn trace(message: &str) {
        if crate::cached_env!("IL2CPP_TRACE_CLOSURE") == Some("1") {
            eprintln!("[cache-cell] {}", message);
        }
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut next = 0;
        for node in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && *id < SemanticLocalRenumbering::NESTED_BASE
            {
                next = next.max(*id + 1);
            }
        }
        next
    }

    fn is_cell(expression: &SemanticExpression, include_instance_cells: bool) -> Option<CellKey> {
        let SemanticExpressionKind::Field {
            key: field,
            receiver,
            is_static,
        } = &expression.kind
        else {
            return None;
        };
        if !LambdaContainerNames::is_cache_cell_field(Some(&field.name)) {
            return None;
        }
        if *is_static
            && receiver.is_none()
            && LambdaContainerNames::is_container_type(Some(&field.declaring_type.name))
        {
            return Some(CellKey {
                type_name: field.declaring_type.name.clone(),
                name: field.name.clone(),
                receiver: -1,
            });
        }
        // 显示类实例上的缓存：接收者是那个实例的局部，或显示类自己方法里的 this。
        if include_instance_cells
            && !*is_static
            && matches!(
                receiver.as_deref().map(|r| &r.kind),
                Some(SemanticExpressionKind::Local { .. })
                    | Some(SemanticExpressionKind::Parameter { index: -1, .. })
            )
            && DisplayClassLambdaFolding::is_display_class_name(Some(&field.declaring_type.name))
            && !LambdaContainerNames::is_container_type(Some(&field.declaring_type.name))
        {
            let receiver_id = match receiver.as_deref().map(|r| &r.kind) {
                Some(SemanticExpressionKind::Local { id, .. }) => *id,
                _ => THIS_RECEIVER,
            };
            return Some(CellKey {
                type_name: field.declaring_type.name.clone(),
                name: field.name.clone(),
                receiver: receiver_id,
            });
        }
        None
    }

    fn collect_cells(
        method: &SemanticMethod,
        include_instance_cells: bool,
    ) -> IndexMap<CellKey, Cell> {
        let mut cells: IndexMap<CellKey, Cell> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let Some(stored) = Self::is_cell(target, include_instance_cells)
            {
                let cell = cells.entry(stored).or_default();
                cell.stores += 1;
                let _ = value;
            }
            // 嵌在 lambda 体里的出现我们不改写，整个单元放弃。
            for root in SemanticExpressionWalk::roots(statement) {
                for child in SemanticExpressionWalk::children(&root) {
                    Self::count_hidden(
                        &child,
                        &mut cells,
                        matches!(child.kind, SemanticExpressionKind::Lambda { .. }),
                    );
                }
                if let Some(direct) = Self::is_cell(&root, include_instance_cells) {
                    cells.entry(direct).or_default();
                }
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let Some(key) = Self::is_cell(&expression, include_instance_cells) {
                    cells.entry(key).or_default();
                }
            }
        }
        cells
    }

    fn count_hidden(
        expression: &ExprRef,
        cells: &mut IndexMap<CellKey, Cell>,
        inside_lambda: bool,
    ) {
        if inside_lambda {
            for inner in SemanticExpressionWalk::all(Some(expression)) {
                if let Some(key) = Self::is_cell(&inner, true) {
                    cells.entry(key).or_default().hidden_occurrences += 1;
                }
            }
            return;
        }
        for child in SemanticExpressionWalk::children(expression) {
            Self::count_hidden(
                &child,
                cells,
                matches!(child.kind, SemanticExpressionKind::Lambda { .. }),
            );
        }
    }

    fn try_stored_value(
        method: &SemanticMethod,
        key: &CellKey,
        definitions: &Definitions,
        include_instance_cells: bool,
    ) -> Option<ExprRef> {
        let mut agreed: Option<ExprRef> = None;
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::Assign {
                target,
                value: written,
            } = &statement.kind
            else {
                continue;
            };
            if Self::is_cell(target, include_instance_cells).as_ref() != Some(key) {
                continue;
            }
            let closed = Self::try_close(written, definitions, key.receiver)?;
            match &agreed {
                None => agreed = Some(closed),
                Some(existing) => {
                    if !Self::same_creation(existing, &closed) {
                        return None;
                    }
                }
            }
        }
        agreed
    }

    /// 沿单赋值定义展开成封闭表达式：委托创建，实参只含常量、静态字段读、元数据 usage。
    fn try_close(
        expression: &ExprRef,
        definitions: &Definitions,
        receiver: i32,
    ) -> Option<ExprRef> {
        let mut current = expression.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            current = definitions.get(id)?.clone();
        }
        match &current.kind {
            SemanticExpressionKind::Lambda { .. } => {
                let stateless_ok = if receiver == -1 {
                    Self::is_stateless(&current)
                } else {
                    Self::is_bound_to(&current, receiver)
                };
                if stateless_ok { Some(current) } else { None }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut closed_arguments: Vec<SemanticExpression> = Vec::new();
                for argument in arguments.iter() {
                    closed_arguments.push(
                        (*Self::try_close_operand(
                            &Arc::new(argument.clone()),
                            definitions,
                            receiver,
                        )?)
                        .clone(),
                    );
                }
                let SemanticExpressionKind::NewObject {
                    object_type,
                    parameter_types,
                    members,
                    collection_items,
                    ..
                } = &current.kind
                else {
                    unreachable!()
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments: Arc::from(closed_arguments),
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                    ty: current.ty.clone(),
                    evidence: current.evidence.clone(),
                }))
            }
            _ => None,
        }
    }

    fn try_close_operand(
        operand: &ExprRef,
        definitions: &Definitions,
        receiver: i32,
    ) -> Option<ExprRef> {
        // 实例单元：委托绑定的就是单元所在的那个显示类实例，保留这个局部本身。
        if (receiver >= 0
            && matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if *id == receiver))
            || (receiver == THIS_RECEIVER
                && matches!(
                    &operand.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ))
        {
            return Some(operand.clone());
        }
        // 委托目标是与接收者局部同一次定义的编译器生成字段读时，两次读是同一个实例。
        if receiver >= 0
            && let Some(receiver_value) = definitions.get(&receiver)
            && matches!(&receiver_value.kind, SemanticExpressionKind::Field {
                receiver: Some(inner),
                is_static: false,
                key,
            } if matches!(&inner.kind, SemanticExpressionKind::Parameter { index: -1, .. })
                && key.name.starts_with("<>"))
            && SemanticDefinitions::structurally_equal(operand, receiver_value)
        {
            return Some(operand.clone());
        }
        let mut current = operand.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            current = definitions.get(id)?.clone();
        }
        match &current.kind {
            SemanticExpressionKind::Constant { .. } => Some(current),
            SemanticExpressionKind::Field {
                is_static: true,
                receiver: None,
                ..
            } => Some(current),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if arguments.is_empty() => {
                Some(current)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("metadata.") => {
                let mut closed_arguments: Vec<SemanticExpression> = Vec::new();
                for argument in arguments.iter() {
                    closed_arguments.push(
                        (*Self::try_close_operand(
                            &Arc::new(argument.clone()),
                            definitions,
                            receiver,
                        )?)
                        .clone(),
                    );
                }
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    access,
                    is_slot_address,
                    access_width,
                    structure_return,
                    calls_resolved_method,
                    float_registers,
                    argument_registers,
                    usage_method,
                    usage_field,
                    ..
                } = &current.kind
                else {
                    unreachable!()
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from(closed_arguments),
                        access: access.clone(),
                        is_slot_address: *is_slot_address,
                        access_width: *access_width,
                        structure_return: structure_return.clone(),
                        calls_resolved_method: *calls_resolved_method,
                        float_registers: float_registers.clone(),
                        argument_registers: argument_registers.clone(),
                        usage_method: usage_method.clone(),
                        usage_field: usage_field.clone(),
                    },
                    ty: current.ty.clone(),
                    evidence: current.evidence.clone(),
                }))
            }
            _ => None,
        }
    }

    fn own_parameters(lambda: &SemanticExpression) -> (IndexSet<i32>, i32) {
        let SemanticExpressionKind::Lambda {
            parameters, graph, ..
        } = &lambda.kind
        else {
            return (IndexSet::new(), -1);
        };
        let own: IndexSet<i32> = parameters
            .iter()
            .filter_map(|parameter| match &parameter.kind {
                SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                _ => None,
            })
            .collect();
        let own_bucket = graph
            .as_ref()
            .map(|graph| SemanticLocalRenumbering::own_bucket(graph))
            .unwrap_or(-1);
        (own, own_bucket)
    }

    fn is_stateless(lambda: &SemanticExpression) -> bool {
        let (own, own_bucket) = Self::own_parameters(lambda);
        for node in lambda
            .body_statements()
            .iter()
            .flat_map(|s| SemanticExpressionWalk::all_statement(s))
        {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. }
                    if SemanticLocalRenumbering::bucket(*id) == 0
                        || (own_bucket >= 0
                            && SemanticLocalRenumbering::bucket(*id) != own_bucket) =>
                {
                    return false;
                }
                SemanticExpressionKind::Parameter { index, .. }
                    if *index >= 0 && !own.contains(index) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    fn is_bound_to(lambda: &SemanticExpression, receiver: i32) -> bool {
        let (own, own_bucket) = Self::own_parameters(lambda);
        for node in lambda
            .body_statements()
            .iter()
            .flat_map(|s| SemanticExpressionWalk::all_statement(s))
        {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. }
                    if (SemanticLocalRenumbering::bucket(*id) == 0
                        || (own_bucket >= 0
                            && SemanticLocalRenumbering::bucket(*id) != own_bucket))
                        && *id != receiver =>
                {
                    return false;
                }
                SemanticExpressionKind::Parameter { index, .. }
                    if *index >= 0 && !own.contains(index) =>
                {
                    return false;
                }
                SemanticExpressionKind::Parameter { index: -1, .. }
                    if receiver != THIS_RECEIVER =>
                {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    fn same_creation(left: &ExprRef, right: &ExprRef) -> bool {
        if Arc::ptr_eq(left, right) || left == right {
            return true;
        }
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::NewObject {
                    object_type: a_type,
                    arguments: a_args,
                    ..
                },
                SemanticExpressionKind::NewObject {
                    object_type: b_type,
                    arguments: b_args,
                    ..
                },
            ) => {
                a_type == b_type
                    && a_args.len() == b_args.len()
                    && a_args.iter().zip(b_args.iter()).all(|(a, b)| {
                        Self::same_operand(&Arc::new(a.clone()), &Arc::new(b.clone()))
                    })
            }
            (
                SemanticExpressionKind::Lambda {
                    delegate_type: a_delegate,
                    parameters: a_params,
                    ..
                },
                SemanticExpressionKind::Lambda {
                    delegate_type: b_delegate,
                    parameters: b_params,
                    ..
                },
            ) => {
                a_delegate == b_delegate
                    && a_params.len() == b_params.len()
                    && Self::canon(left) == Self::canon(right)
            }
            _ => false,
        }
    }

    fn same_operand(left: &ExprRef, right: &ExprRef) -> bool {
        Arc::ptr_eq(left, right) || Self::canon(left) == Self::canon(right)
    }

    /// 规范形键（SemanticDump 未移植，用 Debug 形式代替，见文件头）。
    fn canon(expression: &ExprRef) -> String {
        match &expression.kind {
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                ..
            } => {
                let type_name = delegate_type
                    .as_ref()
                    .map(|ty| ty.full_name())
                    .unwrap_or_default();
                format!(
                    "lambda:{}/{}/{}",
                    type_name,
                    parameters.len(),
                    format!("{:?}", expression)
                )
            }
            _ => format!("{:?}", expression),
        }
    }

    fn replace_reads(
        method: &SemanticMethod,
        locals: &IndexMap<CellKey, SemanticExpression>,
    ) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                // 缓存回写：值恒为 E，这条存储是死的。
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && Self::is_cell(target, true)
                        .is_some_and(|stored| locals.contains_key(&stored))
                {
                    changed = true;
                    continue;
                }
                let next =
                    SemanticExpressionMap::map_statement(statement, &|expression: ExprRef| {
                        match Self::is_cell(&expression, true) {
                            Some(key) => locals
                                .get(&key)
                                .map(|local| Arc::new(local.clone()))
                                .unwrap_or(expression),
                            None => expression,
                        }
                    });
                changed |= next != *statement;
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn fold_null_tests(
        method: &SemanticMethod,
        cell_locals: &IndexMap<i32, ExprRef>,
    ) -> SemanticMethod {
        let flow = NonNullFlow::compute(method, &cell_locals.keys().copied().collect(), false);
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut candidates: IndexMap<i32, (i32, khymics_core::evidence::EvidenceSet)> =
            IndexMap::new();
        for block in &method.blocks {
            let Some(SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            }) = block.statements.last().map(|s| &s.kind)
            else {
                continue;
            };
            let Some((tested, true_when_null)) = Self::try_null_test(condition) else {
                continue;
            };
            if !flow.is_non_null_at_end(block, &tested) {
                continue;
            }
            let target = if true_when_null {
                *false_block
            } else {
                *true_block
            };
            candidates.insert(
                block.id,
                (target, block.statements.last().unwrap().evidence.clone()),
            );
        }
        if candidates.is_empty() {
            return method.clone();
        }
        let context = FoldContext::new(method, cell_locals);
        while !candidates.is_empty() {
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for (id, (target, evidence)) in &candidates {
                let block = &blocks[id];
                let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
                let last = statements.len() - 1;
                statements[last] = SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: *target,
                    },
                    evidence: evidence.clone(),
                };
                rewritten.insert(
                    *id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
            let candidate = SemanticReachability::keep_reachable(method, &rewritten);
            let unsafe_branches = context.unsafe_branches(&candidate, &candidates);
            if unsafe_branches.is_empty() {
                return candidate;
            }
            for id in &unsafe_branches {
                candidates.shift_remove(id);
            }
        }
        method.clone()
    }

    /// 判空条件 → (被测表达式, 真为 null 时为 true 为真)。
    pub fn try_null_test(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let is_null = operator.as_ref() == "==";
                if !matches!(operator.as_ref(), "==" | "!=") {
                    return None;
                }
                if Self::is_null_constant(right) {
                    Some((left.clone(), is_null))
                } else if Self::is_null_constant(left) {
                    Some((right.clone(), is_null))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                let (tested, inner) = Self::try_null_test(operand)?;
                Some((tested, !inner))
            }
            _ => None,
        }
    }

    fn is_null_constant(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    fn is_bookkeeping(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Branch { .. } => true,
            SemanticStatementKind::ConditionalBranch { condition, .. } => Self::is_pure(condition),
            SemanticStatementKind::Assign { target, value } => {
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    Self::is_pure(value)
                } else {
                    Self::is_cell(target, true).is_some() && Self::is_pure(value)
                }
            }
            SemanticStatementKind::Expression { value } => {
                matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if name.as_ref() == "il2cpp.write_barrier" && arguments.iter().all(Self::is_pure))
            }
            _ => false,
        }
    }

    /// 创建 lambda / 委托、读字段与常量、纯运算——不含调用、数组访问与数组创建。
    fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Await { .. } => false,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                (name.starts_with("metadata.")
                    || matches!(
                        name.as_ref(),
                        "arm64.store_writeback" | "runtime.methodinfo"
                    ))
                    && arguments.iter().all(Self::is_pure)
            }
            _ => SemanticExpressionWalk::children(expression)
                .iter()
                .all(|child| Self::is_pure(child)),
        }
    }

    fn reachable_from(method: &SemanticMethod, start: i32) -> IndexSet<i32> {
        let blocks: IndexMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            pending.extend(SemanticReachability::successors(block));
        }
        seen
    }

    /// 读完缓存没人用的拷贝 `x = C_k` 删掉。
    fn remove_dead_copies(
        method: &SemanticMethod,
        cell_locals: &IndexMap<i32, ExprRef>,
    ) -> SemanticMethod {
        let mut current = method.clone();
        for _round in 0..8 {
            let mut reads: IndexSet<i32> = IndexSet::new();
            for statement in current.blocks.iter().flat_map(|b| b.statements.iter()) {
                for root in SemanticExpressionWalk::roots(statement) {
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && Arc::ptr_eq(&root, target)
                    {
                        continue;
                    }
                    for node in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            reads.insert(*id);
                        }
                    }
                }
            }
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &current.blocks {
                let kept: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .filter(|statement| {
                        !(matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !reads.contains(id))
                                && matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if cell_locals.contains_key(id))))
                    })
                    .cloned()
                    .collect();
                if kept.len() != block.statements.len() {
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            kept,
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }
            if rewritten.is_empty() {
                break;
            }
            current = SemanticReachability::keep_reachable(&current, &rewritten);
        }
        current
    }

    /// 把 C_k 落成表达式：单读点内联，多读点绑定到最近公共支配块。
    fn materialize(
        method: &SemanticMethod,
        cells: &[(SemanticExpression, ExprRef)],
    ) -> SemanticMethod {
        let mut current = method.clone();
        for (shared, value) in cells {
            let SemanticExpressionKind::Local { id: local_id, .. } = &shared.kind else {
                continue;
            };
            let local_id = *local_id;
            let mut sites: Vec<i32> = Vec::new();
            let mut total = 0;
            for block in &current.blocks {
                let in_block: i32 = block
                    .statements
                    .iter()
                    .map(|statement| Self::count_reads(statement, local_id))
                    .sum();
                if in_block > 0 {
                    sites.push(block.id);
                    total += in_block;
                }
            }
            if total == 0 {
                continue;
            }
            if total == 1 {
                let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
                for block in &current.blocks {
                    if block.id != sites[0] {
                        continue;
                    }
                    let statements: Vec<SemanticStatement> = block
                        .statements
                        .iter()
                        .map(|statement| {
                            SemanticExpressionMap::map_statement(statement, &|expression: ExprRef| {
                                if matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) {
                                    value.clone()
                                } else {
                                    expression
                                }
                            })
                        })
                        .collect();
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            statements,
                            block.exception_successors.clone(),
                        ),
                    );
                }
                current = SemanticReachability::keep_reachable(&current, &rewritten);
                continue;
            }
            let home = Self::common_dominator(&current, &sites);
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &current.blocks {
                if block.id != home {
                    continue;
                }
                let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
                let mut at = statements
                    .iter()
                    .position(|statement| Self::count_reads(statement, local_id) > 0)
                    .unwrap_or(statements.len());
                if at == statements.len() {
                    while at > 0 && Self::is_terminator(&statements[at - 1]) {
                        at -= 1;
                    }
                }
                let evidence = if statements.is_empty() {
                    value.evidence.clone()
                } else {
                    statements[at.min(statements.len() - 1)].evidence.clone()
                };
                statements.insert(
                    at,
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(shared.clone()),
                            value: value.clone(),
                        },
                        evidence,
                    },
                );
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
            current = SemanticReachability::keep_reachable(&current, &rewritten);
        }
        current
    }

    fn count_reads(statement: &SemanticStatement, local_id: i32) -> i32 {
        let mut count = 0;
        for root in SemanticExpressionWalk::roots(statement) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && Arc::ptr_eq(&root, target)
            {
                continue;
            }
            for node in SemanticExpressionWalk::all(Some(&root)) {
                if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                {
                    count += 1;
                }
            }
        }
        count
    }

    fn is_terminator(statement: &SemanticStatement) -> bool {
        matches!(
            statement.kind,
            SemanticStatementKind::Branch { .. }
                | SemanticStatementKind::ConditionalBranch { .. }
                | SemanticStatementKind::IndirectBranch { .. }
                | SemanticStatementKind::Return { .. }
                | SemanticStatementKind::Throw { .. }
        )
    }

    fn common_dominator(method: &SemanticMethod, sites: &[i32]) -> i32 {
        let dominators = SemanticDominators::compute(method);
        let candidates: Vec<i32> = method
            .blocks
            .iter()
            .map(|block| block.id)
            .filter(|id| sites.iter().all(|site| dominators.dominates(*id, *site)))
            .collect();
        for candidate in &candidates {
            if candidates
                .iter()
                .all(|other| dominators.dominates(*other, *candidate))
            {
                return *candidate;
            }
        }
        method.entry_block_id
    }
}

/// 一次折叠的安全检查所需的、不随候选集变化的事实（C# `FoldContext`）。
struct FoldContext {
    method: SemanticMethod,
    dominators: SemanticDominators,
    definitions: Definitions,
    all_definitions: IndexMap<i32, Vec<ExprRef>>,
    cell_values: IndexSet<String>,
    cell_locals: IndexMap<i32, ExprRef>,
    predecessors: IndexMap<i32, Vec<i32>>,
}

impl FoldContext {
    fn new(method: &SemanticMethod, cell_locals: &IndexMap<i32, ExprRef>) -> Self {
        let mut all_definitions: IndexMap<i32, Vec<ExprRef>> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                all_definitions.entry(*id).or_default().push(value.clone());
            }
        }
        let cell_values: IndexSet<String> = cell_locals
            .values()
            .map(|value| LambdaCacheCellFolding::canon(value))
            .collect();
        Self {
            method: method.clone(),
            dominators: SemanticDominators::compute(method),
            definitions: SemanticDefinitions::collect(method),
            all_definitions,
            cell_values,
            cell_locals: cell_locals.clone(),
            predecessors: SemanticFlow::predecessors(method, false, None),
        }
    }

    /// 沿单赋值定义展开后的规范形。
    fn canon(&self, expression: &ExprRef) -> String {
        let mut current = expression.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            if let Some(cell_value) = self.cell_locals.get(id) {
                current = cell_value.clone();
                break;
            }
            let Some(definition) = self.definitions.get(id) else {
                return format!("local#{}", id);
            };
            current = definition.clone();
        }
        LambdaCacheCellFolding::canon(&current)
    }

    fn is_cell_value(&self, expression: &ExprRef, depth: i32) -> bool {
        if self.cell_values.contains(&self.canon(expression)) {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && depth < 6
            && let Some(definitions) = self.all_definitions.get(id)
            && !definitions.is_empty()
        {
            return definitions
                .iter()
                .all(|definition| self.is_cell_value(definition, depth + 1));
        }
        false
    }

    fn is_hit_bookkeeping(&self, statement: &SemanticStatement, defined_in_dead: &[i32]) -> bool {
        match &statement.kind {
            SemanticStatementKind::Branch { .. } => true,
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                LambdaCacheCellFolding::is_pure(condition)
            }
            SemanticStatementKind::Assign { target, value } => {
                LambdaCacheCellFolding::is_pure(value)
                    && (self.is_cell_value(value, 0)
                        || matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if defined_in_dead.contains(id)))
            }
            _ => false,
        }
    }

    fn unsafe_branches(
        &self,
        folded: &SemanticMethod,
        candidates: &IndexMap<i32, (i32, khymics_core::evidence::EvidenceSet)>,
    ) -> IndexSet<i32> {
        let mut bad: IndexSet<i32> = IndexSet::new();
        let kept: IndexSet<i32> = folded.blocks.iter().map(|b| b.id).collect();
        let dead: IndexMap<i32, &SemanticBlock> = self
            .method
            .blocks
            .iter()
            .filter(|block| !kept.contains(&block.id))
            .map(|block| (block.id, block))
            .collect();

        // 未命中侧：只许簿记；记下它定义过的局部。
        let mut bad_dead: IndexSet<i32> = IndexSet::new();
        let mut defined_in_dead: IndexMap<i32, Vec<ExprRef>> = IndexMap::new();
        for block in dead.values() {
            for statement in block.statements.iter() {
                if !LambdaCacheCellFolding::is_bookkeeping(statement) {
                    LambdaCacheCellFolding::trace(&format!(
                        "丢弃的 B{} 里有非簿记语句：{:?}",
                        block.id, statement
                    ));
                    bad_dead.insert(block.id);
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    defined_in_dead.entry(*id).or_default().push(value.clone());
                }
            }
        }
        let defined_dead_ids: Vec<i32> = defined_in_dead.keys().copied().collect();

        // 命中侧：只许直落，以及给 E 值局部或未命中侧也定义过的局部的纯赋值。
        for (id, (target, _)) in candidates {
            if self
                .predecessors
                .get(target)
                .is_some_and(|preds| preds.len() > 1)
            {
                continue;
            }
            for block in self
                .method
                .blocks
                .iter()
                .filter(|item| self.dominators.dominates(*target, item.id))
            {
                if let Some(offending) = block
                    .statements
                    .iter()
                    .find(|statement| !self.is_hit_bookkeeping(statement, &defined_dead_ids))
                {
                    LambdaCacheCellFolding::trace(&format!(
                        "B{} 的判空不折：命中侧 B{} 有缓存以外的语句 {:?}",
                        id, block.id, offending
                    ));
                    bad.insert(*id);
                    break;
                }
            }
        }

        let violated = self.equivalence_violations(folded, &defined_in_dead, candidates);
        if !violated.is_empty() {
            LambdaCacheCellFolding::trace(&format!(
                "折后这些局部的读点到达定义与未命中侧不等价或未定义：{:?}",
                violated.iter().collect::<Vec<_>>()
            ));
        }

        if bad_dead.is_empty() && violated.is_empty() {
            return bad;
        }

        for (id, (target, _)) in candidates {
            let block = self
                .method
                .blocks
                .iter()
                .find(|b| b.id == *id)
                .expect("candidate block exists");
            let SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            } = &block.statements.last().unwrap().kind
            else {
                continue;
            };
            let dropped_edge = if *target == *true_block {
                *false_block
            } else {
                *true_block
            };
            let reach = LambdaCacheCellFolding::reachable_from(&self.method, dropped_edge);
            if reach.iter().any(|item| bad_dead.contains(item))
                || (!violated.is_empty()
                    && reach.iter().any(|item| {
                        dead.get(item).is_some_and(|dead_block| {
                            dead_block.statements.iter().any(|statement| {
                                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if violated.contains(id)))
                            })
                        })
                    }))
            {
                bad.insert(*id);
            }
        }

        if bad.is_empty() {
            // 无法归因：保守地全部撤销。
            bad.extend(candidates.keys().copied());
        }
        bad
    }

    fn equivalence_violations(
        &self,
        folded: &SemanticMethod,
        defined_in_dead: &IndexMap<i32, Vec<ExprRef>>,
        candidates: &IndexMap<i32, (i32, khymics_core::evidence::EvidenceSet)>,
    ) -> IndexSet<i32> {
        let mut violated: IndexSet<i32> = IndexSet::new();
        if defined_in_dead.is_empty() {
            return violated;
        }
        let mut through_cache: IndexMap<i32, bool> = IndexMap::new();
        let dead_canons: IndexMap<i32, IndexSet<String>> = defined_in_dead
            .iter()
            .map(|(id, values)| {
                (
                    *id,
                    values
                        .iter()
                        .filter(|value| {
                            !matches!(value.kind, SemanticExpressionKind::Unknown { .. })
                        })
                        .map(|value| self.canon(value))
                        .collect(),
                )
            })
            .collect();
        let tracked: IndexSet<i32> = defined_in_dead.keys().copied().collect();
        let reaching = TrackedReachingDefinitions::compute(folded, &tracked);
        for (local, definition, block) in reaching.reads_with_definitions() {
            let Some(definition) = definition else {
                violated.insert(*local);
                continue;
            };
            let through_branch = *through_cache.entry(*block).or_insert_with(|| {
                LambdaCacheCellFolding::reachable_from(folded, *block)
                    .iter()
                    .any(|item| candidates.contains_key(item))
            });
            if !dead_canons[local].is_empty()
                && !dead_canons[local].contains(&self.canon(definition))
                && through_branch
            {
                violated.insert(*local);
            }
        }
        violated
    }
}
