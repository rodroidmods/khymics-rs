//! Port of `Khymics.Decompiler/Semantics/CollectionAddFolding.cs` (4503 lines).
//!
//! 把内联的 `List<T>.Add` 收成一次调用。64 位 il2cpp 的布局与 `CollectionCountFolding` 相同：
//! `_items`@16、`_size`@24、`_version`@28。偏移必须配上「接收者是 List」，不能只凭 24/28 去猜。
//!
//! `Apply` 守卫（SelfCallGuard + SemanticDefUse.LostDefinitions）、`CollectListLocals`/
//! `HasListField`/`HasListParameter`、`UnmergeAddTails` 与 `FoldAll` 的同块折叠
//! （`TryFoldSameBlock`）已落地（`CollectListLocals` 调已落地的 Count 折叠）。
//! `FoldAll` 余臂已接线：`TryFoldSplit`（C# 793–891）+ `TryFindAddParts`（2072–2197）、
//! `TryFoldCapacity`（964–1155）+ `TryCapacityArm`/`ScanCapacityBlock`（1330–2030）、
//! `RefineAddedItems`（2344–2546）、`DropAbsorbedValueTypeMemcpy`（391–474）及附属
//! `SameAddItem`/`PreferValueItem`/`TryStackAnchor`/`IsFrameAddress` 等。
//! `TryReconstructAddedItem`（C# 3973–4183）与 `TryFinishAddedItem`（3706–3744，含
//! `WiderLaneParts` 4184+）已移植并接进 `TryCapacityArm`；重构内嵌的 `TrySliceWideLane`
//! 子臂经 `apply` 传入的 `Arc<dyn IInstanceFieldLookup>` 接线。
//! `SameArmExit` 的条件取反用本地 `negate_condition` 近似（C# 用 Structuring 的 Negate，
//! 结构化层未落地；semantics 层无共享 Negate 助手，各文件本地镜像并存）。
//! NOTE(port): `FactDbSemanticAdapters.IsBareTypeParameter` 以本地裸形参近似替代。
//! NOTE(port): `MethodInfoCallFolding.WithoutCompilerHiddenMethodInfo` 在 TryMemcpyOperands
//! 处未接线（取前三实参，隐藏参通常在末尾）。

use std::cell::RefCell;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::collection_count_folding::CollectionCountFolding;
use super::float_to_int_sentinel::FloatToIntSentinel;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, is_primitive_value_type};

pub struct CollectionAddFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct CollectionAddFolding;

const MAX_VALUE_TYPE_ADD_SPAN: i64 = 128;

/// 按块号借用的块表：`BlocksOf` 原来克隆全部块，这里只存引用。
#[derive(Clone)]
struct BlockMap<'a> {
    blocks: IndexMap<i32, &'a SemanticBlock>,
}

/// 列表接收者候选：局部按分支证据现拼，形参与字段与方法有关、只算一次。
struct ListReceiverCache {
    locals: Vec<(i32, Arc<str>, TypeKey)>,
    fixed: Vec<(Arc<SemanticExpression>, TypeKey)>,
}

impl<'a> BlockMap<'a> {
    fn get(&self, id: &i32) -> Option<&'a SemanticBlock> {
        self.blocks.get(id).copied()
    }

    fn contains_key(&self, id: &i32) -> bool {
        self.blocks.contains_key(id)
    }

    fn values(&self) -> impl Iterator<Item = &'a SemanticBlock> + '_ {
        self.blocks.values().copied()
    }
}

impl CollectionAddFolding {
    pub const LIST_ITEMS_OFFSET: i64 = 16;
    pub const LIST_SIZE_OFFSET: i64 = CollectionCountFolding::LIST_SIZE_OFFSET;
    pub const LIST_VERSION_OFFSET: i64 = CollectionCountFolding::LIST_VERSION_OFFSET;
    pub const ARRAY_DATA_OFFSET: i64 = 32;

    /// C# `Apply(SemanticMethod, IInstanceFieldLookup?)`。`lookup` 以 `Arc`
    /// 持有，重构臂里的 `TrySliceWideLane`（C# 4032–4067）据此调用需要
    /// `Arc<dyn IInstanceFieldLookup>` 的 `AccessPathFolding::try_slice_value_to_fields`。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> CollectionAddFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::COLLECTION) {
            return CollectionAddFoldingResult {
                method,
                folded: 0,
            };
        }
        let (new_method, folded) =
            Self::apply_ref(&method, lookup.as_deref(), lookup.as_ref());
        let Some(new_method) = new_method else {
            return CollectionAddFoldingResult { method, folded: 0 };
        };
        if super::self_call_guard::SelfCallGuard::introduced(&method, &new_method) {
            return CollectionAddFoldingResult { method, folded: 0 };
        }
        // 折叠不许弄丢后面还在读的定义：丢了就整趟不收。
        let lost =
            super::semantic_def_use::SemanticDefUse::lost_definitions(&method, &new_method);
        if !lost.is_empty() {
            if crate::cached_env!("IL2CPP_TRACE_DEFUSE") == Some("1") {
                eprintln!(
                    "[add-defuse] {} 折叠会丢定义 {:?}，不收",
                    method.method, lost
                );
            }
            return CollectionAddFoldingResult { method, folded: 0 };
        }
        CollectionAddFoldingResult {
            method: new_method,
            folded,
        }
    }

    fn apply_ref(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        lookup_arc: Option<&Arc<dyn IInstanceFieldLookup>>,
    ) -> (Option<SemanticMethod>, i32) {
        let lists = Self::collect_list_locals(method);
        if lists.is_empty() && !Self::has_list_field_or_parameter(method) {
            return (None, 0);
        }
        let _ = MAX_VALUE_TYPE_ADD_SPAN;
        let direct = Self::fold_all(method, &lists, lookup, lookup_arc);
        // 抄回并着的快路径尾巴只为让 Add 认得出来：多折出 Add 才用抄过的那份。
        if let Some(unmerged) = Self::unmerge_add_tails(method, &lists) {
            let retried = Self::fold_all(&unmerged, &lists, lookup, lookup_arc);
            if retried.1 > direct.1 {
                return (retried.0, retried.1);
            }
        }
        direct
    }

    fn collect_list_locals(method: &SemanticMethod) -> IndexMap<i32, TypeKey> {
        let mut lists: IndexMap<i32, TypeKey> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                match &value.kind {
                    SemanticExpressionKind::NewObject { object_type, .. }
                        if Self::is_list(object_type) =>
                    {
                        lists.entry(*id).or_insert_with(|| object_type.clone());
                    }
                    SemanticExpressionKind::Field { .. } if matches!(&value.ty, TypeConstraint::ManagedReference { ty: Some(field_type), .. } if Self::is_list(field_type)) => {
                        if let TypeConstraint::ManagedReference {
                            ty: Some(field_type),
                            ..
                        } = &value.ty
                        {
                            lists.entry(*id).or_insert_with(|| field_type.clone());
                        }
                    }
                    _ => {}
                }
            }
        }

        let counted = CollectionCountFolding::apply_ref(method, None);
        let counted_method = counted.0.as_ref().unwrap_or(method);
        for statement in counted_method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                if let SemanticExpressionKind::Call {
                    method: Some(key),
                    receiver: Some(receiver),
                    ..
                } = &expression.kind
                    && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                    && Self::is_list(&key.declaring_type)
                {
                    lists
                        .entry(*id)
                        .or_insert_with(|| key.declaring_type.clone());
                }
                if let SemanticExpressionKind::NewObject { object_type, .. } = &expression.kind
                    && Self::is_list(object_type)
                    && let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    lists.entry(*id).or_insert_with(|| object_type.clone());
                }
            });
        }

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            match &value.kind {
                SemanticExpressionKind::Field { .. } if matches!(&value.ty, TypeConstraint::ManagedReference { ty: Some(ty), .. } if Self::is_list(ty)) => {
                    if let TypeConstraint::ManagedReference { ty: Some(ty), .. } = &value.ty {
                        lists.entry(*id).or_insert_with(|| ty.clone());
                    }
                }
                SemanticExpressionKind::Local { id: source_id, .. } => {
                    if let Some(copied) = lists.get(source_id).cloned() {
                        lists.entry(*id).or_insert(copied);
                    }
                }
                _ => {}
            }
        }

        lists
    }

    fn has_list_field_or_parameter(method: &SemanticMethod) -> bool {
        if method.parameters.iter().any(|parameter| {
            matches!(&parameter.ty, TypeConstraint::ManagedReference { ty: Some(ty), .. } if Self::is_list(ty))
        }) {
            return true;
        }
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| {
                SemanticExpressionWalk::any_statement(statement, &mut |expression| {
                    (matches!(&expression.kind, SemanticExpressionKind::Field { .. })
                        && Self::type_key_of(&expression.ty).is_some_and(|ty| Self::is_list(&ty)))
                        || (matches!(&expression.kind, SemanticExpressionKind::Parameter { .. })
                            && matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(ty), .. } if Self::is_list(ty)))
                })
            })
    }

    fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }

    pub fn is_list(ty: &TypeKey) -> bool {
        if !khymics_core::model::WellKnownBclMembers::is_bcl_collection(ty) {
            return false;
        }
        let mut name: &str = &ty.name;
        if let Some(plus) = name.rfind('+') {
            name = &name[plus + 1..];
        }
        if let Some(tick) = name.find('`') {
            if tick > 0 {
                name = &name[..tick];
            }
        }
        if let Some(open) = name.find('<') {
            if open > 0 {
                name = &name[..open];
            }
        }
        name == "List"
    }

    fn fold_all(
        method: &SemanticMethod,
        lists: &IndexMap<i32, TypeKey>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        lookup_arc: Option<&Arc<dyn IInstanceFieldLookup>>,
    ) -> (Option<SemanticMethod>, i32) {
        let mut definitions = Self::list_definitions(method);
        super::writeback_folding::remember_field_addresses(&method, &mut definitions);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        let mut consumed: IndexSet<(i32, usize)> = IndexSet::new();
        // 块表、列表接收者候选都只跟方法有关：算一次，别在每个候选块上重走全方法。
        let blocks = Self::blocks_of(&method);
        let incoming = Self::incoming_edges(&blocks);
        for block in &method.blocks {
            if let Some((new_block, count)) =
                Self::try_fold_same_block(block, lists, &definitions, &mut consumed, lookup)
            {
                rewritten.insert(block.id, new_block);
                folded += count;
            }
        }
        for block in &method.blocks {
            if rewritten.contains_key(&block.id) {
                continue;
            }
            if let Some((split_blocks, count)) = Self::try_fold_split(
                &method,
                block,
                lists,
                &definitions,
                &mut consumed,
                lookup,
                &blocks,
            ) {
                for (id, next) in split_blocks {
                    rewritten.insert(id, next);
                }
                folded += count;
            }
        }
        let mut receiver_cache: Option<ListReceiverCache> = None;
        for block in &method.blocks {
            if rewritten.contains_key(&block.id) {
                continue;
            }
            let receivers = receiver_cache
                .get_or_insert_with(|| Self::list_receiver_cache(lists, &method));
            if let Some((capacity_blocks, count)) = Self::try_fold_capacity(
                &method,
                block,
                lists,
                &definitions,
                &mut consumed,
                lookup,
                lookup_arc,
                &blocks,
                &incoming,
                receivers,
            ) {
                for (id, next) in capacity_blocks {
                    rewritten.insert(id, next);
                }
                folded += count;
            }
        }
        // C# 296–304：折完先 RefineAddedItems 再 DropVersionBeforeAdd、DropAbsorbedValueTypeMemcpy。
        let mut current: Option<SemanticMethod> = if folded == 0 {
            None
        } else {
            Some(Self::refine_added_items(
                SemanticReachability::keep_reachable(method, &rewritten),
                lookup,
            ))
        };
        let (versioned, dropped_version) =
            Self::drop_version_before_add(current.as_ref().unwrap_or(method));
        if let Some(versioned) = versioned {
            current = Some(versioned);
        }
        let (trimmed, dropped_memcpy) = Self::drop_absorbed_value_type_memcpy(
            current.as_ref().unwrap_or(method),
            lookup,
        );
        if let Some(trimmed) = trimmed {
            current = Some(trimmed);
        }
        (current, folded + dropped_version + dropped_memcpy)
    }

    /// 同一块内 `_version++`、`_size++` 与写槽三件齐了就是一次 `list.Add(item)`。
    fn try_fold_same_block(
        block: &SemanticBlock,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        consumed: &mut IndexSet<(i32, usize)>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<(SemanticBlock, i32)> {
        let mut version: Option<usize> = None;
        let mut size: Option<usize> = None;
        let mut item: Option<usize> = None;
        let mut added: Option<Arc<SemanticExpression>> = None;
        let mut list_type: Option<TypeKey> = None;
        let mut receiver: Option<Arc<SemanticExpression>> = None;

        for (index, statement) in block.statements.iter().enumerate() {
            let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind else {
                continue;
            };
            let Some((value, leftover, destination, offset)) =
                Self::try_parse_store(statement, definitions)
            else {
                continue;
            };

            if let SemanticExpressionKind::Local { id, .. } = &destination.kind
                && let Some(ty) = lists.get(id)
            {
                if offset == Self::LIST_VERSION_OFFSET && Self::is_increment(&value, definitions) {
                    version = Some(index);
                    list_type = Some(ty.clone());
                    receiver = Some(destination.clone());
                } else if offset == Self::LIST_SIZE_OFFSET
                    && Self::is_increment(&value, definitions)
                {
                    size = Some(index);
                }
                continue;
            }

            if Self::is_array_data_store(offset, &destination, lists, Some(definitions))
                && let Some(reconstructed) =
                    Self::try_item_value(&value, leftover.as_ref(), definitions)
            {
                item = Some(index);
                added = Some(reconstructed);
            }
        }

        let (version_index, size_index, item_index, added, known_list, receiver) =
            (version?, size?, item?, added?, list_type?, receiver?);
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
        for (index, statement) in block.statements.iter().enumerate() {
            if index == version_index {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Self::add_call(
                            &known_list,
                            &receiver,
                            &added,
                            &statement.evidence,
                            lookup,
                        ),
                    },
                    evidence: statement.evidence.clone(),
                });
                consumed.insert((block.id, index));
                continue;
            }
            if index == size_index || index == item_index {
                consumed.insert((block.id, index));
                continue;
            }
            statements.push(statement.clone());
        }

        Some((
            SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            },
            1,
        ))
    }

    /// 容量两臂已经收成 `Add` 之后，同一接收者上的 `_version++` 常还留在前一条。删掉。
    fn drop_version_before_add(method: &SemanticMethod) -> (Option<SemanticMethod>, i32) {
        let definitions = Self::list_definitions(method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut dropped = 0;
        for block in &method.blocks {
            // 没有可能是版本号写的语句时整块跳过：不克隆定义表。
            let has_candidate = block.statements.iter().any(|statement| match &statement.kind {
                SemanticStatementKind::StoreIntrinsic { .. } => true,
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Field { key, .. } => {
                        matches!(key.name.as_ref(), "_size" | "_version" | "Count")
                    }
                    SemanticExpressionKind::ArrayElement { .. } => true,
                    _ => false,
                },
                _ => false,
            });
            if !has_candidate {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            // 一串内联 Add 的版本号常落在 φ 合并过的同一个局部上：按块内到达定义看这次写的是不是 +1。
            // （C# 用 DefinitionOverlay 视图；这里逐块物化等价的合并表。）
            let mut view: IndexMap<i32, Arc<SemanticExpression>> = definitions.clone();
            for (index, statement) in block.statements.iter().enumerate() {
                let add_receiver = Self::try_add_after(&block.statements, index);
                if let Some(receiver) = add_receiver
                    && Self::is_version_bump(statement, &receiver, &view)
                {
                    dropped += 1;
                    changed = true;
                    continue;
                }
                statements.push(statement.clone());
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    view.insert(*id, value.clone());
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        let block_refs: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        for block in &method.blocks {
            let current = rewritten.get(&block.id).unwrap_or(block);
            let Some(target) = Self::terminator_target(current) else {
                continue;
            };
            let Some(successor) = rewritten
                .get(&target)
                .or_else(|| block_refs.get(&target).copied())
            else {
                continue;
            };
            let Some(action) = Self::try_first_action(successor) else {
                continue;
            };
            let Some(receiver) = Self::try_add_receiver(&action) else {
                continue;
            };
            let Some(last) = Self::last_action_index(current) else {
                continue;
            };
            if !Self::is_version_bump(&current.statements[last], &receiver, &definitions) {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = current.statements.to_vec();
            statements.remove(last);
            rewritten.insert(
                current.id,
                SemanticBlock {
                    id: current.id,
                    statements: Arc::from(statements),
                    exception_successors: current.exception_successors.clone(),
                },
            );
            dropped += 1;
        }

        if rewritten.is_empty() {
            (None, dropped)
        } else {
            (
                Some(SemanticReachability::keep_reachable(method, &rewritten)),
                dropped,
            )
        }
    }

    fn try_add_after(
        statements: &[SemanticStatement],
        version_index: usize,
    ) -> Option<Arc<SemanticExpression>> {
        for statement in statements.iter().skip(version_index + 1) {
            if let Some(receiver) = Self::try_add_receiver(statement) {
                return Some(receiver);
            }
            if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }))
            {
                continue;
            }
            return None;
        }
        None
    }

    fn try_add_receiver(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        match &value.kind {
            SemanticExpressionKind::Call {
                display_name,
                receiver: Some(receiver),
                ..
            } if display_name.as_ref() == "Add" => Some(receiver.clone()),
            _ => None,
        }
    }

    fn try_first_action(block: &SemanticBlock) -> Option<SemanticStatement> {
        block
            .statements
            .iter()
            .find(|statement| {
                !matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }))
            })
            .cloned()
    }

    fn last_action_index(block: &SemanticBlock) -> Option<usize> {
        let mut end = block.statements.len();
        if end > 0
            && matches!(
                block.statements[end - 1].kind,
                SemanticStatementKind::Branch { .. }
            )
        {
            end -= 1;
        }
        (0..end).rev().find(|index| {
            !matches!(&block.statements[*index].kind, SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }))
        })
    }

    fn terminator_target(block: &SemanticBlock) -> Option<i32> {
        match block.statements.last().map(|stmt| &stmt.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => Some(*target_block),
            _ => None,
        }
    }

    fn is_version_bump(
        statement: &SemanticStatement,
        receiver: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            && let Some((value, _, destination, offset)) =
                Self::try_parse_store(statement, definitions)
            && offset == Self::LIST_VERSION_OFFSET
            && Self::is_increment(&value, definitions)
            && Self::same_list_receiver(&destination, receiver, Some(definitions))
        {
            return true;
        }
        Self::try_folded_list_mutation(statement, receiver, definitions).is_some_and(
            |(value, offset, _)| {
                offset == Self::LIST_VERSION_OFFSET && Self::is_increment(&value, definitions)
            },
        )
    }

    fn try_folded_list_mutation(
        statement: &SemanticStatement,
        receiver: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, i64, Arc<SemanticExpression>)> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        match &target.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(field_receiver),
                ..
            } if Self::same_list_receiver(field_receiver, receiver, Some(definitions))
                && matches!(key.name.as_ref(), "_size" | "_version" | "Count") =>
            {
                let offset = if matches!(key.name.as_ref(), "_size" | "Count") {
                    Self::LIST_SIZE_OFFSET
                } else {
                    Self::LIST_VERSION_OFFSET
                };
                Some((value.clone(), offset, receiver.clone()))
            }
            SemanticExpressionKind::ArrayElement { array, .. }
                if Self::is_items_array(array, receiver, definitions) =>
            {
                Some((value.clone(), Self::ARRAY_DATA_OFFSET, array.clone()))
            }
            _ => None,
        }
    }

    fn is_items_array(
        array: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current: &SemanticExpression = array.as_ref();
        let mut seen: Vec<i32> = Vec::new();
        loop {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            if seen.contains(id) {
                break;
            }
            seen.push(*id);
            let Some(next) = definitions.get(id) else {
                break;
            };
            current = next.as_ref();
        }
        matches!(&current.kind, SemanticExpressionKind::Field { key, receiver: Some(field_receiver), .. }
            if key.name.as_ref() == "_items"
                && Self::same_list_receiver(field_receiver, receiver, Some(definitions)))
    }

    /// 同一个 List：SameReceiver，或顺着定义看过去之后相同。
    fn same_list_receiver(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> bool {
        Self::same_receiver(left, right)
            || definitions.is_some_and(|defs| {
                Self::same_receiver(
                    Self::stable_alias(left.as_ref(), defs),
                    Self::stable_alias(right.as_ref(), defs),
                )
            })
    }

    fn try_parse_store(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Option<Arc<SemanticExpression>>,
        Arc<SemanticExpression>,
        i64,
    )> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        let try_const = |expr: &SemanticExpression| SemanticConstants::try_int64(expr);
        let (value, leftover, destination, offset): (
            Arc<SemanticExpression>,
            Option<Arc<SemanticExpression>>,
            Arc<SemanticExpression>,
            i64,
        ) = match (name.as_ref(), arguments.len()) {
            ("store.unknown", 3) => (
                Arc::new(arguments[0].clone()),
                None,
                Arc::new(arguments[1].clone()),
                try_const(&arguments[2])?,
            ),
            ("store.unknown", 2) => (
                Arc::new(arguments[0].clone()),
                None,
                Arc::new(arguments[1].clone()),
                0,
            ),
            ("store.compound", 4) => (
                Arc::new(arguments[0].clone()),
                Some(Arc::new(arguments[1].clone())),
                Arc::new(arguments[2].clone()),
                try_const(&arguments[3])?,
            ),
            // str Xt, [Xn, #imm] 常是 3 实参 (value, dest, offset)。
            // stp 两路不带位移才是 (value, leftover, dest)。
            ("store.compound", 3) => {
                if let Some(off) = try_const(&arguments[2]) {
                    (
                        Arc::new(arguments[0].clone()),
                        None,
                        Arc::new(arguments[1].clone()),
                        off,
                    )
                } else {
                    (
                        Arc::new(arguments[0].clone()),
                        Some(Arc::new(arguments[1].clone())),
                        Arc::new(arguments[2].clone()),
                        0,
                    )
                }
            }
            _ => return None,
        };

        let (destination, offset) = if let Some((owner, extra)) =
            super::writeback_folding::try_peel_field_address(&destination, definitions)
        {
            (owner, offset + extra)
        } else if let Some(field) =
            super::writeback_folding::try_known_collection_field(&destination, definitions)
            && let SemanticExpressionKind::Field {
                key,
                receiver: Some(field_receiver),
                ..
            } = &field.kind
            && let Some(extra) = super::writeback_folding::try_known_instance_offset(key)
        {
            (field_receiver.clone(), offset + extra)
        } else {
            (destination, offset)
        };

        Some((value, leftover, destination, offset))
    }

    /// 值类型元素的 Add 常是 stp 两个寄存器。两半若来自同一次 load.compound / 元组，整段就是那个元素。
    fn try_item_value(
        value: &Arc<SemanticExpression>,
        leftover: Option<&Arc<SemanticExpression>>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let Some(leftover) = leftover else {
            return Some(value.clone());
        };
        Self::try_compound_parent(value, leftover, definitions)
    }

    fn try_compound_parent(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let (first, first_index) = Self::try_compound_part(left, definitions)?;
        let (second, second_index) = Self::try_compound_part(right, definitions)?;
        if first_index == second_index {
            return None;
        }
        if !FloatToIntSentinel::same_value(
            &SemanticDefinitions::deref(&first, definitions),
            &SemanticDefinitions::deref(&second, definitions),
        ) {
            return None;
        }
        Some(
            if matches!(first.kind, SemanticExpressionKind::Local { .. }) {
                first
            } else {
                SemanticDefinitions::deref(&first, definitions)
            },
        )
    }

    fn try_compound_part(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return None;
        }
        let index = SemanticConstants::try_int64(&arguments[1])?;
        Some((Arc::new(arguments[0].clone()), index))
    }

    fn is_array_data_store(
        offset: i64,
        destination: &Arc<SemanticExpression>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> bool {
        offset == Self::ARRAY_DATA_OFFSET
            || (offset == 0
                && (matches!(&destination.kind, SemanticExpressionKind::Binary { operator, left, right }
                        if matches!(operator.as_ref(), "+" | "add")
                            && (Self::is_array_base(left, lists) || Self::is_array_base(right, lists)))
                    || definitions.is_some_and(|defs| {
                        Self::try_array_element_pointer(destination, lists, defs)
                    })))
    }

    fn is_array_base(expression: &SemanticExpression, lists: &IndexMap<i32, TypeKey>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Field { key, .. } => {
                matches!(key.name.as_ref(), "_items" | "_array")
            }
            SemanticExpressionKind::Local { id, .. } => !lists.contains_key(id),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown" && arguments.len() >= 2 => {
                SemanticConstants::try_int64(&arguments[1]) == Some(Self::LIST_ITEMS_OFFSET)
            }
            _ => false,
        }
    }

    fn try_array_element_pointer(
        destination: &Arc<SemanticExpression>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        Self::try_array_root(destination, lists, definitions).is_some()
    }

    fn try_array_root(
        expression: &Arc<SemanticExpression>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current =
            Self::peel_conversions(&SemanticDefinitions::deref(expression, definitions));
        for _depth in 0..6 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
                && !Arc::ptr_eq(definition, &current)
            {
                current =
                    Self::peel_conversions(&SemanticDefinitions::deref(definition, definitions));
                continue;
            }
            if Self::is_array_base(&current, lists) {
                return Some(current.clone());
            }
            match &current.kind {
                SemanticExpressionKind::ArrayElement { array, .. } => {
                    current =
                        Self::peel_conversions(&SemanticDefinitions::deref(array, definitions));
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add") => {
                    let side = Self::prefer_array_side(left, right, definitions);
                    current =
                        Self::peel_conversions(&SemanticDefinitions::deref(&side, definitions));
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "ToPointer" | "to.pointer"
                ) && !arguments.is_empty() =>
                {
                    current = Self::peel_conversions(&SemanticDefinitions::deref(
                        &Arc::new(arguments[0].clone()),
                        definitions,
                    ));
                }
                SemanticExpressionKind::Call {
                    display_name,
                    arguments,
                    ..
                } if matches!(display_name.as_ref(), "ToPointer" | "to.pointer")
                    && !arguments.is_empty() =>
                {
                    current = Self::peel_conversions(&SemanticDefinitions::deref(
                        &Arc::new(arguments[0].clone()),
                        definitions,
                    ));
                }
                _ => return None,
            }
        }
        None
    }

    fn prefer_array_side(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let peeled_right = Self::peel_conversions(&SemanticDefinitions::deref(right, definitions));
        let peeled_left = Self::peel_conversions(&SemanticDefinitions::deref(left, definitions));
        if Self::is_scaled_index(&peeled_right)
            || SemanticConstants::try_int64(&peeled_right).is_some()
        {
            return left.clone();
        }
        if Self::is_scaled_index(&peeled_left)
            || SemanticConstants::try_int64(&peeled_left).is_some()
        {
            return right.clone();
        }
        left.clone()
    }

    fn is_scaled_index(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "<<" | "*" | "mul" | "lsl"))
    }

    fn is_increment(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::peel_conversions(&SemanticDefinitions::deref(expression, definitions));
        matches!(&current.kind, SemanticExpressionKind::Binary { operator, left, right }
            if matches!(operator.as_ref(), "+" | "add")
                && (Self::is_one(left) || Self::is_one(right)))
    }

    fn is_one(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(1)
    }

    /// il2cpp 把 `_size + 1` 收成 64 位加再截回 32 位。剥掉转换才认得出递推。
    fn peel_conversions(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Call {
                    display_name,
                    arguments,
                    ..
                } if matches!(
                    display_name.as_ref(),
                    "FromPointer" | "ToPointer" | "from.pointer" | "to.pointer"
                ) && !arguments.is_empty() =>
                {
                    current = Arc::new(arguments[0].clone());
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "FromPointer" | "ToPointer" | "from.pointer" | "to.pointer"
                ) && !arguments.is_empty() =>
                {
                    current = Arc::new(arguments[0].clone());
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "truncate"
                            | "zero_extend"
                            | "sign_extend"
                            | "float_convert"
                            | "int_convert"
                            | "uint_convert"
                            | "cast"
                            | "as"
                            | "conv"
                    ) =>
                {
                    current = operand.clone();
                }
                _ => return current,
            }
        }
        current
    }

    /// 定义表（Collect），再补上 φ 汇合出来、顺着表看过去都是同一个只经形参/静态往下读字段的局部。
    /// 按地址交出去（by-ref 实参）的局部之后的值由被调方定，不补。
    fn list_definitions(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut definitions = SemanticDefinitions::collect(method);
        let mut merged: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut handed_out: IndexSet<i32> = IndexSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !definitions.contains_key(id)
            {
                merged.entry(*id).or_default().push(value.clone());
            }
            SemanticExpressionWalk::for_each_statement(statement, &mut |call| {
                let SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } = &call.kind
                else {
                    return;
                };
                for (slot, argument) in arguments.iter().enumerate() {
                    if slot < parameter_types.len()
                        && matches!(parameter_types[slot], TypeConstraint::ManagedByRef { .. })
                        && let SemanticExpressionKind::Local { id, .. } = &argument.kind
                    {
                        handed_out.insert(*id);
                    }
                }
            });
        }

        // 汇合的局部可能又来自另一次汇合：定下一个再看一遍，直到不动。
        let mut changed = true;
        while changed {
            changed = false;
            let ids: Vec<i32> = merged.keys().copied().collect();
            for id in ids {
                if handed_out.contains(&id) {
                    continue;
                }
                let folded = {
                    let Some(values) = merged.get(&id) else {
                        continue;
                    };
                    let roots: Vec<&SemanticExpression> = values
                        .iter()
                        .map(|value| Self::stable_alias(value.as_ref(), &definitions))
                        .collect();
                    if let SemanticExpressionKind::Field { .. } = &roots[0].kind
                        && Self::read_from_parameter_or_static(roots[0])
                        && roots
                            .iter()
                            .all(|other| Self::same_receiver(other, roots[0]))
                    {
                        Some(Arc::new(roots[0].clone()))
                    } else {
                        None
                    }
                };
                if let Some(root) = folded {
                    definitions.insert(id, root);
                    merged.shift_remove(&id);
                    changed = true;
                }
            }
        }

        definitions
    }

    fn read_from_parameter_or_static(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::read_from_parameter_or_static(receiver),
            _ => false,
        }
    }

    /// 同一个 List：SameReceiver，或顺着只赋值一次、存的是字段/形参/另一个局部的局部看过去之后相同。
    fn stable_alias<'a>(
        expression: &'a SemanticExpression,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
    ) -> &'a SemanticExpression {
        let mut current = Self::peel_conversions_ref(expression);
        let mut seen: Vec<i32> = Vec::new();
        loop {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            if seen.contains(id) {
                break;
            }
            seen.push(*id);
            let Some(defined) = definitions.get(id) else {
                break;
            };
            let peeled = Self::peel_conversions_ref(defined.as_ref());
            if !matches!(
                peeled.kind,
                SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
            ) {
                break;
            }
            current = peeled;
        }
        current
    }

    /// 借用的 `peel_conversions`：不分配新 `Arc`。
    fn peel_conversions_ref<'a>(expression: &'a SemanticExpression) -> &'a SemanticExpression {
        let mut current = expression;
        for _ in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Call {
                    display_name,
                    arguments,
                    ..
                } if matches!(
                    display_name.as_ref(),
                    "FromPointer" | "ToPointer" | "from.pointer" | "to.pointer"
                ) && !arguments.is_empty() =>
                {
                    current = &arguments[0];
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "FromPointer" | "ToPointer" | "from.pointer" | "to.pointer"
                ) && !arguments.is_empty() =>
                {
                    current = &arguments[0];
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "truncate"
                            | "zero_extend"
                            | "sign_extend"
                            | "float_convert"
                            | "int_convert"
                            | "uint_convert"
                            | "cast"
                            | "as"
                            | "conv"
                    ) =>
                {
                    current = operand.as_ref();
                }
                _ => return current,
            }
        }
        current
    }

    fn same_receiver(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    ..
                },
            ) => {
                ka.name == kb.name
                    && TypeKey::same_definition(&ka.declaring_type, &kb.declaring_type)
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_receiver(a, b),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// clang 把几次内联 Add 的快路径尾巴并成一块，各个调用点只剩 φ 拷贝跳板。
    /// 按前驱抄回去才能逐个折。只抄「写某个 List 局部的 `_size` 与一个数组元素、不含调用」
    /// 的直线尾块，且它的每个前驱都只是纯拷贝跳板；抄进去时把跳板上的拷贝代进尾块。
    fn unmerge_add_tails(
        method: &SemanticMethod,
        lists: &IndexMap<i32, TypeKey>,
    ) -> Option<SemanticMethod> {
        let mut predecessors: IndexMap<i32, Vec<&SemanticBlock>> = IndexMap::new();
        let mut conditional_targets: IndexSet<i32> = IndexSet::new();
        for block in &method.blocks {
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    predecessors
                        .entry(*target_block)
                        .or_default()
                        .push(block);
                }
                Some(SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                }) => {
                    conditional_targets.insert(*true_block);
                    conditional_targets.insert(*false_block);
                }
                _ => {}
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut dropped: IndexSet<i32> = IndexSet::new();
        for tail in &method.blocks {
            if tail.id == method.entry_block_id
                || !tail.exception_successors.is_empty()
                || conditional_targets.contains(&tail.id)
            {
                continue;
            }
            let Some(hops) = predecessors.get(&tail.id) else {
                continue;
            };
            if hops.len() < 2
                || hops.iter().any(|hop| {
                    hop.id == tail.id || rewritten.contains_key(&hop.id) || !Self::is_copy_hop(hop)
                })
                || !(Self::is_add_tail(tail, lists) || Self::is_resize_tail(tail))
            {
                continue;
            }
            let hops = hops.clone();

            for &hop in &hops {
                let mut copies: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
                for statement in hop.statements[..hop.statements.len() - 1].iter() {
                    // IsCopyHop 保证这些都是给局部的赋值。
                    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                        continue;
                    };
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        continue;
                    };
                    let substituted =
                        SemanticExpressionMap::map(value.clone(), &|expr: Arc<
                            SemanticExpression,
                        >| {
                            Self::substitute_local(&expr, &copies)
                        });
                    copies.insert(*id, substituted);
                }

                let mut merged: Vec<SemanticStatement> =
                    hop.statements[..hop.statements.len() - 1].to_vec();
                for tail_stmt in tail.statements.iter() {
                    // 仅替换读位置，绝不改写赋值左值；尾巴中对某局部重新赋值后停止沿用旧拷贝。
                    merged.push(SemanticExpressionMap::map_reads_without_written(
                        tail_stmt,
                        &|expr: Arc<SemanticExpression>| Self::substitute_local(&expr, &copies),
                    ));
                    if let SemanticStatementKind::Assign { target, .. } = &tail_stmt.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        copies.shift_remove(id);
                    }
                }

                rewritten.insert(
                    hop.id,
                    SemanticBlock {
                        id: hop.id,
                        statements: Arc::from(merged),
                        exception_successors: hop.exception_successors.clone(),
                    },
                );
            }

            dropped.insert(tail.id);
        }

        if rewritten.is_empty() {
            return None;
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            if !dropped.contains(&block.id) {
                result.add_block(
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone()),
                );
            }
        }
        result.copy_metadata_from(method, true);
        Some(result)
    }

    fn substitute_local(
        expression: &Arc<SemanticExpression>,
        copies: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(value) = copies.get(id)
        {
            value.clone()
        } else {
            expression.clone()
        }
    }

    /// 跳板：只有给局部的纯拷贝（局部 / 形参 / 常量），以直跳收尾。
    fn is_copy_hop(block: &SemanticBlock) -> bool {
        block.exception_successors.is_empty()
            && block.statements.len() >= 2
            && matches!(
                block.statements.last().unwrap().kind,
                SemanticStatementKind::Branch { .. }
            )
            && block.statements[..block.statements.len() - 1].iter().all(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(value.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Constant { .. }))
            })
    }

    /// 慢路径尾巴：几次内联 Add 共用的一块 `AddWithResize(φ)`（之后可有给局部的赋值），以直跳或 return 收尾。
    fn is_resize_tail(block: &SemanticBlock) -> bool {
        block.statements.len() >= 2
            && matches!(
                block.statements.last().unwrap().kind,
                SemanticStatementKind::Branch { .. } | SemanticStatementKind::Return { .. }
            )
            && matches!(&block.statements[0].kind, SemanticStatementKind::Expression { value }
                if matches!(&value.kind, SemanticExpressionKind::Call { display_name, .. } if display_name.as_ref() == "AddWithResize"))
            && block.statements[1..block.statements.len() - 1]
                .iter()
                .all(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }))
                })
    }

    /// 快路径尾巴：至多四句，写某个 List 局部的 `_size` 和一个数组元素，没有调用，以直跳收尾。
    fn is_add_tail(block: &SemanticBlock, lists: &IndexMap<i32, TypeKey>) -> bool {
        (3..=5).contains(&block.statements.len())
            && matches!(
                block.statements.last().unwrap().kind,
                SemanticStatementKind::Branch { .. }
            )
            && block.statements[..block.statements.len() - 1]
                .iter()
                .all(|statement| matches!(statement.kind, SemanticStatementKind::Assign { .. }))
            && !block.statements.iter().any(|statement| {
                SemanticExpressionWalk::any_statement(statement, &mut |expression| {
                    matches!(expression.kind, SemanticExpressionKind::Call { .. })
                        || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
                })
            })
            && block.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Field { key, receiver: Some(receiver), .. }
                        if key.name.as_ref() == "_size"
                            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if lists.contains_key(id))))
            })
            && block.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. }))
            })
    }

    pub fn add_call(
        list_type: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        item: &SemanticExpression,
        evidence: &EvidenceSet,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Arc<SemanticExpression> {
        let added = Self::typed_item(list_type, item, lookup);
        // Add(T item) 按值收：元素类型不知道（共享泛型的 List`1）时也按实参自己的类型写明。
        let parameters: Vec<TypeConstraint> = if list_type.generic_arguments.len() == 1 {
            vec![Self::bind_element(
                &list_type.generic_arguments[0],
                &added.ty,
                evidence,
                lookup,
            )]
        } else {
            vec![added.ty.clone()]
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(list_type.clone(), "Add")),
                display_name: Arc::from("Add"),
                receiver: Some(receiver.clone()),
                arguments: Arc::from(vec![added]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(parameters),
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            ty: TypeConstraint::ManagedValue {
                ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    /// `List<T>.Add` 的元素类型就是 T。栈上构造收不齐泛型实参时，用接收者已经实例化好的 T 补上。
    fn typed_item(
        list_type: &TypeKey,
        item: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        if list_type.generic_arguments.len() != 1
            || Self::keeps_scalar_type(item, &list_type.generic_arguments[0], lookup)
        {
            return item.clone();
        }
        Self::retype_to(item, &list_type.generic_arguments[0], lookup)
    }

    fn keeps_scalar_type(
        item: &SemanticExpression,
        element: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let is_integer_local = matches!(&item.ty, TypeConstraint::Integer { .. })
            && matches!(item.kind, SemanticExpressionKind::Local { .. });
        (is_integer_local
            && lookup.is_some_and(|l| {
                l.find_instance_field_by_name(element, "value__", None)
                    .is_some()
            }))
            || (matches!(&item.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
                && matches!(item.kind, SemanticExpressionKind::Local { .. })
                && lookup.is_some_and(|l| {
                    l.is_value_type(element, None) == Some(true)
                        && l.unboxed_instance_size(element, None)
                            .is_some_and(|size| size > 4)
                }))
            || (matches!(&item.ty, TypeConstraint::ManagedValue { ty: held, .. }
                if !TypeKey::same_definition(held, element))
                && matches!(item.kind, SemanticExpressionKind::Local { .. }))
    }

    fn retype_to(
        item: &SemanticExpression,
        element: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let ty = Self::bind_element(element, &item.ty, &item.evidence, lookup);
        match &item.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } if TypeKey::same_definition(object_type, element) => SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: element.clone(),
                    arguments: arguments.clone(),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty,
                evidence: item.evidence.clone(),
            },
            SemanticExpressionKind::Local {
                id,
                preferred_name,
                ssa_identity,
            } => SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *id,
                    preferred_name: preferred_name.clone(),
                    ssa_identity: *ssa_identity,
                },
                ty,
                evidence: item.evidence.clone(),
            },
            _ => item.clone(),
        }
    }

    /// 实参还没类型时，T 是类就得是引用：落成 `val RFShard`，之后按无对象头的值布局解。
    fn bind_element(
        element: &TypeKey,
        current: &TypeConstraint,
        evidence: &EvidenceSet,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        if matches!(current, TypeConstraint::ManagedReference { .. })
            || Self::is_reference_type(element, lookup)
        {
            TypeConstraint::ManagedReference {
                ty: Some(element.clone()),
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedValue {
                ty: element.clone(),
                evidence: evidence.clone(),
            }
        }
    }

    /// List<T> 的 T 按 metadata 是引用类型（类、接口、数组、字符串）。
    fn is_reference_type(ty: &TypeKey, lookup: Option<&dyn IInstanceFieldLookup>) -> bool {
        khymics_core::ir::ManagedArrayType::is_array_key(ty)
            || lookup.is_some_and(|l| l.is_value_type(ty, None) == Some(false))
    }

    /// List<T> 的 T 按值整颗进寄存器：引用类型、基元与枚举、一个寄存器放得下的结构体。
    #[allow(dead_code)]
    fn element_by_value(list_type: &TypeKey, lookup: Option<&dyn IInstanceFieldLookup>) -> bool {
        Self::reference_element(list_type, lookup)
            || (list_type.generic_arguments.len() == 1
                && (is_primitive_value_type(&list_type.generic_arguments[0])
                    || lookup.is_some_and(|l| {
                        l.find_instance_field_by_name(
                            &list_type.generic_arguments[0],
                            "value__",
                            None,
                        )
                        .is_some()
                    })
                    || lookup.is_some_and(|l| {
                        l.unboxed_instance_size(&list_type.generic_arguments[0], None)
                            .is_some_and(|size| size > 0 && size <= 8)
                    })))
    }

    fn reference_element(list_type: &TypeKey, lookup: Option<&dyn IInstanceFieldLookup>) -> bool {
        list_type.generic_arguments.len() == 1
            && Self::is_reference_type(&list_type.generic_arguments[0], lookup)
    }
    // ---- 以下为 FoldAll 分叉臂 / 容量两臂及 RefineAddedItems / DropAbsorbedValueTypeMemcpy ----
    // C# 对照行：TryFoldSplit 793–891、TryFindAddParts 2072–2197、TryFoldCapacity 964–1155、
    // TryCapacityArm 1330–1481、ScanCapacityBlock 1799–2030、PiecewiseSource 1487–1528、
    // TryReconstructAddedItem 3973–4183、TryFinishAddedItem 3706–3744（已移植，
    // 含内嵌 TrySliceWideLane 子臂）、
    // RefineAddedItems 2344–2395、DropAbsorbedValueTypeMemcpy 391–474。

    fn blocks_of(method: &SemanticMethod) -> BlockMap<'_> {
        BlockMap {
            blocks: method.blocks.iter().map(|b| (b.id, b)).collect(),
        }
    }

    fn successors(block: &SemanticBlock) -> Vec<i32> {
        match block.statements.last().map(|s| &s.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => vec![*target_block],
            Some(SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            }) => vec![*true_block, *false_block],
            _ => Vec::new(),
        }
    }

    fn covering_handlers(
        method: &SemanticMethod,
        block: &SemanticBlock,
        removed_from: &IndexSet<i32>,
    ) -> Arc<[i32]> {
        if !block.exception_successors.is_empty() {
            return block.exception_successors.clone();
        }
        for other in &method.blocks {
            if removed_from.contains(&other.id) && !other.exception_successors.is_empty() {
                return other.exception_successors.clone();
            }
        }
        block.exception_successors.clone()
    }

    fn without_consumed(
        blocks: &BlockMap<'_>,
        block_id: i32,
        consumed: &IndexSet<(i32, usize)>,
    ) -> SemanticBlock {
        let original = blocks.get(&block_id).expect("block exists");
        let kept: Vec<SemanticStatement> = original
            .statements
            .iter()
            .enumerate()
            .filter(|(index, _)| !consumed.contains(&(block_id, *index)))
            .map(|(_, stmt)| stmt.clone())
            .collect();
        SemanticBlock {
            id: block_id,
            statements: Arc::from(kept),
            exception_successors: original.exception_successors.clone(),
        }
    }

    fn is_resize(
        statement: &SemanticStatement,
        receiver: &Arc<SemanticExpression>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(call_receiver),
            arguments,
            ..
        } = &value.kind
        else {
            return None;
        };
        if display_name.as_ref() != "AddWithResize" || arguments.len() != 1 {
            return None;
        }
        if !Self::same_list_receiver(call_receiver, receiver, definitions) {
            return None;
        }
        Some(Arc::new(arguments[0].clone()))
    }

    fn is_size_update(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        Self::is_increment(expression, definitions)
            || SemanticConstants::try_int64(&Self::peel_conversions(&SemanticDefinitions::deref(
                expression,
                definitions,
            )))
            .is_some_and(|size| size >= 1)
    }

    fn is_likely_write_barrier(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Expression { value }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "call.unknown" | "call.indirect" | "il2cpp.write_barrier")))
    }

    fn peel_arm_copies(
        expression: &Arc<SemanticExpression>,
        seen: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        let mut visited: IndexSet<i32> = IndexSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !visited.insert(*id) {
                break;
            }
            let Some(definition) = seen.get(id) else {
                break;
            };
            current = definition.clone();
        }
        current
    }

    fn root_of(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => current = receiver.clone(),
                SemanticExpressionKind::Field { receiver: None, .. } => return None,
                _ => return Some(current),
            }
        }
    }

    fn writes_into(statement: &SemanticStatement, local_id: i32) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => *id == local_id,
                SemanticExpressionKind::Field { .. } => Self::root_of(target)
                    .is_some_and(|root| matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)),
                _ => false,
            },
            SemanticStatementKind::StoreIntrinsic { arguments, .. } if arguments.len() >= 2 => {
                let destination = if arguments.len() >= 3 {
                    &arguments[arguments.len() - 2]
                } else {
                    &arguments[arguments.len() - 1]
                };
                let root = if matches!(destination.kind, SemanticExpressionKind::Field { .. }) {
                    Self::root_of(&Arc::new(destination.clone()))
                } else {
                    Some(Arc::new(destination.clone()))
                };
                root.is_some_and(|r| matches!(&r.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
            }
            _ => false,
        }
    }

    fn is_frame_address(
        address: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = Self::peel_conversions(&Arc::new(address.clone()));
        for _depth in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Local { preferred_name, .. }
                    if matches!(preferred_name.as_deref(), Some("sp") | Some("x29")) =>
                {
                    return true;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(defined) = definitions.get(id) else {
                        return false;
                    };
                    current = Self::peel_conversions(defined);
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                    && (Self::is_constant(left) || Self::is_constant(right)) =>
                {
                    current = if Self::is_constant(right) {
                        Self::peel_conversions(left)
                    } else {
                        Self::peel_conversions(right)
                    };
                }
                _ => return false,
            }
        }
        false
    }

    fn is_constant(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression).is_some()
    }

    fn copied_value_root(
        value: &Arc<SemanticExpression>,
        leftover: Option<&Arc<SemanticExpression>>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut root: Option<Arc<SemanticExpression>> = None;
        let pieces: Vec<&Arc<SemanticExpression>> = match leftover {
            Some(l) => vec![value, l],
            None => vec![value],
        };
        for piece in pieces {
            let read = Self::peel_conversions(&SemanticDefinitions::deref(piece, definitions));
            if !matches!(read.kind, SemanticExpressionKind::Field { .. }) {
                return None;
            }
            let candidate = Self::root_of(&read)?;
            if !matches!(candidate.ty, TypeConstraint::ManagedValue { .. })
                || !matches!(
                    candidate.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                )
            {
                return None;
            }
            if root.is_some_and(|r| !FloatToIntSentinel::same_value(&r, &candidate)) {
                return None;
            }
            root = Some(candidate);
        }
        root
    }

    fn items_element_array(
        field: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Field { .. } = &field.kind else {
            return None;
        };
        let root = Self::root_of(field)?;
        let SemanticExpressionKind::ArrayElement { array, .. } = &root.kind else {
            return None;
        };
        let peeled = Self::peel_conversions(&SemanticDefinitions::deref(array, definitions));
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(owner),
            ..
        } = &peeled.kind
        else {
            return None;
        };
        if key.name.as_ref() == "_items"
            && Self::same_list_receiver(owner, receiver, Some(definitions))
        {
            Some(array.clone())
        } else {
            None
        }
    }

    fn is_element_field_write(
        field: &Arc<SemanticExpression>,
        array_destination: Option<&Arc<SemanticExpression>>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let Some(array_destination) = array_destination else {
            return false;
        };
        let Some(root) = Self::root_of(field) else {
            return false;
        };
        let SemanticExpressionKind::ArrayElement { array, .. } = &root.kind else {
            return false;
        };
        Self::same_element_root(array, array_destination, lists, definitions)
    }

    fn same_element_root(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let Some(left_root) = Self::try_array_root(left, lists, definitions) else {
            return false;
        };
        let Some(right_root) = Self::try_array_root(right, lists, definitions) else {
            return false;
        };
        FloatToIntSentinel::same_value(&left_root, &right_root)
    }

    fn is_extra_element_store(
        offset: i64,
        destination: &Arc<SemanticExpression>,
        array_destination: Option<&Arc<SemanticExpression>>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        array_destination.is_some_and(|arr| {
            offset < MAX_VALUE_TYPE_ADD_SPAN
                && (FloatToIntSentinel::same_value(destination, arr)
                    || Self::same_element_root(destination, arr, lists, definitions))
        })
    }

    fn try_value_type_slot_copy(
        statement: &SemanticStatement,
        receiver: &Arc<SemanticExpression>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(
            name.as_ref(),
            "call.memcpy" | "memcpy" | "call.memmove" | "memmove"
        ) || arguments.len() < 3
        {
            return None;
        }
        let size = SemanticConstants::try_int64(&SemanticDefinitions::deref(
            &Arc::new(arguments[2].clone()),
            definitions,
        ))?;
        if !(16..=4096).contains(&size) {
            return None;
        }
        if !Self::mentions_element_scale(&Arc::new(arguments[0].clone()), size, definitions, 0) {
            return None;
        }
        let root = Self::try_array_root(&Arc::new(arguments[0].clone()), lists, definitions)?;
        let owner = Self::try_items_owner(&root)?;
        if !Self::same_list_receiver(&owner, receiver, Some(definitions)) {
            return None;
        }
        Some(Arc::new(arguments[1].clone()))
    }

    fn mentions_element_scale(
        expression: &Arc<SemanticExpression>,
        size: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let current = Self::peel_conversions(&SemanticDefinitions::deref(expression, definitions));
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                if matches!(operator.as_ref(), "*" | "mul")
                    && (Self::matches_scale(left, size) || Self::matches_scale(right, size))
                {
                    return true;
                }
                if matches!(operator.as_ref(), "<<" | "lsl")
                    && let Some(bits) = SemanticConstants::try_int64(right)
                    && (1..=12).contains(&bits)
                    && (1i64 << bits) == size
                {
                    return true;
                }
                Self::mentions_element_scale(left, size, definitions, depth + 1)
                    || Self::mentions_element_scale(right, size, definitions, depth + 1)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::mentions_element_scale(operand, size, definitions, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().any(|a| {
                    Self::mentions_element_scale(&Arc::new(a.clone()), size, definitions, depth + 1)
                })
            }
            SemanticExpressionKind::Call { arguments, .. } => arguments.iter().any(|a| {
                Self::mentions_element_scale(&Arc::new(a.clone()), size, definitions, depth + 1)
            }),
            _ => false,
        }
    }

    fn matches_scale(expression: &SemanticExpression, size: i64) -> bool {
        SemanticConstants::try_int64(expression) == Some(size)
    }

    fn try_items_owner(root: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &root.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(owner),
                ..
            } if matches!(key.name.as_ref(), "_items" | "_array") => Some(owner.clone()),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.unknown"
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(Self::LIST_ITEMS_OFFSET) =>
            {
                Some(Arc::new(arguments[0].clone()))
            }
            _ => None,
        }
    }

    fn same_add_item(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let peeled_left = Self::peel_conversions(&SemanticDefinitions::deref(left, definitions));
        let peeled_right = Self::peel_conversions(&SemanticDefinitions::deref(right, definitions));
        if FloatToIntSentinel::same_value(&peeled_left, &peeled_right) {
            return true;
        }
        if let (Some(a), Some(b)) = (
            SemanticConstants::try_int64(&peeled_left),
            SemanticConstants::try_int64(&peeled_right),
        ) && a == b
        {
            return true;
        }
        if matches!(&peeled_left.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
            && matches!(&peeled_right.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
            && khymics_core::ir::TypeConstraintShape::same(
                Some(&peeled_left.ty),
                Some(&peeled_right.ty),
            )
        {
            return true;
        }
        if Self::is_compound_part_of(left, right, definitions)
            || Self::is_compound_part_of(right, left, definitions)
        {
            return true;
        }
        if Self::same_item_shape(&peeled_left, &peeled_right) {
            return true;
        }
        let Some((left_base, left_offset)) = Self::try_stack_anchor(left, definitions) else {
            return false;
        };
        let Some((right_base, right_offset)) = Self::try_stack_anchor(right, definitions) else {
            return false;
        };
        FloatToIntSentinel::same_value(&left_base, &right_base)
            && (left_offset - right_offset).abs() <= MAX_VALUE_TYPE_ADD_SPAN
    }

    fn same_item_shape(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Call {
                    method: m1,
                    display_name: d1,
                    receiver: r1,
                    arguments: a1,
                    ..
                },
                SemanticExpressionKind::Call {
                    method: m2,
                    display_name: d2,
                    receiver: r2,
                    arguments: a2,
                    ..
                },
            ) => {
                m1 == m2
                    && d1 == d2
                    && match (r1, r2) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::same_item_shape(x, y),
                        _ => false,
                    }
                    && a1.len() == a2.len()
                    && a1.iter().zip(a2.iter()).all(|(x, y)| {
                        Self::same_item_shape(&Arc::new(x.clone()), &Arc::new(y.clone()))
                    })
            }
            _ => SemanticDefinitions::structurally_equal(left, right),
        }
    }

    fn is_compound_part_of(
        part: &Arc<SemanticExpression>,
        whole: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let Some((parent, _)) = Self::try_compound_part(part, definitions) else {
            return false;
        };
        let whole_derefed = SemanticDefinitions::deref(whole, definitions);
        FloatToIntSentinel::same_value(&parent, &whole_derefed)
            || SemanticDefinitions::structurally_equal(&parent, &whole_derefed)
    }

    fn whole_compound(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        Self::try_compound_parent_pub(left, right, definitions)
    }

    fn try_compound_parent_pub(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        Self::try_compound_parent(left, right, definitions)
    }

    /// C# `IsTailOfItem` (3815–3835)。
    fn is_tail_of_item(
        write: &SlotWrite,
        item: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if let Some(field) = &write.field
            && (Self::same_add_item(field, item, definitions)
                || Self::is_field_of(field, item, definitions))
        {
            return true;
        }
        // item 自己的 lane（`stp s0, s1` 写 .x/.y 之后 `str s2` 写 `compound_part(v, 2)`）
        // 也是它的尾巴。
        Self::same_add_item(&write.value, item, definitions)
            || Self::is_field_of(&write.value, item, definitions)
            || Self::is_compound_part_of(&write.value, item, definitions)
            || write.leftover.as_ref().is_some_and(|leftover| {
                Self::same_add_item(leftover, item, definitions)
                    || Self::is_field_of(leftover, item, definitions)
                    || Self::is_compound_part_of(leftover, item, definitions)
            })
    }

    /// C# `IsFieldOf` (3837–3859)：expression 沿字段接收者链往下是否回到 owner。
    fn is_field_of(
        expression: &Arc<SemanticExpression>,
        owner: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current =
            Self::peel_conversions(&SemanticDefinitions::deref(expression, definitions));
        for _depth in 0..4 {
            if Self::same_add_item(&current, owner, definitions) {
                return true;
            }
            let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &current.kind
            else {
                return false;
            };
            current = Self::peel_conversions(&SemanticDefinitions::deref(receiver, definitions));
        }
        false
    }

    fn is_frame_address_item(
        item: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        matches!(&Self::peel_conversions(&SemanticDefinitions::deref(item, definitions)).kind,
            SemanticExpressionKind::Binary { operator, left, right }
                if matches!(operator.as_ref(), "+" | "add")
                    && (Self::is_constant(left) || Self::is_constant(right)))
    }

    fn is_stack_address(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&Self::peel_conversions(expression).kind,
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "+" | "add" | "-" | "sub"))
    }

    fn try_stack_anchor(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let current = Self::peel_conversions(&SemanticDefinitions::deref(expression, definitions));
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(offset) = SemanticConstants::try_int64(right) {
                    return Some((
                        Self::peel_conversions(&SemanticDefinitions::deref(left, definitions)),
                        offset,
                    ));
                }
                if let Some(offset) = SemanticConstants::try_int64(left) {
                    return Some((
                        Self::peel_conversions(&SemanticDefinitions::deref(right, definitions)),
                        offset,
                    ));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "load.unknown" | "load.compound" | "load.compound_part"
            ) && !arguments.is_empty() =>
            {
                let inner = Arc::new(arguments[0].clone());
                if arguments.len() >= 2
                    && let Some(part) = SemanticConstants::try_int64(&arguments[1])
                {
                    if name.as_ref() == "load.compound_part" {
                        return Self::try_stack_anchor(&inner, definitions);
                    }
                    return Some((
                        Self::peel_conversions(&SemanticDefinitions::deref(&inner, definitions)),
                        part,
                    ));
                }
                Self::try_stack_anchor(&inner, definitions)
            }
            SemanticExpressionKind::Local { .. } => Some((current.clone(), 0)),
            _ => None,
        }
    }

    fn try_owning_frame_local(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = Self::peel_conversions(expression);
        for _depth in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(definition) = definitions.get(id)
                        && super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(definition)
                    {
                        return Some(current.clone());
                    }
                    current =
                        Self::peel_conversions(&SemanticDefinitions::deref(&current, definitions));
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                    && (Self::is_constant(left) || Self::is_constant(right)) =>
                {
                    current = if Self::is_constant(right) {
                        left.clone()
                    } else {
                        right.clone()
                    };
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "load.unknown"
                        | "load.compound"
                        | "load.compound_part"
                        | "ptr.add"
                        | "arm64.add"
                ) && !arguments.is_empty() =>
                {
                    current = Arc::new(arguments[0].clone());
                }
                _ => {
                    for (id, definition) in definitions.iter() {
                        if super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(definition)
                            && FloatToIntSentinel::same_value(definition, &current)
                        {
                            return Some(Arc::new(SemanticExpression::local(
                                *id,
                                Some(Arc::from(format!("x{id}"))),
                                current.ty.clone(),
                                current.evidence.clone(),
                            )));
                        }
                    }
                    return None;
                }
            }
        }
        None
    }

    fn prefer_value_item(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        element_by_value: bool,
    ) -> Arc<SemanticExpression> {
        if let Some(whole) = Self::whole_compound(left, right, definitions) {
            return whole;
        }
        if !element_by_value
            && (Self::is_frame_address_item(left, definitions)
                || Self::is_frame_address_item(right, definitions))
            && let Some((left_base, _)) = Self::try_stack_anchor(left, definitions)
            && let Some((right_base, _)) = Self::try_stack_anchor(right, definitions)
            && FloatToIntSentinel::same_value(&left_base, &right_base)
            && (Self::try_owning_frame_local(left, definitions)
                .or_else(|| Self::try_owning_frame_local(right, definitions))
                .is_some_and(|slot| {
                    let _ = slot;
                    true
                }))
        {
            return Self::try_owning_frame_local(left, definitions)
                .or_else(|| Self::try_owning_frame_local(right, definitions))
                .unwrap_or_else(|| left.clone());
        }
        let left_is_stack = Self::is_stack_address(left);
        let right_is_stack = Self::is_stack_address(right);
        if left_is_stack && !right_is_stack {
            return right.clone();
        }
        if right_is_stack && !left_is_stack {
            return left.clone();
        }
        if let Some((left_base, left_offset)) = Self::try_stack_anchor(left, definitions)
            && left_offset == 0
            && FloatToIntSentinel::same_value(&left_base, right)
        {
            return right.clone();
        }
        if let Some((right_base, right_offset)) = Self::try_stack_anchor(right, definitions)
            && right_offset == 0
            && FloatToIntSentinel::same_value(&right_base, left)
        {
            return left.clone();
        }
        let right_local = matches!(
            Self::peel_conversions(right).kind,
            SemanticExpressionKind::Local { .. }
        );
        let left_local = matches!(
            Self::peel_conversions(left).kind,
            SemanticExpressionKind::Local { .. }
        );
        if right_local
            && !left_local
            && Self::same_item_shape(
                &Self::peel_conversions(&SemanticDefinitions::deref(left, definitions)),
                &Self::peel_conversions(&SemanticDefinitions::deref(right, definitions)),
            )
        {
            return right.clone();
        }
        left.clone()
    }

    fn is_pure_value(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Unary { operand, .. } => Self::is_pure_value(operand),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                !matches!(operator.as_ref(), "/" | "%")
                    && Self::is_pure_value(left)
                    && Self::is_pure_value(right)
            }
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_pure_value(receiver),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.") => arguments.iter().all(Self::is_pure_value),
            _ => false,
        }
    }

    fn arm_copies_of(
        item: &Arc<SemanticExpression>,
        blocks: &BlockMap<'_>,
        arm_blocks: &[i32],
    ) -> Vec<SemanticStatement> {
        let mut arm_statements: Vec<SemanticStatement> = Vec::new();
        for id in arm_blocks {
            if let Some(block) = blocks.get(id) {
                arm_statements.extend(block.statements.iter().cloned());
            }
        }
        let mut result: Vec<SemanticStatement> = Vec::new();
        let mut visiting: IndexSet<i32> = IndexSet::new();
        Self::visit_arm_copies(item, &arm_statements, &mut visiting, &mut result);
        result
    }

    fn visit_arm_copies(
        expression: &Arc<SemanticExpression>,
        arm_statements: &[SemanticStatement],
        visiting: &mut IndexSet<i32>,
        result: &mut Vec<SemanticStatement>,
    ) {
        for local in SemanticExpressionWalk::all(Some(expression)) {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                continue;
            };
            if !visiting.insert(*id) {
                continue;
            }
            let definitions: Vec<&SemanticStatement> = arm_statements
                .iter()
                .filter(|stmt| {
                    matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == *id))
                })
                .collect();
            if definitions.len() != 1 {
                continue;
            }
            let SemanticStatementKind::Assign { value, .. } = &definitions[0].kind else {
                continue;
            };
            if !Self::is_pure_value(value) {
                continue;
            }
            Self::visit_arm_copies(value, arm_statements, visiting, result);
            result.push(definitions[0].clone());
        }
    }

    fn arm_copies_of_arms(
        item: &Arc<SemanticExpression>,
        blocks: &BlockMap<'_>,
        arms: &[(i32, i32)],
    ) -> Vec<SemanticStatement> {
        let mut arm_blocks: Vec<i32> = Vec::new();
        for (arm, join) in arms {
            let mut current = *arm;
            for _step in 0..8 {
                if current == *join {
                    break;
                }
                let Some(block) = blocks.get(&current) else {
                    break;
                };
                arm_blocks.push(current);
                let Some(next) = Self::terminator_target(block) else {
                    break;
                };
                current = next;
            }
        }
        Self::arm_copies_of(item, blocks, &arm_blocks)
    }

    fn skipped_region(
        block: &SemanticBlock,
        join: i32,
        blocks: &BlockMap<'_>,
    ) -> Vec<i32> {
        let mut region: Vec<i32> = Vec::new();
        let mut seen: IndexSet<i32> = IndexSet::new();
        seen.insert(join);
        seen.insert(block.id);
        if let Some(beyond) = Self::try_skip_empty_gotos(blocks, join) {
            seen.insert(beyond);
        }
        let mut pending: Vec<i32> = Self::successors(block);
        while let Some(id) = pending.pop() {
            if region.len() >= 16 {
                break;
            }
            if !seen.insert(id) {
                continue;
            }
            let Some(next) = blocks.get(&id) else {
                continue;
            };
            region.push(id);
            for successor in Self::successors(next) {
                pending.push(successor);
            }
        }
        region
    }

    fn try_skip_empty_gotos(blocks: &BlockMap<'_>, id: i32) -> Option<i32> {
        let mut arm = id;
        let mut seen: IndexSet<i32> = IndexSet::new();
        while seen.insert(arm) {
            let Some(block) = blocks.get(&arm) else {
                return None;
            };
            if block.statements.len() == 1
                && let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind
            {
                arm = *target_block;
                continue;
            }
            break;
        }
        if blocks.contains_key(&arm) {
            Some(arm)
        } else {
            None
        }
    }

    fn straight_join(blocks: &BlockMap<'_>, entry: i32) -> i32 {
        let mut current = entry;
        let mut seen: IndexSet<i32> = IndexSet::new();
        while seen.insert(current) {
            let Some(block) = blocks.get(&current) else {
                break;
            };
            let Some(SemanticStatementKind::Branch { target_block }) =
                block.statements.last().map(|s| &s.kind)
            else {
                break;
            };
            let target = *target_block;
            if !block.statements[..block.statements.len() - 1]
                .iter()
                .all(Self::is_relay_local_copy)
            {
                break;
            }
            current = target;
        }
        current
    }

    fn is_relay_local_copy(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            return false;
        };
        !SemanticExpressionWalk::any_ref(value, &mut |local| {
            matches!(&local.kind, SemanticExpressionKind::Local { id, .. } if id == target_id)
        })
    }

    fn incoming_edges(blocks: &BlockMap<'_>) -> IndexMap<i32, i32> {
        let mut incoming: IndexMap<i32, i32> = IndexMap::new();
        for block in blocks.values() {
            for next in Self::successors(block) {
                *incoming.entry(next).or_insert(0) += 1;
            }
        }
        incoming
    }

    fn is_private_continuation(from: i32, to: i32, incoming: &IndexMap<i32, i32>) -> bool {
        incoming.get(&to).copied().unwrap_or(0) == 1 && from != to
    }

    fn reads_arm_local(exit: &SemanticStatement, chain: &[SemanticBlock]) -> bool {
        let mut assigned: IndexSet<i32> = IndexSet::new();
        for part in chain {
            for statement in part.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigned.insert(*id);
                }
            }
        }
        for root in SemanticExpressionWalk::roots(exit) {
            for item in SemanticExpressionWalk::all(Some(&root)) {
                if let SemanticExpressionKind::Local { id, .. } = &item.kind
                    && assigned.contains(id)
                {
                    return true;
                }
            }
        }
        false
    }

    fn return_only_join(
        join: i32,
        other: Option<&SemanticStatement>,
        blocks: &BlockMap<'_>,
    ) -> Option<SemanticStatement> {
        let other_stmt = other?;
        if !matches!(other_stmt.kind, SemanticStatementKind::Return { .. }) || join < 0 {
            return None;
        }
        let target_id = Self::straight_join(blocks, join);
        let target = blocks.get(&target_id)?;
        if target.statements.len() == 1
            && matches!(
                target.statements[0].kind,
                SemanticStatementKind::Return { .. }
            )
        {
            Some(target.statements[0].clone())
        } else {
            None
        }
    }

    fn same_arm_exit(
        left: Option<&SemanticStatement>,
        left_join: i32,
        right: Option<&SemanticStatement>,
        right_join: i32,
        blocks: &BlockMap<'_>,
    ) -> bool {
        let left_owned;
        let right_owned;
        let left_stmt: Option<&SemanticStatement> = match left {
            Some(s) => Some(s),
            None => {
                left_owned = Self::return_only_join(left_join, right, blocks);
                left_owned.as_ref()
            }
        };
        let right_stmt: Option<&SemanticStatement> = match right {
            Some(s) => Some(s),
            None => {
                right_owned = Self::return_only_join(right_join, left, blocks);
                right_owned.as_ref()
            }
        };
        match (left_stmt, right_stmt) {
            (None, None) => {
                Self::straight_join(blocks, left_join) == Self::straight_join(blocks, right_join)
            }
            (Some(left), Some(right)) => match (&left.kind, &right.kind) {
                (
                    SemanticStatementKind::Return { value: None },
                    SemanticStatementKind::Return { value: None },
                ) => true,
                (
                    SemanticStatementKind::Return { value: Some(first) },
                    SemanticStatementKind::Return {
                        value: Some(second),
                    },
                ) => SemanticDefinitions::structurally_equal(first, second),
                (
                    SemanticStatementKind::ConditionalBranch {
                        condition: c1,
                        true_block: t1,
                        false_block: f1,
                    },
                    SemanticStatementKind::ConditionalBranch {
                        condition: c2,
                        true_block: t2,
                        false_block: f2,
                    },
                ) => {
                    (SemanticDefinitions::structurally_equal(c1, c2) && t1 == t2 && f1 == f2)
                        || (Self::negate_condition(c1).is_some_and(|neg| {
                            SemanticDefinitions::structurally_equal(&Arc::new(neg), c2)
                        }) && t1 == f2
                            && f1 == t2)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn negate_condition(condition: &Arc<SemanticExpression>) -> Option<SemanticExpression> {
        // NOTE(port): C# 用 Structuring.StructuredStatementFactory.Negate（结构化层未落地）；
        // 此处只认最常见的 `!x` / `x == 0` 取反，其余返回 None（同臂出口比较退化为 false）。
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Some(SemanticExpression::clone(&*operand))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let negated = match operator.as_ref() {
                    "==" => "!=",
                    "!=" => "==",
                    "eq" => "ne",
                    "ne" => "eq",
                    _ => return None,
                };
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(negated),
                        left: left.clone(),
                        right: right.clone(),
                    },
                    ty: condition.ty.clone(),
                    evidence: condition.evidence.clone(),
                })
            }
            _ => None,
        }
    }

    fn resize_argument_stores(
        added: &Arc<SemanticExpression>,
        removed: &IndexSet<(i32, usize)>,
        blocks: &BlockMap<'_>,
        receiver: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<SemanticStatement> {
        if !Self::is_frame_address(added, definitions) {
            return Vec::new();
        }
        let mut result: Vec<SemanticStatement> = Vec::new();
        for (id, index) in removed.iter() {
            let Some(block) = blocks.get(id) else {
                continue;
            };
            if Self::is_resize(&block.statements[*index], receiver, Some(definitions)).is_none() {
                continue;
            }
            for before in 0..*index {
                let statement = &block.statements[before];
                if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                    && let Some((_, _, destination, _)) =
                        Self::try_parse_store(statement, definitions)
                    && Self::is_frame_address(&destination, definitions)
                {
                    result.push(statement.clone());
                }
            }
        }
        result
    }

    fn resize_receiver(
        blocks: &BlockMap<'_>,
        arm: i32,
        join: i32,
        receiver: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = arm;
        for _step in 0..8 {
            if current == join {
                break;
            }
            let block = blocks.get(&current)?;
            for statement in block.statements.iter() {
                if Self::is_resize(statement, receiver, Some(definitions)).is_some()
                    && let SemanticStatementKind::Expression { value } = &statement.kind
                    && let SemanticExpressionKind::Call {
                        receiver: Some(called),
                        ..
                    } = &value.kind
                {
                    return Some(called.clone());
                }
            }
            current = Self::terminator_target(block)?;
        }
        None
    }

    fn after_resize_assignments(
        blocks: &BlockMap<'_>,
        arm: i32,
        join: i32,
        receiver: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<SemanticStatement> {
        let mut result: Vec<SemanticStatement> = Vec::new();
        let mut called = false;
        let mut current = arm;
        for _step in 0..8 {
            if current == join {
                break;
            }
            let Some(block) = blocks.get(&current) else {
                break;
            };
            for statement in block.statements.iter() {
                if Self::is_resize(statement, receiver, Some(definitions)).is_some() {
                    called = true;
                    continue;
                }
                if called
                    && matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }))
                {
                    result.push(statement.clone());
                }
            }
            let Some(next) = Self::terminator_target(block) else {
                break;
            };
            current = next;
        }
        result
    }

    fn list_receiver_cache(
        lists: &IndexMap<i32, TypeKey>,
        method: &SemanticMethod,
    ) -> ListReceiverCache {
        let mut locals: Vec<(i32, Arc<str>, TypeKey)> = Vec::with_capacity(lists.len());
        for (id, ty) in lists.iter() {
            locals.push((*id, Arc::from(format!("x{id}")), ty.clone()));
        }
        let mut fixed: Vec<(Arc<SemanticExpression>, TypeKey)> = Vec::new();
        let mut seen_parameters: IndexSet<i32> = IndexSet::new();
        for parameter in method.parameters.iter() {
            let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind else {
                continue;
            };
            if let TypeConstraint::ManagedReference { ty: Some(ty), .. } = &parameter.ty
                && Self::is_list(ty)
                && seen_parameters.insert(*index)
            {
                fixed.push((Arc::new(parameter.clone()), ty.clone()));
            }
        }
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                let SemanticExpressionKind::Parameter { index, .. } = &expression.kind else {
                    return;
                };
                if let TypeConstraint::ManagedReference { ty: Some(ty), .. } = &expression.ty
                    && Self::is_list(ty)
                    && seen_parameters.insert(*index)
                {
                    fixed.push((Arc::new(expression.clone()), ty.clone()));
                }
            });
        }
        for (field, ty) in Self::list_fields_of(method) {
            fixed.push((field, ty));
        }
        ListReceiverCache { locals, fixed }
    }

    fn receivers_with_evidence(
        cache: &ListReceiverCache,
        evidence: &EvidenceSet,
    ) -> Vec<(Arc<SemanticExpression>, TypeKey)> {
        let mut result: Vec<(Arc<SemanticExpression>, TypeKey)> =
            Vec::with_capacity(cache.locals.len() + cache.fixed.len());
        for (id, name, ty) in &cache.locals {
            result.push((
                Arc::new(SemanticExpression::local(
                    *id,
                    Some(name.clone()),
                    TypeConstraint::ManagedReference {
                        ty: Some(ty.clone()),
                        evidence: evidence.clone(),
                    },
                    evidence.clone(),
                )),
                ty.clone(),
            ));
        }
        for (expression, ty) in &cache.fixed {
            result.push((expression.clone(), ty.clone()));
        }
        result
    }

    fn list_fields_of(method: &SemanticMethod) -> Vec<(Arc<SemanticExpression>, TypeKey)> {
        let mut found: Vec<(Arc<SemanticExpression>, TypeKey)> = Vec::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                let SemanticExpressionKind::Field { .. } = &expression.kind else {
                    return;
                };
                let Some(ty) = Self::type_key_of(&expression.ty) else {
                    return;
                };
                if !Self::is_list(&ty) {
                    return;
                }
                let candidate = Arc::new(expression.clone());
                if !Self::has_stable_receiver(&candidate) {
                    return;
                }
                let duplicate = found
                    .iter()
                    .any(|(seen, _)| Self::same_receiver(seen, &candidate));
                if !duplicate {
                    found.push((candidate, ty));
                }
            });
        }
        found
    }

    fn has_stable_receiver(field: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Field {
            receiver,
            is_static,
            ..
        } = &field.kind
        else {
            return false;
        };
        match receiver {
            None => *is_static,
            Some(r) => match &r.kind {
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                    true
                }
                SemanticExpressionKind::Field { .. } => Self::has_stable_receiver(r),
                _ => false,
            },
        }
    }

    fn list_locals(method: &SemanticMethod) -> IndexMap<i32, TypeKey> {
        Self::collect_list_locals(method)
    }

    /// C# `TryFindAddParts` (2072–2197)。
    #[allow(clippy::too_many_arguments)]
    fn try_find_add_parts(
        _method: &SemanticMethod,
        start: i32,
        receiver: &Arc<SemanticExpression>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        blocks: &BlockMap<'_>,
    ) -> Option<(Arc<SemanticExpression>, i32, IndexSet<(i32, usize)>)> {
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut queue: Vec<i32> = vec![start];
        let mut item: Option<Arc<SemanticExpression>> = None;
        let mut joins: IndexSet<i32> = IndexSet::new();
        let mut removed: IndexSet<(i32, usize)> = IndexSet::new();
        while !queue.is_empty() && seen.len() < 24 {
            let id = queue.remove(0);
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            let mut array_destination: Option<Arc<SemanticExpression>> = None;
            let mut others: Vec<(i64, Arc<SemanticExpression>, SlotWrite)> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                    continue;
                }
                let Some((value, leftover, destination, offset)) =
                    Self::try_parse_store(statement, definitions)
                else {
                    continue;
                };
                if Self::same_list_receiver(&destination, receiver, Some(definitions))
                    && offset == Self::LIST_SIZE_OFFSET
                    && Self::is_increment(&value, definitions)
                {
                    removed.insert((id, index));
                    if let Some(target) = Self::terminator_target(block) {
                        joins.insert(target);
                    }
                    continue;
                }
                if Self::is_array_data_store(offset, &destination, lists, Some(definitions))
                    && !Self::is_increment(&value, definitions)
                    && let Some(reconstructed) =
                        Self::try_item_value(&value, leftover.as_ref(), definitions)
                {
                    if item.as_ref().is_some_and(|current| {
                        !FloatToIntSentinel::same_value(current, &reconstructed)
                    }) {
                        return None;
                    }
                    item = Some(reconstructed);
                    array_destination = Some(destination.clone());
                    removed.insert((id, index));
                    if let Some(target) = Self::terminator_target(block) {
                        joins.insert(target);
                    }
                    continue;
                }
                others.push((
                    offset,
                    destination.clone(),
                    SlotWrite {
                        offset,
                        value: value.clone(),
                        leftover: leftover.clone(),
                        field: None,
                        lane_width: 0,
                    },
                ));
            }

            if let Some(current_item) = &item {
                for (other_offset, other_dest, other_write) in &others {
                    if Self::is_extra_element_store(
                        *other_offset,
                        other_dest,
                        array_destination.as_ref(),
                        lists,
                        definitions,
                    ) && !Self::is_tail_of_item(other_write, current_item, definitions)
                    {
                        return None;
                    }
                }
            }

            for (index, statement) in block.statements.iter().enumerate() {
                let Some(resized) = Self::is_resize(statement, receiver, Some(definitions)) else {
                    continue;
                };
                if item
                    .as_ref()
                    .is_some_and(|current| !FloatToIntSentinel::same_value(current, &resized))
                {
                    return None;
                }
                item = Some(resized);
                removed.insert((id, index));
            }

            for next in Self::successors(block) {
                if item.is_some() && joins.len() == 1 && joins.first() == Some(&next) {
                    continue;
                }
                queue.push(next);
            }

            if item.is_some() && joins.len() == 1 && removed.len() >= 2 {
                break;
            }
        }

        if item.is_none() || joins.len() != 1 || removed.len() < 2 {
            return None;
        }
        let join = *joins.first().unwrap();
        Some((item.unwrap(), join, removed))
    }

    /// C# `TryFoldSplit` (793–891)。
    fn try_fold_split(
        method: &SemanticMethod,
        block: &SemanticBlock,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        consumed: &mut IndexSet<(i32, usize)>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        blocks_by_id: &BlockMap<'_>,
    ) -> Option<(IndexMap<i32, SemanticBlock>, i32)> {
        let mut version_index: Option<usize> = None;
        let mut list_type: Option<TypeKey> = None;
        let mut receiver: Option<Arc<SemanticExpression>> = None;
        for (index, statement) in block.statements.iter().enumerate() {
            if consumed.contains(&(block.id, index))
                || !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            {
                continue;
            }
            let Some((value, _, destination, offset)) =
                Self::try_parse_store(statement, definitions)
            else {
                continue;
            };
            if offset != Self::LIST_VERSION_OFFSET || !Self::is_increment(&value, definitions) {
                continue;
            }
            let SemanticExpressionKind::Local { id, .. } = &destination.kind else {
                continue;
            };
            let Some(ty) = lists.get(id) else {
                continue;
            };
            version_index = Some(index);
            list_type = Some(ty.clone());
            receiver = Some(destination.clone());
            break;
        }
        let (version_index, known_list, receiver) = (version_index?, list_type?, receiver?);
        let (added, join, removed) =
            Self::try_find_add_parts(method, block.id, &receiver, lists, definitions, blocks_by_id)?;
        let mut statements: Vec<SemanticStatement> = Vec::new();
        for (index, statement) in block.statements.iter().enumerate() {
            if index == version_index {
                statements.extend(Self::arm_copies_of_arms(
                    &added,
                    &blocks_by_id,
                    &Self::skipped_region(block, join, &blocks_by_id)
                        .into_iter()
                        .map(|id| (id, join))
                        .collect::<Vec<_>>(),
                ));
                statements.extend(Self::resize_argument_stores(
                    &added,
                    &removed,
                    &blocks_by_id,
                    &receiver,
                    definitions,
                ));
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Self::add_call(
                            &known_list,
                            &receiver,
                            &added,
                            &statement.evidence,
                            lookup,
                        ),
                    },
                    evidence: statement.evidence.clone(),
                });
                continue;
            }
            if index == block.statements.len() - 1 {
                match &statement.kind {
                    SemanticStatementKind::ConditionalBranch { .. } => {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch { target_block: join },
                            evidence: statement.evidence.clone(),
                        });
                        continue;
                    }
                    SemanticStatementKind::Branch { .. } => {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch { target_block: join },
                            evidence: statement.evidence.clone(),
                        });
                        continue;
                    }
                    _ => {}
                }
            }
            statements.push(statement.clone());
        }
        let removed_from_ids: IndexSet<i32> = removed.iter().map(|(id, _)| *id).collect();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        rewritten.insert(
            block.id,
            SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: Self::covering_handlers(method, block, &removed_from_ids),
            },
        );
        for (id, index) in removed.iter() {
            if *id == block.id || consumed.contains(&(*id, *index)) {
                continue;
            }
            consumed.insert((*id, *index));
            rewritten.insert(*id, Self::without_consumed(blocks_by_id, *id, consumed));
        }
        Some((rewritten, 1))
    }

    /// C# `TryCapacityArm` (1330–1481) + `ScanCapacityBlock` (1799–2030) 合并移植。
    /// `TryReconstructAddedItem`（3973–4183）/`TryFinishAddedItem`（3706–3744，含
    /// `WiderLaneParts` 4184+）已移植并接线：无 item 时 `piecewise_source` 之后按
    /// extras 逐字段拼回，拼不齐拒收本臂（C# ArmRejected）；有 item 的臂经
    /// `try_finish_added_item` 收尾。
    #[allow(clippy::too_many_arguments)]
    fn try_capacity_arm(
        method: &SemanticMethod,
        block: &SemanticBlock,
        blocks: &BlockMap<'_>,
        incoming: &IndexMap<i32, i32>,
        receiver: &Arc<SemanticExpression>,
        list_type: &TypeKey,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        lookup_arc: Option<&Arc<dyn IInstanceFieldLookup>>,
    ) -> Option<CapacityArm> {
        let mut chain: Vec<SemanticBlock> = vec![block.clone()];
        for _step in 0..6 {
            let Some(next_id) = Self::terminator_target(chain.last().unwrap()) else {
                break;
            };
            let Some(follower) = blocks.get(&next_id) else {
                break;
            };
            if !Self::is_private_continuation(chain.last().unwrap().id, next_id, incoming) {
                break;
            }
            chain.push(follower.clone());
        }
        let join = Self::terminator_target(chain.last().unwrap()).unwrap_or(-1);
        let mut exit: Option<SemanticStatement> = None;
        if join < 0 {
            let last_stmt = chain.last().unwrap().statements.last().cloned();
            match &last_stmt {
                Some(stmt)
                    if matches!(stmt.kind, SemanticStatementKind::ConditionalBranch { .. })
                        || matches!(stmt.kind, SemanticStatementKind::Return { .. }) => {}
                _ => return None,
            }
            let last_stmt = last_stmt.unwrap();
            if Self::reads_arm_local(&last_stmt, &chain) {
                return None;
            }
            exit = Some(last_stmt);
        }

        let mut item: Option<Arc<SemanticExpression>> = None;
        let mut removed: IndexSet<(i32, usize)> = IndexSet::new();
        let mut resize = false;
        let mut extras: Vec<SlotWrite> = Vec::new();
        let mut temporary_writes: Vec<SemanticStatement> = Vec::new();
        let mut argument_copies: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut argument_stores: Vec<SemanticStatement> = Vec::new();
        let mut resized_argument: Option<Arc<SemanticExpression>> = None;

        for part in &chain {
            let mut seen: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
            // 与 `overlay_definitions(definitions, &seen)` 同内容：按语句增量插入；本段没有
            // 局部赋值时直接用原表，不整张克隆。
            let mut defs: Option<IndexMap<i32, Arc<SemanticExpression>>> = None;
            let mut array_destination: Option<Arc<SemanticExpression>> = None;
            for (index, statement) in part.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    seen.insert(*id, value.clone());
                    defs.get_or_insert_with(|| definitions.clone())
                        .insert(*id, value.clone());
                }
                let defs: &IndexMap<i32, Arc<SemanticExpression>> =
                    defs.as_ref().unwrap_or(definitions);

                if let Some(resized) = Self::is_resize(statement, receiver, Some(defs)) {
                    if item
                        .as_ref()
                        .is_some_and(|current| !Self::same_add_item(current, &resized, defs))
                    {
                        return None;
                    }
                    item = Some(Self::peel_arm_copies(&resized, &seen));
                    resized_argument = Some(resized);
                    resize = true;
                    removed.insert((part.id, index));
                    continue;
                }

                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && let Some((value, leftover, destination, offset)) =
                        Self::try_parse_store(statement, defs)
                {
                    if Self::same_list_receiver(&destination, receiver, Some(defs))
                        && offset == Self::LIST_SIZE_OFFSET
                        && Self::is_size_update(&value, defs)
                    {
                        removed.insert((part.id, index));
                        continue;
                    }
                    if Self::is_array_data_store(offset, &destination, lists, Some(defs))
                        && !Self::is_increment(&value, defs)
                        && let Some(reconstructed) =
                            Self::try_item_value(&value, leftover.as_ref(), defs)
                    {
                        if item.as_ref().is_some_and(|current| {
                            !Self::same_add_item(current, &reconstructed, defs)
                        }) {
                            return None;
                        }
                        item = Some(Self::peel_arm_copies(&reconstructed, &seen));
                        array_destination = Some(destination.clone());
                        extras.push(self_slot_write(
                            Self::element_relative_offset(offset, &destination, lists, defs),
                            value.clone(),
                            leftover.clone(),
                            pair_lane_width_stmt(statement, leftover.as_ref()),
                        ));
                        removed.insert((part.id, index));
                        continue;
                    }
                    if item.is_none()
                        && array_destination.is_none()
                        && leftover.is_some()
                        && Self::is_array_data_store(offset, &destination, lists, Some(defs))
                        && !Self::is_increment(&value, defs)
                    {
                        array_destination = Some(destination.clone());
                        extras.push(self_slot_write(
                            Self::element_relative_offset(offset, &destination, lists, defs),
                            value.clone(),
                            leftover.clone(),
                            pair_lane_width_stmt(statement, leftover.as_ref()),
                        ));
                        removed.insert((part.id, index));
                        continue;
                    }
                    if (item.is_some() || array_destination.is_some())
                        && Self::is_extra_element_store(
                            offset,
                            &destination,
                            array_destination.as_ref(),
                            lists,
                            defs,
                        )
                    {
                        extras.push(self_slot_write(
                            Self::element_relative_offset(offset, &destination, lists, defs),
                            value.clone(),
                            leftover.clone(),
                            pair_lane_width_stmt(statement, leftover.as_ref()),
                        ));
                        removed.insert((part.id, index));
                        continue;
                    }
                    if Self::is_frame_address(&destination, defs)
                        && let Some(copied_root) =
                            Self::copied_value_root(&value, leftover.as_ref(), defs)
                    {
                        argument_copies.push(copied_root);
                        argument_stores.push(statement.clone());
                        removed.insert((part.id, index));
                        continue;
                    }
                    return None;
                }

                let mut handled = false;
                if let SemanticStatementKind::Assign {
                    target,
                    value: written,
                } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::ArrayElement { .. })
                    && !Self::is_increment(written, defs)
                    && let Some(indexed) = Self::try_item_value(written, None, defs)
                {
                    if item
                        .as_ref()
                        .is_some_and(|current| !Self::same_add_item(current, &indexed, defs))
                    {
                        return None;
                    }
                    item = Some(Self::peel_arm_copies(&indexed, &seen));
                    if array_destination.is_none()
                        && let SemanticExpressionKind::ArrayElement { array, .. } = &target.kind
                    {
                        array_destination = Some(array.clone());
                    }
                    extras.push(SlotWrite {
                        offset: 0,
                        value: indexed,
                        leftover: None,
                        field: None,
                        lane_width: 0,
                    });
                    removed.insert((part.id, index));
                    handled = true;
                }
                if handled {
                    continue;
                }

                if let SemanticStatementKind::Assign {
                    target,
                    value: field_value,
                } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Field { .. })
                {
                    if item.is_none()
                        && array_destination.is_none()
                        && let Some(element_array) =
                            Self::items_element_array(target, receiver, defs)
                    {
                        array_destination = Some(element_array);
                    }
                    if Self::is_element_field_write(
                        target,
                        array_destination.as_ref(),
                        lists,
                        defs,
                    ) {
                        extras.push(SlotWrite {
                            offset: 0,
                            value: field_value.clone(),
                            leftover: None,
                            field: Some(target.clone()),
                            lane_width: 0,
                        });
                        removed.insert((part.id, index));
                        continue;
                    }
                    if Self::root_of(target).is_some_and(|root| {
                        matches!(root.kind, SemanticExpressionKind::Local { .. })
                            && matches!(root.ty, TypeConstraint::ManagedValue { .. })
                    }) {
                        temporary_writes.push(statement.clone());
                        removed.insert((part.id, index));
                        continue;
                    }
                }

                if let Some((folded_value, folded_offset, folded_destination)) =
                    Self::try_folded_list_mutation(statement, receiver, defs)
                {
                    if (folded_offset == Self::LIST_SIZE_OFFSET
                        && Self::is_size_update(&folded_value, defs))
                        || (folded_offset == Self::LIST_VERSION_OFFSET
                            && Self::is_increment(&folded_value, defs))
                    {
                        removed.insert((part.id, index));
                        continue;
                    }
                    if folded_offset == Self::ARRAY_DATA_OFFSET
                        && !Self::is_increment(&folded_value, defs)
                        && let Some(folded_item) = Self::try_item_value(&folded_value, None, defs)
                    {
                        if item.as_ref().is_some_and(|current| {
                            !Self::same_add_item(current, &folded_item, defs)
                        }) {
                            return None;
                        }
                        item = Some(Self::peel_arm_copies(&folded_item, &seen));
                        array_destination = Some(folded_destination.clone());
                        extras.push(SlotWrite {
                            offset: 0,
                            value: folded_item,
                            leftover: None,
                            field: None,
                            lane_width: 0,
                        });
                        removed.insert((part.id, index));
                        continue;
                    }
                    return None;
                }

                if let Some(copied) =
                    Self::try_value_type_slot_copy(statement, receiver, lists, defs)
                {
                    if item
                        .as_ref()
                        .is_some_and(|current| !Self::same_add_item(current, &copied, defs))
                    {
                        return None;
                    }
                    item = Some(Self::peel_arm_copies(&copied, &seen));
                    removed.insert((part.id, index));
                    continue;
                }

                if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }))
                {
                    continue;
                }
                if Self::is_likely_write_barrier(statement) {
                    continue;
                }
                if matches!(statement.kind, SemanticStatementKind::Branch { .. })
                    || (index == part.statements.len() - 1
                        && matches!(
                            statement.kind,
                            SemanticStatementKind::ConditionalBranch { .. }
                                | SemanticStatementKind::Return { .. }
                        ))
                {
                    continue;
                }
                return None;
            }
        }

        if !argument_copies.is_empty() {
            let copied_item = item.clone();
            let mismatch = !resize
                || copied_item.is_none()
                || argument_copies.iter().any(|source| {
                    copied_item
                        .as_ref()
                        .is_none_or(|it| !Self::same_add_item(source, it, definitions))
                });
            if mismatch {
                return None;
            }
        }

        if item.is_none() {
            if resize || !temporary_writes.is_empty() || extras.is_empty() {
                return None;
            }
            if let Some(source) =
                Self::piecewise_source(&extras, list_type, receiver, lookup, definitions)
            {
                return Some(CapacityArm {
                    item: Some(source),
                    removed,
                    join,
                    resize,
                    inits: Vec::new(),
                    exit,
                });
            }
            // 元素是逐字段写的（中间可夹着按位移的裸写）：按这些写拼回 item。
            // 拼不齐即 ArmRejected（C# 1431–1432）。
            let (reconstructed, inits) = Self::try_reconstruct_added_item(
                method,
                &chain[0],
                list_type,
                receiver,
                &extras,
                lookup,
                definitions,
                lookup_arc,
            )?;
            return Some(CapacityArm {
                item: Some(reconstructed),
                removed,
                join,
                resize,
                inits,
                exit,
            });
        }

        if !temporary_writes.is_empty() {
            let temporary_local = resized_argument
                .as_ref()
                .map(|arg| Self::peel_conversions(arg))
                .filter(|peeled| matches!(peeled.kind, SemanticExpressionKind::Local { .. }))
                .or_else(|| {
                    item.clone().filter(|it| {
                        matches!(
                            Self::peel_conversions(it).kind,
                            SemanticExpressionKind::Local { .. }
                        )
                    })
                });
            let temporary = temporary_local.as_ref().and_then(|t| {
                if let SemanticExpressionKind::Local { id, .. } = &Self::peel_conversions(t).kind {
                    Some(*id)
                } else {
                    None
                }
            });
            let Some(temporary_id) = temporary else {
                return None;
            };
            let all_on_temporary = temporary_writes.iter().all(|write| {
                let SemanticStatementKind::Assign { target, .. } = &write.kind else {
                    return false;
                };
                Self::root_of(target).is_some_and(|root| {
                    matches!(&root.kind, SemanticExpressionKind::Local { id, .. } if *id == temporary_id)
                })
            });
            if !all_on_temporary {
                return None;
            }
            item = temporary_local;
        }

        // 元素按分量写的要拼回整颗；拼不齐即 ArmRejected（C# 1453–1466）。
        let current_item = item.take()?;
        let (finished, finish_inits) = Self::try_finish_added_item(
            method,
            &chain[0],
            list_type,
            receiver,
            current_item,
            &extras,
            lookup,
            definitions,
            lookup_arc,
        )?;
        item = Some(finished);
        let mut inits: Vec<SemanticStatement> = Vec::new();
        if !temporary_writes.is_empty() {
            inits.extend(temporary_writes.iter().cloned());
        }
        inits.extend(finish_inits);
        if !argument_stores.is_empty()
            && item
                .as_ref()
                .is_some_and(|it| Self::is_frame_address(it, definitions))
        {
            let mut merged = argument_stores.clone();
            merged.extend(inits.into_iter());
            inits = merged;
        }
        Some(CapacityArm {
            item,
            removed,
            join,
            resize,
            inits,
            exit,
        })
    }

    /// C# `ElementRelativeOffset` (3861–3880)。
    fn element_relative_offset(
        offset: i64,
        destination: &Arc<SemanticExpression>,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> i64 {
        if offset < Self::ARRAY_DATA_OFFSET
            || Self::try_array_root(destination, lists, definitions).is_none()
            || Self::has_array_data_header(destination, definitions)
        {
            return offset;
        }
        // dest 是数组对象 + (i<<k)，没有先加 kIl2CppSizeOfArray。
        // 访存 imm 仍从对象头起算，减 32 才是元素内位移。
        let root = Self::try_array_root(destination, lists, definitions).unwrap();
        if matches!(&root.kind, SemanticExpressionKind::Field { key, .. } if matches!(key.name.as_ref(), "_items" | "_array"))
            || Self::is_array_base(&root, lists)
        {
            offset - Self::ARRAY_DATA_OFFSET
        } else {
            offset
        }
    }

    /// C# `HasArrayDataHeader` (3882–3917)。
    fn has_array_data_header(
        destination: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current =
            Self::peel_conversions(&SemanticDefinitions::deref(destination, definitions));
        for _depth in 0..6 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
                && !Arc::ptr_eq(definition, &current)
            {
                current =
                    Self::peel_conversions(&SemanticDefinitions::deref(definition, definitions));
                continue;
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && matches!(operator.as_ref(), "+" | "add")
                && (SemanticConstants::try_int64(right) == Some(Self::ARRAY_DATA_OFFSET)
                    || SemanticConstants::try_int64(left) == Some(Self::ARRAY_DATA_OFFSET))
            {
                return true;
            }
            if matches!(&current.kind, SemanticExpressionKind::Call { display_name, .. } if matches!(display_name.as_ref(), "ToPointer" | "to.pointer"))
                || matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "ToPointer" | "to.pointer"))
            {
                return true;
            }
            return false;
        }
        false
    }

    fn piecewise_source(
        extras: &[SlotWrite],
        list_type: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        let element = Self::added_element_type(list_type, receiver, lookup)?;
        let mut source: Option<Arc<SemanticExpression>> = None;
        for write in extras {
            if write.field.is_none()
                && SemanticConstants::try_int64(&write.value) == Some(0)
                && write.leftover.is_none()
                && lookup
                    .find_instance_field(&element, write.offset, Some(&element))
                    .is_none()
            {
                continue;
            }
            let pieces: Vec<&Arc<SemanticExpression>> = match &write.leftover {
                Some(l) => vec![&write.value, l],
                None => vec![&write.value],
            };
            for piece in pieces {
                let read = Self::peel_conversions(&SemanticDefinitions::deref(piece, definitions));
                if !matches!(read.kind, SemanticExpressionKind::Field { .. }) {
                    return None;
                }
                let root = Self::root_of(&read)?;
                let TypeConstraint::ManagedValue { ty: root_type, .. } = &root.ty else {
                    return None;
                };
                if !matches!(
                    root.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) || !TypeKey::same_definition(root_type, &element)
                {
                    return None;
                }
                if source
                    .as_ref()
                    .is_some_and(|s| !FloatToIntSentinel::same_value(s, &root))
                {
                    return None;
                }
                if source.is_none() {
                    source = Some(root);
                }
            }
        }
        source
    }

    fn added_element_type(
        list_type: &TypeKey,
        _receiver: &Arc<SemanticExpression>,
        _lookup: &dyn IInstanceFieldLookup,
    ) -> Option<TypeKey> {
        // C# AddedElementType（3952–3971）先按 receiver 的字段布局取 T，取不到回退 List 参数。
        // 此处列表接收者已带实例化类型（list_type），直接回退其 Arguments[0]。
        if list_type.generic_arguments.len() == 1 {
            Some(list_type.generic_arguments[0].clone())
        } else {
            None
        }
    }

    /// C# `IsWholeAddedValue` (3796–3814)。
    fn is_whole_added_value(item: &Arc<SemanticExpression>) -> bool {
        let current = Self::peel_conversions(item);
        if matches!(
            current.ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
        ) {
            return false;
        }
        matches!(
            current.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::Call { .. }
        ) || matches!(&current.kind, SemanticExpressionKind::Field { key, .. }
            if matches!(current.ty, TypeConstraint::ManagedValue { .. })
                && !matches!(key.name.as_ref(), "x" | "y" | "z" | "w" | "X" | "Y" | "Z" | "W"))
    }

    /// C# `ModifiedAfterWholeWrite` (3782–3790)。
    fn modified_after_whole_write(
        extras: &[SlotWrite],
        item: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let whole = extras.iter().rposition(|write| {
            write.field.is_none()
                && write.leftover.is_none()
                && Self::same_add_item(&write.value, item, definitions)
        });
        whole.is_some_and(|whole| {
            extras[whole + 1..].iter().any(|write| {
                write.field.is_some() && !Self::is_tail_of_item(write, item, definitions)
            })
        })
    }

    /// C# `TryFinishAddedItem` (3706–3744)。返回 `(finished, inits)`。
    #[allow(clippy::too_many_arguments)]
    fn try_finish_added_item(
        method: &SemanticMethod,
        block: &SemanticBlock,
        list_type: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        item: Arc<SemanticExpression>,
        extras: &[SlotWrite],
        lookup: Option<&dyn IInstanceFieldLookup>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup_arc: Option<&Arc<dyn IInstanceFieldLookup>>,
    ) -> Option<(Arc<SemanticExpression>, Vec<SemanticStatement>)> {
        if extras.len() <= 1
            || extras
                .iter()
                .all(|write| Self::is_tail_of_item(write, &item, definitions))
            || (Self::is_whole_added_value(&item)
                && !Self::modified_after_whole_write(extras, &item, definitions))
        {
            return Some((item, Vec::new()));
        }
        Self::try_reconstruct_added_item(
            method,
            block,
            list_type,
            receiver,
            extras,
            lookup,
            definitions,
            lookup_arc,
        )
    }

    /// C# `TryReconstructAddedItem` (3973–4183)。返回 `(item, inits)`。
    /// 内嵌的 `TrySliceWideLane`（4032–4067）子臂需要 `Arc<dyn IInstanceFieldLookup>`，
    /// 由 `apply` 一路传下来。
    #[allow(clippy::too_many_arguments)]
    fn try_reconstruct_added_item(
        method: &SemanticMethod,
        block: &SemanticBlock,
        list_type: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        extras: &[SlotWrite],
        lookup: Option<&dyn IInstanceFieldLookup>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup_arc: Option<&Arc<dyn IInstanceFieldLookup>>,
    ) -> Option<(Arc<SemanticExpression>, Vec<SemanticStatement>)> {
        let lookup = lookup?;
        let element = Self::added_element_type(list_type, receiver, lookup)?;
        if extras.is_empty() {
            return None;
        }
        let evidence = block.statements.first()?.evidence.clone();
        let item_ty = TypeConstraint::ManagedValue {
            ty: element.clone(),
            evidence: evidence.clone(),
        };
        let dummy = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: -1,
                preferred_name: Some(Arc::from("item")),
                ssa_identity: 0,
            },
            ty: item_ty.clone(),
            evidence: evidence.clone(),
        });
        // 按写的顺序：元素里的字段路径（落在 dummy 上）和写进去的值。整颗写进元素
        // （`items[n] = a`）是底值：之前的写都被盖掉，item 从 a 抄起。
        let mut pieces: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        let mut basis: Option<Arc<SemanticExpression>> = None;
        for write in extras {
            if let Some(already) = &write.field {
                pieces.push((Self::reroot(already, &dummy), write.value.clone()));
                continue;
            }
            if write.offset == 0 && write.leftover.is_none() && {
                let peeled =
                    Self::peel_conversions(&SemanticDefinitions::deref(&write.value, definitions));
                matches!(&peeled.ty, TypeConstraint::ManagedValue { ty: whole_type, .. }
                        if TypeKey::same_definition(whole_type, &element))
            } {
                basis = Some(write.value.clone());
                pieces.clear();
                continue;
            }
            let resolved = match super::instance_offset_fields::InstanceOffsetFields::resolve(
                &element,
                write.offset,
                &dummy,
                lookup,
                Some(&element),
                &evidence,
                None,
            ) {
                Some(resolved) => Arc::new(resolved),
                None => continue,
            };
            // C# 内嵌 `TrySliceWideLane` (4032–4067)：一路写跨了多个字段 / 只盖住
            // 字段一部分时，把值按目标字段切片成多路写。
            let mut sliced = false;
            if let Some(lookup_arc) = lookup_arc
                && write.lane_width > 0
                && !matches!(write.value.ty, TypeConstraint::ManagedValue { .. })
                && !(SemanticConstants::try_int64(&write.value) == Some(0))
            {
                let spans_multiple_or_partial = match &resolved.ty {
                    TypeConstraint::ManagedValue { ty: nested_key, .. } => lookup_arc
                        .unboxed_instance_size(nested_key, Some(&element))
                        .is_some_and(|nested_size| nested_size != write.lane_width),
                    _ => false,
                } || Self::field_lane_bytes(&resolved.ty)
                    .is_some_and(|covered| covered < write.lane_width);
                if spans_multiple_or_partial
                    && let Some(sliced_pieces) =
                        super::access_path_folding::AccessPathFolding::try_slice_value_to_fields(
                            &element,
                            &dummy,
                            write.offset,
                            write.lane_width,
                            &write.value,
                            lookup_arc.clone(),
                            definitions,
                            &element,
                            &evidence,
                        )
                    && !sliced_pieces.is_empty()
                {
                    pieces.extend(sliced_pieces);
                    sliced = true;
                }
            }
            if !sliced {
                pieces.push((resolved.clone(), write.value.clone()));
                let (lane_parts, unexpressible) = Self::wider_lane_parts(
                    &element,
                    write,
                    &resolved,
                    &dummy,
                    lookup,
                    definitions,
                    &evidence,
                );
                if unexpressible {
                    return None;
                }
                pieces.extend(lane_parts);
            }
            // 成对写的第二路紧接在第一路之后：一路多宽是写指令自己说的。
            let next_offset = write.offset
                + if write.lane_width > 0 {
                    i64::from(write.lane_width)
                } else if let Some(bytes) = Self::field_lane_bytes(&resolved.ty) {
                    i64::from(bytes)
                } else {
                    i64::from(Self::lane_bytes(&write.value))
                };
            if let Some(leftover) = &write.leftover
                && let Some(next) = super::instance_offset_fields::InstanceOffsetFields::resolve(
                    &element,
                    next_offset,
                    &dummy,
                    lookup,
                    Some(&element),
                    &evidence,
                    None,
                )
            {
                pieces.push((Arc::new(next), leftover.clone()));
            }
        }

        // 写进嵌套分量收成整颗外层字段：只有这个外层字段下的每次分量写都认回同一颗
        // p 时才成立；各分量来自不同的值就照原路径写。
        let mut promoted: IndexMap<String, Option<Arc<SemanticExpression>>> = IndexMap::new();
        for (written, value) in &pieces {
            let SemanticExpressionKind::Field {
                receiver: Some(inner),
                ..
            } = &written.kind
            else {
                continue;
            };
            if !matches!(inner.kind, SemanticExpressionKind::Field { .. }) {
                continue;
            }
            let top = Self::top_instance_field(written);
            let top_name = match &top.kind {
                SemanticExpressionKind::Field { key, .. } => key.name.to_string(),
                _ => continue,
            };
            let repaired = Self::prefer_matching_vector(value, written, definitions);
            let parent = if Arc::ptr_eq(&repaired, value) {
                None
            } else {
                Some(repaired)
            };
            let next = match promoted.get(&top_name) {
                None => parent,
                Some(Some(seen)) => match &parent {
                    Some(parent) if FloatToIntSentinel::same_value(seen, parent) => {
                        Some(seen.clone())
                    }
                    _ => None,
                },
                Some(None) => None,
            };
            promoted.insert(top_name, next);
        }

        // 后面的写盖住前面的（同一路径，或前面那次写在它里面），前面那次作废。
        let mut writes: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        for (written, value) in &pieces {
            let is_nested = matches!(&written.kind, SemanticExpressionKind::Field { receiver: Some(inner), .. } if matches!(inner.kind, SemanticExpressionKind::Field { .. }));
            let (target, stored) = if !is_nested {
                (
                    written.clone(),
                    Self::prefer_matching_vector(value, written, definitions),
                )
            } else {
                let top = Self::top_instance_field(written);
                let top_name = match &top.kind {
                    SemanticExpressionKind::Field { key, .. } => key.name.to_string(),
                    _ => String::new(),
                };
                match promoted.get(&top_name) {
                    Some(Some(parent)) => (top, parent.clone()),
                    _ => (written.clone(), value.clone()),
                }
            };
            let path = Self::path_of(&target);
            writes.retain(|(earlier_target, _)| {
                let inner = Self::path_of(earlier_target);
                !(inner.len() >= path.len() && inner[..path.len()] == path[..])
            });
            writes.push((target, stored));
        }

        if writes.is_empty() && basis.is_none() {
            return None;
        }
        let id = Self::allocate_local_id(method);
        let item = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id,
                preferred_name: Some(Arc::from("item")),
                ssa_identity: 0,
            },
            ty: item_ty.clone(),
            evidence: evidence.clone(),
        });
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(writes.len() + 1);
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: item.clone(),
                value: basis.unwrap_or_else(|| {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: element.clone(),
                            arguments: Arc::from(Vec::<SemanticExpression>::new()),
                            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                            members: Arc::from(Vec::<FieldKey>::new()),
                            collection_items: Arc::from(Vec::<
                                khymics_core::ir::CollectionInitializerItem,
                            >::new()),
                        },
                        ty: item_ty.clone(),
                        evidence: evidence.clone(),
                    })
                }),
            },
            evidence: evidence.clone(),
        });
        for (target, value) in &writes {
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::reroot(target, &item),
                    value: value.clone(),
                },
                evidence: evidence.clone(),
            });
        }
        Some((item, statements))
    }

    /// C# `WiderLaneParts` (4184–4238)。返回 `(parts, unexpressible)`。
    #[allow(clippy::too_many_arguments)]
    fn wider_lane_parts(
        element: &TypeKey,
        write: &SlotWrite,
        resolved: &Arc<SemanticExpression>,
        dummy: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        evidence: &EvidenceSet,
    ) -> (
        Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)>,
        bool,
    ) {
        if write.lane_width <= 0
            || Self::field_lane_bytes(&resolved.ty).is_none()
            || Self::field_lane_bytes(&resolved.ty).unwrap() >= write.lane_width
            || matches!(write.value.ty, TypeConstraint::ManagedValue { .. })
        {
            return (Vec::new(), false);
        }
        let covered = Self::field_lane_bytes(&resolved.ty).unwrap();
        let load = SemanticDefinitions::deref(&write.value, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &load.kind
        else {
            return (Vec::new(), false);
        };
        if name.as_ref() != "load.unknown" || *access_width != write.lane_width {
            return (Vec::new(), false);
        }
        let mut leaves: Vec<(Arc<SemanticExpression>, i64, TypeConstraint)> = Vec::new();
        Self::collect_leaf_fields(element, dummy, 0, lookup, evidence, &mut leaves, 0);
        if !leaves.iter().any(|(_, offset, ty)| {
            *offset == write.offset && Self::field_lane_bytes(ty) == Some(covered)
        }) {
            return (Vec::new(), false);
        }
        let mut parts: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        for (path, offset, ty) in &leaves {
            let relative = offset - write.offset;
            if relative < i64::from(covered) || relative >= i64::from(write.lane_width) {
                continue;
            }
            let Some(width) = Self::field_lane_bytes(ty) else {
                return (Vec::new(), true);
            };
            if width <= 0
                || relative % i64::from(width) != 0
                || relative + i64::from(width) > i64::from(write.lane_width)
            {
                return (Vec::new(), true);
            }
            parts.push((
                path.clone(),
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("load.compound_part"),
                        arguments: Arc::from(vec![
                            SemanticExpression::clone(&*write.value),
                            SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: khymics_core::ir::ConstValue::I64(
                                        relative / i64::from(width),
                                    ),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 32,
                                    signedness: khymics_core::ir::Signedness::Signed,
                                    evidence: evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: evidence.clone(),
                            },
                        ]),
                        access: None,
                        is_slot_address: false,
                        access_width: width,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::new()),
                        argument_registers: Arc::from(Vec::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: ty.clone(),
                    evidence: evidence.clone(),
                }),
            ));
        }
        (parts, false)
    }

    /// C# `CollectLeafFields` (4241–4267)。
    fn collect_leaf_fields(
        owner: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        start: i64,
        lookup: &dyn IInstanceFieldLookup,
        evidence: &EvidenceSet,
        leaves: &mut Vec<(Arc<SemanticExpression>, i64, TypeConstraint)>,
        depth: usize,
    ) {
        if depth > 3 {
            return;
        }
        let Some(layout) = lookup.value_type_instance_fields(owner, Some(owner)) else {
            return;
        };
        let mut fields: Vec<_> = layout.iter().cloned().collect();
        fields.sort_by_key(|field| field.offset);
        for field in &fields {
            let path = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: field.ty.clone(),
                evidence: evidence.clone(),
            });
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty
                && lookup
                    .value_type_instance_fields(nested, Some(owner))
                    .is_some()
            {
                Self::collect_leaf_fields(
                    nested,
                    &path,
                    start + i64::from(field.offset),
                    lookup,
                    evidence,
                    leaves,
                    depth + 1,
                );
                continue;
            }
            leaves.push((path, start + i64::from(field.offset), field.ty.clone()));
        }
    }

    /// C# `FieldLaneBytes` (4269–4276)。
    fn field_lane_bytes(field: &TypeConstraint) -> Option<i32> {
        match field {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Integer { width, .. } | TypeConstraint::Float { width, .. }
                if *width == 64 =>
            {
                Some(8)
            }
            TypeConstraint::Integer { width, .. } | TypeConstraint::Float { width, .. }
                if *width == 32 =>
            {
                Some(4)
            }
            _ => None,
        }
    }

    /// C# `LaneBytes` (4278–4285)。
    fn lane_bytes(value: &SemanticExpression) -> i32 {
        match &value.ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::Integer { width, .. } | TypeConstraint::Float { width, .. }
                if *width == 64 =>
            {
                8
            }
            _ => 4,
        }
    }

    /// C# `Reroot` (4287–4291)：字段链换一个最里面的接收者，类型照旧。
    fn reroot(
        field: &Arc<SemanticExpression>,
        root: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return field.clone();
        };
        let new_receiver = match receiver {
            Some(inner) if matches!(inner.kind, SemanticExpressionKind::Field { .. }) => {
                Self::reroot(inner, root)
            }
            _ => root.clone(),
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: key.clone(),
                receiver: Some(new_receiver),
                is_static: *is_static,
            },
            ty: field.ty.clone(),
            evidence: field.evidence.clone(),
        })
    }

    /// C# `PathOf` (4294–4304)：从最里面往外的字段名。
    fn path_of(field: &Arc<SemanticExpression>) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        let mut current = Some(field.clone());
        while let Some(node) = current {
            match &node.kind {
                SemanticExpressionKind::Field { key, receiver, .. } => {
                    names.push(key.name.to_string());
                    current = receiver.clone();
                }
                _ => break,
            }
        }
        names.reverse();
        names
    }

    /// C# `TopInstanceField` (4306–4315)。
    fn top_instance_field(field: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = field.clone();
        loop {
            let inner = match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.kind, SemanticExpressionKind::Field { .. }) => {
                    receiver.clone()
                }
                _ => break,
            };
            current = inner;
        }
        current
    }

    /// C# `PreferMatchingVector` (4317–4345)。
    fn prefer_matching_vector(
        value: &Arc<SemanticExpression>,
        destination: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let peeled = Self::peel_conversions(&SemanticDefinitions::deref(value, definitions));
        let SemanticExpressionKind::Field {
            key: component_key,
            receiver: Some(parent),
            ..
        } = &peeled.kind
        else {
            return value.clone();
        };
        if !matches!(
            component_key.name.as_ref(),
            "x" | "y" | "z" | "w" | "X" | "Y" | "Z" | "W"
        ) {
            return value.clone();
        }
        let dest_name = match &destination.kind {
            SemanticExpressionKind::Field { key, .. } => key.name.clone(),
            _ => return value.clone(),
        };
        if dest_name == component_key.name
            && matches!(&destination.kind, SemanticExpressionKind::Field { receiver: Some(inner), .. } if matches!(inner.kind, SemanticExpressionKind::Field { .. }))
        {
            return parent.clone();
        }
        if matches!(destination.ty, TypeConstraint::ManagedValue { .. })
            && matches!(component_key.name.as_ref(), "x" | "X")
        {
            return parent.clone();
        }
        value.clone()
    }

    /// C# `NextLocalId` (4362–4376)。
    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = 0;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && *id > max
                {
                    max = *id;
                }
            }
        }
        max + 1
    }

    /// C# `AllocateLocalId` (4351–4361)。
    /// NOTE(port): C# 按方法对象身份缓存 NextLocal 计数器；Rust 侧以方法引用地址 +
    /// 当前 NextLocalId 的较大者作单调计数（同地址复用时计数只会跳号、不会撞号）。
    fn allocate_local_id(method: &SemanticMethod) -> i32 {
        thread_local! {
            static NEXT_ITEM_LOCAL: RefCell<IndexMap<usize, i32>> = RefCell::new(IndexMap::new());
        }
        let key = method as *const SemanticMethod as usize;
        let floor = Self::next_local_id(method);
        let next = NEXT_ITEM_LOCAL.with(|cache| {
            let mut cache = cache.borrow_mut();
            let entry = cache.entry(key).or_insert(floor);
            let allocated = (*entry).max(floor);
            *entry = allocated + 1;
            allocated
        });
        next
    }

    /// C# `TryFoldCapacity` (964–1155)。
    fn try_fold_capacity(
        method: &SemanticMethod,
        block: &SemanticBlock,
        lists: &IndexMap<i32, TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        consumed: &mut IndexSet<(i32, usize)>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        lookup_arc: Option<&Arc<dyn IInstanceFieldLookup>>,
        blocks: &BlockMap<'_>,
        incoming: &IndexMap<i32, i32>,
        receivers: &ListReceiverCache,
    ) -> Option<(IndexMap<i32, SemanticBlock>, i32)> {
        let SemanticStatementKind::ConditionalBranch {
            true_block: branch_true,
            false_block: branch_false,
            ..
        } = &block.statements.last()?.kind
        else {
            return None;
        };
        let branch_true = *branch_true;
        let branch_false = *branch_false;
        let branch_evidence = block.statements.last().unwrap().evidence.clone();
        let true_arm = Self::try_skip_empty_gotos(blocks, branch_true)?;
        let false_arm = Self::try_skip_empty_gotos(blocks, branch_false)?;
        if true_arm == false_arm {
            return None;
        }
        let trace_fold = crate::cached_env!("IL2CPP_TRACE_ADDFOLD") == Some("1");

        for (receiver, list_type) in Self::receivers_with_evidence(receivers, &branch_evidence) {
            let Some(true_block) = blocks.get(&true_arm) else {
                continue;
            };
            let Some(true_scanned) = Self::try_capacity_arm(
                method,
                true_block,
                &blocks,
                incoming,
                &receiver,
                &list_type,
                lists,
                definitions,
                lookup,
                lookup_arc,
            ) else {
                continue;
            };
            let Some(false_block) = blocks.get(&false_arm) else {
                continue;
            };
            let Some(false_scanned) = Self::try_capacity_arm(
                method,
                false_block,
                &blocks,
                incoming,
                &receiver,
                &list_type,
                lists,
                definitions,
                lookup,
                lookup_arc,
            ) else {
                continue;
            };
            let true_item = true_scanned.item.clone();
            let false_item = false_scanned.item.clone();
            if true_item.is_none() || false_item.is_none() {
                continue;
            }
            let items_match = Self::same_add_item(
                true_item.as_ref().unwrap(),
                false_item.as_ref().unwrap(),
                definitions,
            ) || (!true_scanned.inits.is_empty()
                || !false_scanned.inits.is_empty());
            if !items_match
                || true_scanned.resize == false_scanned.resize
                || !Self::same_arm_exit(
                    true_scanned.exit.as_ref(),
                    true_scanned.join,
                    false_scanned.exit.as_ref(),
                    false_scanned.join,
                    &blocks,
                )
            {
                if trace_fold {
                    eprintln!(
                        "[addfold] {} B{} 两臂对不上 true_resize={} false_resize={}",
                        method.method, block.id, true_scanned.resize, false_scanned.resize
                    );
                }
                continue;
            }

            let mut removed: IndexSet<(i32, usize)> = IndexSet::new();
            removed.extend(true_scanned.removed.iter().copied());
            removed.extend(false_scanned.removed.iter().copied());
            if removed.iter().any(|item| consumed.contains(item)) {
                continue;
            }

            let (resize_arm, resize_join) = if true_scanned.resize {
                (true_arm, true_scanned.join)
            } else {
                (false_arm, false_scanned.join)
            };
            let after_resize = Self::after_resize_assignments(
                &blocks,
                resize_arm,
                resize_join,
                &receiver,
                definitions,
            );

            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements[..block.statements.len() - 1]
                .iter()
                .enumerate()
            {
                if Self::is_version_bump(statement, &receiver, definitions) {
                    consumed.insert((block.id, index));
                    continue;
                }
                statements.push(statement.clone());
            }

            let (capacity_item, capacity_inits, resize_item, resize_inits, resize_removed) =
                if true_scanned.resize {
                    (
                        false_item.clone(),
                        false_scanned.inits.clone(),
                        true_item.clone(),
                        true_scanned.inits.clone(),
                        &true_scanned.removed,
                    )
                } else {
                    (
                        true_item.clone(),
                        true_scanned.inits.clone(),
                        false_item.clone(),
                        false_scanned.inits.clone(),
                        &false_scanned.removed,
                    )
                };
            let built_in_resize = resize_item.as_ref().is_some_and(|item| {
                let peeled = Self::peel_conversions(item);
                let SemanticExpressionKind::Local { id: built_id, .. } = &peeled.kind else {
                    return false;
                };
                resize_removed.iter().any(|(arm_block_id, pos)| {
                    blocks.get(arm_block_id).is_some_and(|arm_block| {
                        *pos < arm_block.statements.len()
                            && Self::writes_into(&arm_block.statements[*pos], *built_id)
                    })
                })
            });
            let whole_resize_value = resize_inits.is_empty()
                && !built_in_resize
                && Self::is_whole_element_value(resize_item.as_ref(), &list_type, lookup);
            let (added_item, inits): (Arc<SemanticExpression>, Vec<SemanticStatement>) =
                if whole_resize_value {
                    (resize_item.clone().unwrap(), Vec::new())
                } else if !capacity_inits.is_empty() {
                    (capacity_item.clone().unwrap(), capacity_inits.clone())
                } else if !resize_inits.is_empty() {
                    (resize_item.clone().unwrap(), resize_inits.clone())
                } else {
                    (
                        Self::prefer_value_item(
                            true_item.as_ref().unwrap(),
                            false_item.as_ref().unwrap(),
                            definitions,
                            Self::element_by_value(&list_type, lookup),
                        ),
                        Vec::new(),
                    )
                };
            if built_in_resize && Arc::ptr_eq(&added_item, resize_item.as_ref().unwrap()) {
                let carried_written = resize_item.as_ref().is_some_and(|item| {
                    let peeled = Self::peel_conversions(item);
                    let SemanticExpressionKind::Local { id: carried, .. } = &peeled.kind else {
                        return false;
                    };
                    inits.iter().any(|init| Self::writes_into(init, *carried))
                });
                if !carried_written {
                    if trace_fold {
                        eprintln!(
                            "[addfold] {} B{} 不收：实参是慢路径里拼的，拼它的写没有跟到 Add 前面",
                            method.method, block.id
                        );
                    }
                    continue;
                }
            }

            statements.extend(Self::arm_copies_of_arms(
                &added_item,
                &blocks,
                &[
                    (true_arm, true_scanned.join),
                    (false_arm, false_scanned.join),
                ],
            ));
            statements.extend(inits.iter().cloned());
            let add_receiver =
                Self::resize_receiver(&blocks, resize_arm, resize_join, &receiver, definitions)
                    .unwrap_or_else(|| receiver.clone());
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::add_call(
                        &list_type,
                        &add_receiver,
                        &added_item,
                        &branch_evidence,
                        lookup,
                    ),
                },
                evidence: branch_evidence.clone(),
            });
            statements.extend(after_resize.iter().cloned());
            let exit_stmt = true_scanned
                .exit
                .clone()
                .or_else(|| false_scanned.exit.clone())
                .unwrap_or_else(|| SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: resize_join,
                    },
                    evidence: branch_evidence.clone(),
                });
            statements.push(exit_stmt);

            let removed_from_ids: IndexSet<i32> = removed.iter().map(|(id, _)| *id).collect();
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: Self::covering_handlers(method, block, &removed_from_ids),
                },
            );
            for (removed_id, index) in removed.iter() {
                if *removed_id == block.id || consumed.contains(&(*removed_id, *index)) {
                    continue;
                }
                consumed.insert((*removed_id, *index));
                rewritten.insert(
                    *removed_id,
                    Self::without_consumed(blocks, *removed_id, consumed),
                );
            }
            return Some((rewritten, 1));
        }
        None
    }

    fn is_whole_element_value(
        item: Option<&Arc<SemanticExpression>>,
        list_type: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        // C# IsWholeElementValue（3750–3780）：实参是元素类型的整颗值（局部/字段/NewObject，
        // 且布局与 T 对得齐）。此处只认「已 typed 到 T 的值」形状，布局细节保守。
        let Some(item) = item else {
            return false;
        };
        if list_type.generic_arguments.len() != 1 {
            return false;
        }
        let element = &list_type.generic_arguments[0];
        match &item.ty {
            TypeConstraint::ManagedValue { ty, .. } => TypeKey::same_definition(ty, element),
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => {
                TypeKey::same_definition(ty, element)
                    && lookup.is_some_and(|l| l.is_value_type(element, None) == Some(true))
            }
            _ => false,
        }
    }

    /// C# `RefineAddedItems` (2344–2395)。
    fn refine_added_items(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let lists = Self::list_locals(&method);
        let mut elements: IndexMap<i32, TypeKey> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                if let SemanticExpressionKind::Call {
                    display_name,
                    receiver: Some(receiver),
                    arguments,
                    ..
                } = &expression.kind
                    && display_name.as_ref() == "Add"
                    && arguments.len() == 1
                    && let SemanticExpressionKind::Local {
                        id: receiver_id, ..
                    } = &receiver.kind
                    && let SemanticExpressionKind::Local { id: item_id, .. } = &arguments[0].kind
                    && let Some(list_type) = lists.get(receiver_id)
                    && list_type.generic_arguments.len() == 1
                    && !Self::keeps_scalar_type(
                        &arguments[0],
                        &list_type.generic_arguments[0],
                        lookup,
                    )
                {
                    elements.insert(*item_id, list_type.generic_arguments[0].clone());
                }
            });
        }
        if elements.is_empty() {
            return method;
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                match Self::refine_statement_ref(statement, &elements, lookup) {
                    Some(next) => {
                        if !changed {
                            statements.extend(block.statements[..index].iter().cloned());
                            changed = true;
                        }
                        statements.push(next);
                    }
                    None => {
                        if changed {
                            statements.push(statement.clone());
                        }
                    }
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn refine_statement_ref(
        statement: &SemanticStatement,
        elements: &IndexMap<i32, TypeKey>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticStatement> {
        let closed = Self::close_shared_occurrences_ref(statement, elements, lookup);
        let base: &SemanticStatement = closed.as_ref().unwrap_or(statement);
        let changed_base = closed.is_some();
        match &base.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_target = Self::refine_expression_owned(target, elements, lookup);
                let new_value = Self::refine_expression_owned(value, elements, lookup);
                let target_changed = new_target.is_some();
                let new_target_arc = match new_target {
                    Some(next) => Arc::new(next),
                    None => target.clone(),
                };
                let mut value_changed = new_value.is_some();
                let mut new_value_arc = match new_value {
                    Some(next) => Arc::new(next),
                    None => value.clone(),
                };
                if let SemanticExpressionKind::Local { id, .. } = &new_target_arc.kind
                    && let Some(element) = elements.get(id)
                    && matches!(new_value_arc.kind, SemanticExpressionKind::NewObject { .. })
                {
                    new_value_arc = Arc::new(Self::retype_to(&new_value_arc, element, lookup));
                    value_changed = true;
                }
                if !target_changed && !value_changed && !changed_base {
                    return None;
                }
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target_arc,
                        value: new_value_arc,
                    },
                    evidence: base.evidence.clone(),
                })
            }
            SemanticStatementKind::Expression { value } => {
                let new_value = Self::refine_expression_owned(value, elements, lookup);
                if new_value.is_none() && !changed_base {
                    return None;
                }
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: new_value.map(Arc::new).unwrap_or_else(|| value.clone()),
                    },
                    evidence: base.evidence.clone(),
                })
            }
            SemanticStatementKind::Return {
                value: Some(returned),
            } => {
                let new_value = Self::refine_expression_owned(returned, elements, lookup);
                if new_value.is_none() && !changed_base {
                    return None;
                }
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(new_value.map(Arc::new).unwrap_or_else(|| returned.clone())),
                    },
                    evidence: base.evidence.clone(),
                })
            }
            _ => {
                if changed_base {
                    Some(base.clone())
                } else {
                    None
                }
            }
        }
    }

    fn close_shared_occurrences_ref(
        statement: &SemanticStatement,
        elements: &IndexMap<i32, TypeKey>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticStatement> {
        let stale = |expr: &SemanticExpression| -> bool {
            let SemanticExpressionKind::Local { id, .. } = &expr.kind else {
                return false;
            };
            let Some(element) = elements.get(id) else {
                return false;
            };
            let Some(current) = Self::type_key_of(&expr.ty) else {
                return false;
            };
            TypeKey::same_definition(&current, element)
                && !super::access_path_facts::same_type(Some(&current), Some(element))
        };
        let any_stale =
            SemanticExpressionWalk::any_statement(statement, &mut |expr| stale(expr));
        if !any_stale {
            return None;
        }
        Some(SemanticExpressionMap::map_statement(statement, &|expr| {
            if stale(&expr)
                && let SemanticExpressionKind::Local { id, .. } = &expr.kind
                && let Some(element) = elements.get(id)
            {
                Arc::new(Self::retype_to(&expr, element, lookup))
            } else {
                expr
            }
        }))
    }

    fn refine_expression_owned(
        expression: &SemanticExpression,
        elements: &IndexMap<i32, TypeKey>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(element) = elements.get(id)
        {
            return Some(Self::retype_to(expression, element, lookup));
        }
        let next: Option<SemanticExpression> = match &expression.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = Self::refine_all_ref(arguments, elements, lookup);
                new_arguments.map(|arguments| SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments,
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Call { .. } => {
                let SemanticExpressionKind::Call {
                    method,
                    display_name,
                    receiver,
                    arguments,
                    dispatch,
                    parameter_types,
                    structure_return,
                    inlined_accessor,
                    inlined_field,
                    hidden_method_info,
                    runtime_method_stack_offset,
                    generic_arguments_proven,
                    instance_value_return,
                    usage_instance,
                    receiver_read,
                    limited_argument,
                    is_fully_shared_callee,
                    shared_generic_pointer_param_mask,
                    ..
                } = &expression.kind
                else {
                    unreachable!()
                };
                let new_receiver = receiver.as_ref().and_then(|r| {
                    Self::refine_expression_owned(r, elements, lookup).map(Arc::new)
                });
                let new_arguments = Self::refine_all_ref(arguments, elements, lookup);
                if new_receiver.is_none() && new_arguments.is_none() {
                    None
                } else {
                    Some(SemanticExpression {
                        kind: SemanticExpressionKind::Call {
                            method: method.clone(),
                            display_name: display_name.clone(),
                            receiver: new_receiver.or_else(|| receiver.clone()),
                            arguments: new_arguments.unwrap_or_else(|| arguments.clone()),
                            dispatch: *dispatch,
                            parameter_types: parameter_types.clone(),
                            structure_return: structure_return.clone(),
                            inlined_accessor: *inlined_accessor,
                            inlined_field: inlined_field.clone(),
                            hidden_method_info: hidden_method_info.clone(),
                            runtime_method_stack_offset: *runtime_method_stack_offset,
                            generic_arguments_proven: *generic_arguments_proven,
                            instance_value_return: instance_value_return.clone(),
                            usage_instance: usage_instance.clone(),
                            receiver_read: *receiver_read,
                            limited_argument: *limited_argument,
                            is_fully_shared_callee: *is_fully_shared_callee,
                            shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = receiver.as_ref().and_then(|r| {
                    Self::refine_expression_owned(r, elements, lookup).map(Arc::new)
                });
                new_receiver.map(|receiver| SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: Some(receiver),
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => return None,
        };
        let candidate = next.as_ref().unwrap_or(expression);
        if let SemanticExpressionKind::NewObject { .. } = &candidate.kind
            && let Some(current) = Self::type_key_of(&candidate.ty)
            && Self::has_erased_generic_argument(&current)
        {
            let mut unique_match: Option<TypeKey> = None;
            let mut ambiguous = false;
            for candidate in elements.values() {
                if !TypeKey::same_definition(&current, candidate)
                    || super::access_path_facts::same_type(Some(&current), Some(candidate))
                {
                    continue;
                }
                if unique_match.as_ref().is_some_and(|existing| {
                    !super::access_path_facts::same_type(Some(existing), Some(candidate))
                }) {
                    ambiguous = true;
                    break;
                }
                unique_match = Some(candidate.clone());
            }
            if !ambiguous && let Some(element) = unique_match {
                return Some(Self::retype_to(candidate, &element, lookup));
            }
        }
        next
    }

    fn refine_all_ref(
        arguments: &Arc<[SemanticExpression]>,
        elements: &IndexMap<i32, TypeKey>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<[SemanticExpression]>> {
        if arguments.is_empty() {
            return None;
        }
        let mut changed = false;
        let mut result: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for argument in arguments.iter() {
            match Self::refine_expression_owned(argument, elements, lookup) {
                Some(next) => {
                    changed = true;
                    result.push(next);
                }
                None => result.push(argument.clone()),
            }
        }
        if changed {
            Some(Arc::from(result))
        } else {
            None
        }
    }

    fn has_erased_generic_argument(ty: &TypeKey) -> bool {
        if ty.generic_arguments.is_empty() {
            return false;
        }
        ty.generic_arguments.iter().any(|arg| {
            matches!(
                arg.name.as_ref(),
                "Object"
                    | "__Il2CppFullySharedGenericType"
                    | "__Il2CppFullySharedGenericStructType"
                    | "Int32Enum"
            ) || Self::is_bare_type_parameter(arg)
                || Self::has_erased_generic_argument(arg)
        })
    }

    fn is_bare_type_parameter(ty: &TypeKey) -> bool {
        // NOTE(port): C# 用 FactDbSemanticAdapters.IsBareTypeParameter（前端适配层）；
        // 本地以「无程序集 + 名字以 T 开头（余为数字）」近似裸类型形参。
        ty.assembly.is_empty()
            && ty.name.starts_with('T')
            && ty.name.len() > 1
            && ty.name[1..].chars().all(|c| c.is_ascii_digit())
    }

    /// C# `DropAbsorbedValueTypeMemcpy` (391–474)。
    fn drop_absorbed_value_type_memcpy(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (Option<SemanticMethod>, i32) {
        let Some(lookup) = lookup else {
            return (None, 0);
        };
        let lists = Self::list_locals(method);
        if lists.is_empty() {
            return (None, 0);
        }
        let definitions = SemanticDefinitions::collect(method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut dropped = 0i32;
        for block in &method.blocks {
            let mut replacements: IndexMap<usize, SemanticStatement> = IndexMap::new();
            let mut skip: IndexSet<usize> = IndexSet::new();
            for (index, statement) in block.statements.iter().enumerate() {
                let Some((dest, src, size)) = Self::try_memcpy_operands(statement, &definitions)
                else {
                    continue;
                };
                let Some((add, add_index)) = Self::try_nearby_add(&block.statements, index) else {
                    continue;
                };
                let Some(element) = Self::try_list_element_of_add(&add, &lists) else {
                    continue;
                };
                let Some(stride) = lookup.unboxed_instance_size(&element, None) else {
                    continue;
                };
                if !sizes_match(i32::from(stride), size) {
                    continue;
                }
                let SemanticExpressionKind::Call { arguments, .. } = &add.kind else {
                    continue;
                };
                if arguments.is_empty() {
                    continue;
                }
                let item = Arc::new(arguments[0].clone());
                if Self::same_add_item(&src, &item, &definitions) {
                    skip.insert(index);
                    continue;
                }
                if Self::same_add_item(&dest, &item, &definitions)
                    && Self::is_recovered_value(&src, &definitions)
                {
                    replacements.insert(
                        add_index,
                        Self::replace_add_item(&block.statements[add_index], &src),
                    );
                    skip.insert(index);
                }
            }
            if skip.is_empty() && replacements.is_empty() {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for (index, statement) in block.statements.iter().enumerate() {
                if skip.contains(&index) {
                    dropped += 1;
                    continue;
                }
                statements.push(
                    replacements
                        .get(&index)
                        .cloned()
                        .unwrap_or_else(|| statement.clone()),
                );
            }
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
        if rewritten.is_empty() {
            (None, 0)
        } else {
            (
                Some(SemanticReachability::keep_reachable(method, &rewritten)),
                dropped,
            )
        }
    }

    fn try_nearby_add(
        statements: &[SemanticStatement],
        memcpy_index: usize,
    ) -> Option<(Arc<SemanticExpression>, usize)> {
        for index in (memcpy_index + 1)..statements.len().min(memcpy_index + 5) {
            if let Some(add) = Self::try_add_call(&statements[index]) {
                return Some((add, index));
            }
        }
        let low = memcpy_index.saturating_sub(4);
        for index in (low..memcpy_index).rev() {
            if Self::try_add_call(&statements[index]).is_some() {
                let add = Self::try_add_call(&statements[index]).unwrap();
                return Some((add, index));
            }
        }
        None
    }

    fn try_add_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        match &value.kind {
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if display_name.as_ref() == "Add" && arguments.len() == 1 => Some(value.clone()),
            _ => None,
        }
    }

    fn try_list_element_of_add(
        add: &Arc<SemanticExpression>,
        lists: &IndexMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method,
            receiver: Some(receiver),
            ..
        } = &add.kind
        else {
            return None;
        };
        if let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && let Some(list_type) = lists.get(id)
            && list_type.generic_arguments.len() == 1
        {
            return Some(list_type.generic_arguments[0].clone());
        }
        if let Some(method_key) = method
            && method_key.declaring_type.generic_arguments.len() == 1
            && Self::is_list(&method_key.declaring_type)
        {
            return Some(method_key.declaring_type.generic_arguments[0].clone());
        }
        None
    }

    fn try_memcpy_operands(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64)> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(
            name.as_ref(),
            "call.memcpy"
                | "memcpy"
                | "call.memmove"
                | "memmove"
                | "call.unknown"
                | "call.indirect"
        ) {
            return None;
        }
        // NOTE(port): C# 经 MethodInfoCallFolding.WithoutCompilerHiddenMethodInfo 剥隐藏
        // MethodInfo 实参；Rust 侧无该 helper，取前三实参（隐藏参通常在末尾，不影响 dest/src/size）。
        if arguments.len() < 3 {
            return None;
        }
        let size = SemanticConstants::try_int64(&SemanticDefinitions::deref(
            &Arc::new(arguments[2].clone()),
            definitions,
        ))?;
        if !(16..=4096).contains(&size) {
            return None;
        }
        Some((
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            size,
        ))
    }

    fn is_recovered_value(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::peel_conversions(&SemanticDefinitions::deref(expression, definitions));
        matches!(current.ty, TypeConstraint::ManagedValue { .. })
            && matches!(current.kind, SemanticExpressionKind::Local { .. })
            || matches!(
                current.kind,
                SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::NewObject { .. }
            )
    }

    fn replace_add_item(
        statement: &SemanticStatement,
        item: &Arc<SemanticExpression>,
    ) -> SemanticStatement {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return statement.clone();
        };
        let SemanticExpressionKind::Call { .. } = &value.kind else {
            return statement.clone();
        };
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments: _,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } = &value.kind
        else {
            unreachable!()
        };
        SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: receiver.clone(),
                        arguments: Arc::from(vec![SemanticExpression::clone(&*item)]),
                        dispatch: *dispatch,
                        parameter_types: parameter_types.clone(),
                        structure_return: structure_return.clone(),
                        inlined_accessor: *inlined_accessor,
                        inlined_field: inlined_field.clone(),
                        hidden_method_info: hidden_method_info.clone(),
                        runtime_method_stack_offset: *runtime_method_stack_offset,
                        generic_arguments_proven: *generic_arguments_proven,
                        instance_value_return: instance_value_return.clone(),
                        usage_instance: usage_instance.clone(),
                        receiver_read: *receiver_read,
                        limited_argument: *limited_argument,
                        is_fully_shared_callee: *is_fully_shared_callee,
                        shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                    },
                    ty: value.ty.clone(),
                    evidence: value.evidence.clone(),
                }),
            },
            evidence: statement.evidence.clone(),
        }
    }
}

/// C# `SlotWrite` record struct (700–705)。
#[derive(Clone)]
struct SlotWrite {
    offset: i64,
    value: Arc<SemanticExpression>,
    leftover: Option<Arc<SemanticExpression>>,
    field: Option<Arc<SemanticExpression>>,
    lane_width: i32,
}

fn self_slot_write(
    offset: i64,
    value: Arc<SemanticExpression>,
    leftover: Option<Arc<SemanticExpression>>,
    lane_width: i32,
) -> SlotWrite {
    SlotWrite {
        offset,
        value,
        leftover,
        field: None,
        lane_width,
    }
}

/// C# `PairLaneWidth` (708–709)。
fn pair_lane_width_stmt(
    statement: &SemanticStatement,
    leftover: Option<&Arc<SemanticExpression>>,
) -> i32 {
    if leftover.is_some()
        && let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind
        && *access_width > 0
        && access_width % 2 == 0
    {
        *access_width / 2
    } else {
        0
    }
}

/// C# `SizesMatch` (544–546)。
fn sizes_match(stride: i32, size: i64) -> bool {
    i64::from(stride) == size
        || (stride > 0 && size > i64::from(stride) && size - i64::from(stride) < 8 && size % 8 == 0)
}

struct CapacityArm {
    item: Option<Arc<SemanticExpression>>,
    removed: IndexSet<(i32, usize)>,
    join: i32,
    resize: bool,
    inits: Vec<SemanticStatement>,
    exit: Option<SemanticStatement>,
}
