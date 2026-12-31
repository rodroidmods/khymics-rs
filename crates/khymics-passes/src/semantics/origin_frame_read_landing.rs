//! Port of `Khymics.Decompiler/Semantics/OriginFrameReadLanding.cs`.
//!
//! 帧上的读落到它读到的值上（docs/ORIGIN_ENGINE.md §8，帧模型接管的第一步）。
//! 这一步只落「那颗值的线性形正好是一颗入口值」的；经指针的读/写改写成字面上的帧访问。
//!
//! NOTE(port): C# 按 `SemanticDump.Expression` 的写法字符串登记替换结点；Rust 无表达式
//! dump，按表达式值相等登记（重建后的结点保留 evidence，相等成立）。
//! `AccessPathFolding.WithBlocks`（F1 未落地）本地镜像 `with_blocks`；跳转表后继用
//! `SemanticReachability.statement_successors`（已落地版本）。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    SsaOperation, SsaValueId, TypeConstraint,
};

use super::access_path_folding::AccessPathFolding;
use super::origin_frame_nodes::OriginFrameNodes;
use super::origin_semantic_frame::OriginSemanticFrame;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use crate::analysis::origins::frame_contents::FrameContents;
use crate::analysis::origins::linear_form::{LinearForm, OriginRootKind};
use crate::analysis::origins::origin_analysis::{AddressKind, OriginFacts};
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::specialization::runtime_specializer::operation_match_key;

pub struct OriginFrameReadLanding;

impl OriginFrameReadLanding {
    pub fn apply(
        method: SemanticMethod,
        inlined_at: Option<&IndexMap<i32, SsaOperation>>,
    ) -> (SemanticMethod, i32) {
        let (Some(facts), Some(types)) = (OriginScope::current(), OriginScope::current_types())
        else {
            return (method, 0);
        };
        let mut has_read = false;
        'scan: for block in &method.blocks {
            for statement in block.statements.iter() {
                if SemanticExpressionWalk::any_statement(statement, &mut |expr| {
                    Self::is_read(expr)
                }) {
                    has_read = true;
                    break 'scan;
                }
            }
        }
        if !has_read {
            return (method, 0);
        }
        let frame = OriginSemanticFrame::for_frame(&facts, &types, &method);
        if !frame.is_usable {
            return (method, 0);
        }
        let empty = IndexMap::new();
        let inlined_at = inlined_at.unwrap_or(&empty);
        Session::new(method, facts, frame, inlined_at).run()
    }

    fn is_read(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
    }

    fn is_access(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound"))
    }
}

struct Session {
    method: SemanticMethod,
    facts: OriginFacts,
    frame: std::rc::Rc<FrameContents<'static>>,
    inlined_at: IndexMap<i32, SsaOperation>,
    assignments: IndexMap<i32, i32>,
    assigned_parameters: IndexSet<i32>,
    nodes2: OriginFrameNodes,
    stores: IndexMap<(i32, usize), SemanticStatement>,
    frame_base: Option<Option<(Arc<SemanticExpression>, i64)>>,
    known: IndexMap<i32, LinearForm>,
    pairs: IndexMap<i32, (SsaOperation, i64)>,
    nodes: IndexMap<(i32, usize), Vec<(SemanticExpression, Arc<SemanticExpression>)>>,
    values: khymics_core::FxIndexMap<(i32, usize), Arc<SemanticExpression>>,
    landed: i32,
}

impl Session {
    fn new(
        method: SemanticMethod,
        facts: OriginFacts,
        frame: std::rc::Rc<FrameContents<'static>>,
        inlined_at: &IndexMap<i32, SsaOperation>,
    ) -> Self {
        let nodes2 = OriginFrameNodes::new(
            facts.clone_for_frame(),
            &method,
            Some(frame.shallow_clone()),
        );
        Self {
            method,
            facts,
            frame,
            inlined_at: inlined_at.clone(),
            assignments: IndexMap::new(),
            assigned_parameters: IndexSet::new(),
            nodes2,
            stores: IndexMap::new(),
            frame_base: None,
            known: IndexMap::new(),
            pairs: IndexMap::new(),
            nodes: IndexMap::new(),
            values: khymics_core::FxIndexMap::default(),
            landed: 0,
        }
    }

    fn run(mut self) -> (SemanticMethod, i32) {
        for statement in self
            .method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            match &target.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    *self.assignments.entry(*id).or_insert(0) += 1;
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    self.assigned_parameters.insert(*index);
                }
                _ => {}
            }
        }

        let trace = crate::cached_env!("IL2CPP_TRACE_ORIGINS") == Some("1");
        let block_ids: Vec<i32> = self.method.blocks.iter().map(|block| block.id).collect();
        for block_id in &block_ids {
            if self.inlined_at.contains_key(block_id) {
                continue;
            }
            let statements: Vec<SemanticStatement> = self
                .method
                .blocks
                .iter()
                .find(|block| block.id == *block_id)
                .map(|block| block.statements.to_vec())
                .unwrap_or_default();
            for (index, statement) in statements.iter().enumerate() {
                self.host(*block_id, index, statement);
            }
        }

        self.inlined();
        if self.landed == 0 {
            return (self.method.clone(), 0);
        }

        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &self.method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let mut statement = statements[index].clone();
                if let Some(direct) = self.stores.get(&(block.id, index)) {
                    statement = direct.clone();
                    changed = true;
                }
                if let Some(nodes) = self.nodes.get(&(block.id, index)) {
                    let nodes_ref = nodes;
                    statement = SemanticExpressionMap::map_statement(
                        &statement,
                        &|expression: Arc<SemanticExpression>| {
                            if OriginFrameReadLanding::is_read(&expression)
                                && let Some((_, replacement)) =
                                    nodes_ref.iter().find(|(key, _)| key == &*expression)
                            {
                                replacement.clone()
                            } else {
                                expression
                            }
                        },
                    );
                    changed = true;
                }
                if let Some(value) = self.values.get(&(block.id, index))
                    && let SemanticStatementKind::Assign { target, .. } = &statement.kind
                {
                    statement = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: value.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    };
                    changed = true;
                }
                if changed {
                    statements[index] = statement;
                    changed = false;
                }
            }
            blocks.push(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }

        if trace {
            eprintln!(
                "[origin-frame-read] {} landed={}",
                self.method.method, self.landed
            );
        }
        (
            AccessPathFolding::with_blocks(&self.method, blocks),
            self.landed,
        )
    }

    /// 宿主自己的读：结点 → 读指令与读到的字节 → 那几个字节上唯一到达的存储值。
    fn host(&mut self, block: i32, index: usize, statement: &SemanticStatement) {
        let mut covered: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut has_covered = false;
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if has_covered && covered.iter().any(|item| Arc::ptr_eq(item, &expression)) {
                continue;
            }
            let through_access = OriginFrameReadLanding::is_access(&expression)
                && matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"));
            if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound_part"))
                && let Some((position, start, end)) = self.nodes2.read(&expression)
                && let Some(value) = self.frame.stored_value_at(&position, start, end)
                && let Some(named) = self.name(value)
            {
                self.register(block, index, (*expression).clone(), named);
                covered = SemanticExpressionWalk::all(Some(&expression));
                has_covered = true;
            } else if through_access && let Some(literal) = self.direct(&expression) {
                self.register(block, index, (*expression).clone(), literal);
                covered = SemanticExpressionWalk::all(Some(&expression));
                has_covered = true;
            }
        }

        // 经指针的写同理：地址那几个实参换成字面上的帧地址。
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            value_count,
            access_width,
            zero_from,
        } = &statement.kind
            && let Some(address_at) = statement.known_address_start()
            && matches!(arguments.len() - address_at as usize, 1 | 2)
        {
            if let Some(pointer_expr) = arguments.get(address_at as usize) {
                let pointer_form = OriginScope::form_of(pointer_expr);
                if let Some(mut pointer) = pointer_form {
                    let mut displacement_ok = true;
                    if arguments.len() - address_at as usize == 2 {
                        match SemanticConstants::try_int64(&arguments[address_at as usize + 1]) {
                            Some(displacement) => pointer = pointer.offset(displacement),
                            None => displacement_ok = false,
                        }
                    }
                    if displacement_ok
                        && self.facts.classify(&pointer).kind != AddressKind::Frame
                        && let Some(stored_at) = self.frame.exact_address(&pointer)
                        && let Some(address) = self.frame_address(stored_at, &statement.evidence)
                    {
                        let mut new_arguments: Vec<SemanticExpression> =
                            arguments[..address_at as usize].to_vec();
                        new_arguments.extend(address.iter().cloned());
                        self.stores.insert(
                            (block, index),
                            SemanticStatement {
                                kind: SemanticStatementKind::StoreIntrinsic {
                                    name: name.clone(),
                                    arguments: Arc::from(new_arguments),
                                    access_width: *access_width,
                                    value_count: *value_count,
                                    zero_from: *zero_from,
                                },
                                evidence: statement.evidence.clone(),
                            },
                        );
                        self.landed += 1;
                    }
                }
            }
        }

        // `x8 = 令牌`：令牌局部直接赋给一颗寄存器局部时，它就是第 0 路。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
            && matches!(value.kind, SemanticExpressionKind::Local { .. })
            && let Some((at, low, high)) = self.nodes2.first_lane(target, value)
            && let Some(first) = self.frame.stored_value_at(&at, low, high)
            && let Some(whole0) = self.name(first)
        {
            self.values.insert((block, index), whole0);
            self.landed += 1;
        }
    }

    /// 经指针的读写成字面上的帧访问 `load(基址[, 位移])`。
    fn direct(&mut self, load: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let address = self.nodes2.address(load)?;
        if self.facts.classify(&address).kind == AddressKind::Frame {
            return None;
        }
        let target = self.frame.exact_address(&address)?;
        let literal = self.frame_address(target, &load.evidence)?;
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
        } = &load.kind
        else {
            return None;
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Arc::from(literal),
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
            ty: load.ty.clone(),
            evidence: load.evidence.clone(),
        }))
    }

    /// 帧地址 `入口 sp + target` 的字面写法：`(基址[, 位移])`。
    fn frame_address(
        &mut self,
        target: i64,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticExpression>> {
        let (local, offset) = self.frame_base()?;
        let displacement = target - offset;
        if displacement == 0 {
            Some(vec![(*local).clone()])
        } else {
            Some(vec![
                (*local).clone(),
                SemanticExpression::constant(
                    khymics_core::ir::ConstValue::I64(displacement),
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Unknown,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence.clone(),
                ),
            ])
        }
    }

    /// 入口块里只赋值一次、值正好是 `入口 sp + k` 的局部里被用得最多的那颗。
    fn frame_base(&mut self) -> Option<(Arc<SemanticExpression>, i64)> {
        if let Some(cached) = &self.frame_base {
            return cached.clone();
        }
        let mut candidates: IndexMap<i32, (Arc<SemanticExpression>, i64)> = IndexMap::new();
        if let Some(entry) = self
            .method
            .blocks
            .iter()
            .find(|block| block.id == self.method.entry_block_id)
        {
            for statement in entry.statements.iter() {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if self.assignments.get(id).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let Some(form) = OriginScope::form_of(target) else {
                    continue;
                };
                let classified = self.facts.classify(&form);
                if classified.kind == AddressKind::Frame {
                    candidates.insert(*id, (target.clone(), classified.offset));
                }
            }
        }
        let result = if candidates.is_empty() {
            None
        } else {
            let mut uses: IndexMap<i32, i32> = IndexMap::new();
            for expression in self
                .method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
            {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && candidates.contains_key(id)
                {
                    *uses.entry(*id).or_insert(0) += 1;
                }
            }
            let mut best_id = i32::MAX;
            let mut best_uses = -1;
            for id in candidates.keys() {
                let used = uses.get(id).copied().unwrap_or(0);
                if used > best_uses || (used == best_uses && *id < best_id) {
                    best_uses = used;
                    best_id = *id;
                }
            }
            candidates.get(&best_id).cloned()
        };
        self.frame_base = Some(result.clone());
        result
    }

    /// 这颗 SSA 值在语义层叫什么：线性形正好是一颗入口值。
    fn name(&self, value: SsaValueId) -> Option<Arc<SemanticExpression>> {
        let form = self.facts.form_of(value);
        let (root, offset) = form.try_single_root()?;
        if offset != 0 || root.kind != OriginRootKind::Entry {
            return None;
        }
        let expression = OriginScope::entry_expression(root.value)?;
        let entry = self.facts.method().values.get(&root.value)?;
        if form.width() != entry.width && form.width() != Self::bits(&expression.ty) {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. }
                if self.assigned_parameters.contains(index) =>
            {
                None
            }
            _ => Some(Arc::new(expression)),
        }
    }

    fn bits(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => 64,
            TypeConstraint::Integer { width, .. } => *width,
            TypeConstraint::Float { width, .. } => *width,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => *width,
                _ => 0,
            },
            _ => 0,
        }
    }

    fn register(
        &mut self,
        block: i32,
        index: usize,
        node: SemanticExpression,
        replacement: Arc<SemanticExpression>,
    ) {
        let nodes = self.nodes.entry((block, index)).or_default();
        if !nodes.iter().any(|(key, _)| key == &node) {
            nodes.push((node, replacement));
            self.landed += 1;
        }
    }

    /// 并进来的被调函数体：按块的先后（体无环）逐句走，记住每颗只赋值一次的局部的值的线性形。
    fn inlined(&mut self) {
        if self.inlined_at.is_empty() {
            return;
        }
        let blocks: IndexMap<i32, SemanticBlock> = self
            .method
            .blocks
            .iter()
            .filter(|block| self.inlined_at.contains_key(&block.id))
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut predecessors: IndexMap<i32, Vec<i32>> =
            blocks.keys().map(|id| (*id, Vec::new())).collect();
        for block in blocks.values() {
            for successor in SemanticReachability::statement_successors(block) {
                if let Some(list) = predecessors.get_mut(&successor)
                    && self
                        .inlined_at
                        .get(&successor)
                        .map(|op| operation_match_key(op))
                        == self
                            .inlined_at
                            .get(&block.id)
                            .map(|op| operation_match_key(op))
                {
                    list.push(block.id);
                }
            }
        }

        let mut clean_after: IndexMap<i32, bool> = IndexMap::new();
        let mut pending: Vec<i32> = blocks.keys().copied().collect();
        pending.sort_unstable();
        while !pending.is_empty() {
            let ready = pending.iter().copied().find(|id| {
                predecessors[id]
                    .iter()
                    .all(|pred| clean_after.contains_key(pred))
            });
            let (id, clean_ready) = match ready {
                Some(id) => (id, true),
                None => (pending[0], false),
            };
            pending.retain(|item| *item != id);
            let mut clean = clean_ready && predecessors[&id].iter().all(|pred| clean_after[pred]);
            let site = self.inlined_at[&id].clone();
            let statements = blocks[&id].statements.to_vec();
            for (index, statement) in statements.iter().enumerate() {
                let effects = Self::effects(statement);
                let reads = if clean && effects <= 1 {
                    Some(site.clone())
                } else {
                    None
                };
                self.body(id, index, statement, reads.as_ref());
                clean &= effects == 0;
            }
            clean_after.insert(id, clean);
        }
    }

    fn effects(statement: &SemanticStatement) -> i32 {
        let mut count = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. } => 1,
            SemanticStatementKind::Assign { target, .. }
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                1
            }
            _ => 0,
        };
        for expression in SemanticExpressionWalk::all_statement(statement) {
            let is_effect = matches!(
                expression.kind,
                SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. }
                    | SemanticExpressionKind::Lambda { .. }
            ) || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("call.") || name.starts_with("store."));
            if is_effect {
                count += 1;
            }
        }
        count
    }

    fn body(
        &mut self,
        block: i32,
        index: usize,
        statement: &SemanticStatement,
        reads: Option<&SsaOperation>,
    ) {
        let mut covered: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut has_covered = false;
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if has_covered && covered.iter().any(|item| Arc::ptr_eq(item, &expression)) {
                continue;
            }
            if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
                && let Some(value) = self.read_at(&expression, reads)
                && let Some(named) = self.name(value)
            {
                self.register(block, index, (*expression).clone(), named);
                covered = SemanticExpressionWalk::all(Some(&expression));
                has_covered = true;
            }
        }

        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let SemanticExpressionKind::Local {
            id: target_id,
            preferred_name,
            ..
        } = &target.kind
        else {
            return;
        };
        if self.assignments.get(target_id).copied().unwrap_or(0) != 1 {
            return;
        }

        // 成对读（ldp x, x：16 字节两路）的令牌。
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, access_width, .. }
            if name.as_ref() == "load.compound" && *access_width == 16)
            && let Some(reads_op) = reads
            && let Some(address) = self.address_in_body(value, Some(reads_op))
        {
            let classified = self.facts.classify(&address);
            if classified.kind == AddressKind::Frame {
                self.pairs
                    .insert(*target_id, (reads_op.clone(), classified.offset));
            }
            return;
        }

        // 令牌的一路赋给 64 位通用寄存器局部：那颗局部就是那 8 个字节。
        let is_x_register = preferred_name
            .as_ref()
            .is_some_and(|name| name.starts_with('x'));
        let lane_value: Option<SsaValueId> = if is_x_register {
            match &value.kind {
                SemanticExpressionKind::Local { id: token, .. }
                    if self.pairs.contains_key(token) =>
                {
                    self.lane(*token, 0)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => {
                    match (
                        &arguments[0].kind,
                        SemanticConstants::try_int64(&arguments[1]),
                    ) {
                        (SemanticExpressionKind::Local { id: token, .. }, Some(number))
                            if self.pairs.contains_key(token) && matches!(number, 0 | 1) =>
                        {
                            self.lane(*token, number as usize)
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(stored) = lane_value {
            let form = self.facts.form_of(stored);
            self.remember(*target_id, form);
            if let Some(named) = self.name(stored) {
                self.values.insert((block, index), named);
                self.landed += 1;
            }
            return;
        }

        if let Some(form) = self.value_in_body(value, reads) {
            self.remember(*target_id, form);
        }
    }

    fn remember(&mut self, local: i32, form: LinearForm) {
        if form.width() == 64 {
            self.known.insert(local, form);
        }
    }

    fn lane(&self, token: i32, lane: usize) -> Option<SsaValueId> {
        let (site, offset) = self.pairs.get(&token)?;
        let start = offset + lane as i64 * 8;
        self.frame.stored_value_at(site, start, start + 8)
    }

    /// 并进来的体里一次 8 字节的读读到的那颗存储值。
    fn read_at(
        &self,
        load: &SemanticExpression,
        reads: Option<&SsaOperation>,
    ) -> Option<SsaValueId> {
        let reads = reads?;
        let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &load.kind else {
            return None;
        };
        if *access_width != 8 {
            return None;
        }
        let address = self.address_in_body(load, Some(reads))?;
        let classified = self.facts.classify(&address);
        if classified.kind != AddressKind::Frame {
            return None;
        }
        self.frame
            .stored_value_at(reads, classified.offset, classified.offset + 8)
    }

    fn address_in_body(
        &self,
        load: &SemanticExpression,
        reads: Option<&SsaOperation>,
    ) -> Option<LinearForm> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        if arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let mut form = self.value_in_body(&arguments[0], reads)?;
        if arguments.len() == 2 {
            let displacement = SemanticConstants::try_int64(&arguments[1])?;
            form = form.offset(displacement);
        }
        Some(form)
    }

    /// 一颗表达式的值的线性形（64 位）。
    fn value_in_body(
        &self,
        expression: &SemanticExpression,
        reads: Option<&SsaOperation>,
    ) -> Option<LinearForm> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(known) = self.known.get(id) {
                    return Some(known.clone());
                }
                if self.pairs.contains_key(id) {
                    let first = self.lane(*id, 0)?;
                    return wide(&self.facts.form_of(first));
                }
                OriginScope::form_of(expression)
            }
            SemanticExpressionKind::Parameter { .. } => OriginScope::form_of(expression),
            SemanticExpressionKind::Constant { .. } => SemanticConstants::try_int64(expression)
                .map(|bits| LinearForm::const_value(bits, 64)),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                let left = self.value_in_body(left, reads)?;
                let right = self.value_in_body(right, reads)?;
                Some(if operator.as_ref() == "+" {
                    left.plus(&right)
                } else {
                    left.minus(&right)
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, access_width, ..
            } if name.as_ref() == "load.unknown" && reads.is_some() => {
                let value = self.read_at(expression, reads)?;
                wide(&self.facts.form_of(value))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, access_width, ..
            } if name.as_ref() == "load.compound" && *access_width == 16 && reads.is_some() => {
                let address = self.address_in_body(expression, reads)?;
                let classified = self.facts.classify(&address);
                if classified.kind != AddressKind::Frame {
                    return None;
                }
                let low = self.frame.stored_value_at(
                    reads.unwrap(),
                    classified.offset,
                    classified.offset + 8,
                )?;
                wide(&self.facts.form_of(low))
            }
            _ => None,
        }
    }
}

fn wide(form: &LinearForm) -> Option<LinearForm> {
    if form.width() == 64 {
        Some(form.clone())
    } else {
        None
    }
}
