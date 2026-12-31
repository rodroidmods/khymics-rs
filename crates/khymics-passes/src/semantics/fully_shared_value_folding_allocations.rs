//! Port of `Khymics.Decompiler/Semantics/FullySharedValueFolding.Allocations.cs` (partial).
//!
//! alloca 出来的每一块都要有一个只赋值一次的局部拿着它的地址：按它在 alloca 链上的位置
//! （上一块 − 对齐(size)，一路写到帧基址）给每一块定名，算式各项都有了定义之后补一个名字。
//!
//! 本文件是 `FullySharedValueFolding` 的 partial 续篇（中心文件
//! `fully_shared_value_folding.rs`，F5）。F5 的 `Shape` 类（`_method/_layout/_sizeOffset/
//! _definitions/_writes/_reads/_slots/_allocations/_firstLocal/_stackBases`，
//! C# FullySharedValueFolding.cs 1171–1247、2499–2500、2660–2694）已在中心文件落地；
//! 本文件按 Allocations.cs 原式移植 `Shape` 的本地状态与四件套：
//! `IsSlotAllocation`（43–44）、`Canonical`（50–74）、`Before`（244–245）、
//! `HoistPoint`（251–278），以及它们依赖的 `TryAllocation`（主文件 2471–2497）、
//! `AlignedAmount`（2697–2735）、`Terms`（2738–2764）、`TryTypeOfSize`/`TryToken`/
//! `PeelThroughCasts`（2767–2780、3073–3078、3359–3394）、`Peel`（3491–3506）、
//! `IsStackBase`（2660–2694）——均以自由函数 + 显式参数（definitions/writes/layout/
//! size_offset）表达，中心 `Shape` 经 `AllocShape` 投影复用同一批判据。
//! `NameAllocations` 的 64 轮循环本体（24–37）与一轮 `Shape::NameAllocations`
//! （77–242，holders/sites/samples 收集、hoist、renames + `ReachingDefinitions` 改读、
//! `ReplaceOccurrences`/`RenameReads`）已在下方接线（`name_allocations` +
//! `Shape::name_allocations_round`）；renames 以结构等价近似 C# 的
//! `ReferenceEqualityComparer`（Rust 无引用同一性，同 F5c 约定）。
//! NOTE(port): `SemanticDump::Expression` 尚未移植（只有 `SemanticDump::Type`），
//! `Canonical` 的键字符串以 Debug 近似（同 `ComputedStoreSlicer::Unwritten` 的既有约定）。

use std::collections::{HashMap, HashSet};
use rustc_hash::FxHashMap;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::access_path_folding::AccessPathFolding;
use super::address_form::AddressForm;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::fully_shared_value_folding::{FullySharedValueFolding, Shape};
use super::reaching_definitions::ReachingDefinitions;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dominators::SemanticDominators;
use super::semantic_resolvers::IStaticFieldLookup;

const MAXIMUM_NAMING_ROUNDS: i32 = 64;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;
type Writes = IndexMap<i32, Vec<(i32, i32, Arc<SemanticExpression>)>>;

impl FullySharedValueFolding {
    /// C# `NameAllocations(method, layout, sizeOffset)` (Allocations.cs 24–37)：
    /// 至多 64 轮，每轮 `Shape::name_allocations_round()` 非空才继续。
    pub(crate) fn name_allocations(
        method: SemanticMethod,
        layout: &dyn IStaticFieldLookup,
        size_offset: i64,
    ) -> SemanticMethod {
        let mut method = method;
        for _round in 0..MAXIMUM_NAMING_ROUNDS {
            let named = {
                let mut shape = Shape::new(&method, layout, size_offset, None);
                shape.name_allocations_round()
            };
            match named {
                Some(named) => method = named,
                None => break,
            }
        }
        method
    }

    /// C# `Shape.IsSlotAllocation` (Allocations.cs 43–44)。
    pub(crate) fn is_slot_allocation(expression: &SemanticExpression, shape: &AllocShape) -> bool {
        Self::try_allocation(expression, shape).is_some_and(|(_, box_buffer)| !box_buffer)
    }

    /// C# `Shape.Canonical` (Allocations.cs 50–74)。
    /// NOTE(port): `SemanticDump.Expression` 未落地，键字符串以 Debug 近似。
    pub(crate) fn canonical(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        canonical_locals: &mut FxHashMap<i32, String>,
        depth: i32,
    ) -> String {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(definition) = definitions.get(id)
        {
            if let Some(known) = canonical_locals.get(id) {
                return known.clone();
            }
            // 定义链回到自己时按局部本身写。
            canonical_locals.insert(*id, format!("{expression:?}"));
            let rendered = if depth < 96 {
                Self::canonical(definition, definitions, canonical_locals, depth + 1)
            } else {
                format!("{expression:?}")
            };
            canonical_locals.insert(*id, rendered.clone());
            return rendered;
        }

        if depth < 96
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
            && matches!(operator.as_ref(), "-" | "sub")
            && let Some((sized, extra)) = Self::aligned_amount(right, definitions, None)
        {
            return format!(
                "alloca({}, {:?}, {extra})",
                Self::canonical(left, definitions, canonical_locals, depth + 1),
                sized
            );
        }

        let form = AddressForm::of(expression, definitions);
        if form.is_frame() {
            format!("frame{}", form.constant)
        } else {
            format!("{expression:?}")
        }
    }

    /// C# `Shape.Before` (Allocations.cs 244–245)。
    pub(crate) fn before(
        first: (i32, i32),
        second: (i32, i32),
        dominators: &SemanticDominators,
    ) -> bool {
        if first.0 == second.0 {
            first.1 < second.1
        } else {
            dominators.dominates(first.0, second.0)
        }
    }

    /// C# `Shape.HoistPoint` (Allocations.cs 251–278)。
    pub(crate) fn hoist_point(
        expression: &SemanticExpression,
        writes: &Writes,
        entry_block_id: i32,
        dominators: &SemanticDominators,
    ) -> Option<(i32, i32)> {
        let mut deepest: Option<(i32, i32)> = None;
        for leaf in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
            let SemanticExpressionKind::Local { id, .. } = &leaf.kind else {
                continue;
            };
            let Some(slot_writes) = writes.get(id) else {
                continue;
            };
            if slot_writes.len() != 1 {
                return None;
            }
            let site = (slot_writes[0].0, slot_writes[0].1);
            match deepest {
                None => deepest = Some(site),
                Some(current) if Self::before(current, site, dominators) => {
                    deepest = Some(site);
                }
                Some(current) if current != site && !Self::before(site, current, dominators) => {
                    return None;
                }
                _ => {}
            }
        }
        match deepest {
            Some(found) => Some(found),
            None => Some((entry_block_id, -1)),
        }
    }

    /// C# `Shape.TryAllocation` (主文件 2471–2497)。返回 `(token, boxBuffer)`。
    pub(crate) fn try_allocation(
        value: &SemanticExpression,
        shape: &AllocShape,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "-" | "sub") {
            return None;
        }
        let (sized, extra) = Self::aligned_amount(right, &shape.definitions, shape.size_offset)?;
        if !shape.is_stack_base(left, 0) {
            return None;
        }
        if extra == 0 {
            return Some((sized, false));
        }
        // Il2CppFakeBoxBuffer：对象头 + T。
        if let Some(header) = shape.header_size
            && extra == header
        {
            return Some((sized, true));
        }
        None
    }

    /// C# `Shape.AlignedAmount` (主文件 2697–2735)。
    /// 返回 `(token, extra)`；`size_offset` 为 None 时按 C# 的 `_sizeOffset` 字段由调用方传入。
    pub(crate) fn aligned_amount(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        size_offset: Option<i64>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let peeled = Self::peel_local(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let (bits, padded) = if let Some(right_bits) = SemanticConstants::try_int64(right) {
            (right_bits, left.clone())
        } else if let Some(left_bits) = SemanticConstants::try_int64(left) {
            (left_bits, right.clone())
        } else {
            return None;
        };
        if (bits & 0xF) != 0 || bits == 0 {
            return None;
        }
        let mut constant: i64 = 0;
        let mut sized: Option<Arc<SemanticExpression>> = None;
        for term in Self::terms(&padded, definitions, 0) {
            if let Some(value) = SemanticConstants::try_int64(&term) {
                constant += value;
            } else if sized.is_none() {
                sized = Some(term);
            } else {
                return None;
            }
        }
        let sized = sized?;
        if constant < 15 {
            return None;
        }
        let token = Self::try_type_of_size(&sized, definitions, size_offset)?;
        Some((token, constant - 15))
    }

    /// C# `Shape.Terms` (主文件 2738–2764)。
    pub(crate) fn terms(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        depth: i32,
    ) -> Vec<Arc<SemanticExpression>> {
        let peeled = if depth < 6 {
            Self::peel_local(expression, definitions)
        } else {
            expression.clone()
        };
        let sides: Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = match &peeled.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => Some((left.clone(), right.clone())),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => Some((
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
            )),
            _ => None,
        };
        if depth < 6
            && let Some((left, right)) = sides
        {
            let mut result = Self::terms(&left, definitions, depth + 1);
            result.extend(Self::terms(&right, definitions, depth + 1));
            return result;
        }
        vec![expression.clone()]
    }

    /// C# `Shape.TryTypeOfSize` (主文件 2767–2780)。
    pub(crate) fn try_type_of_size(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        size_offset: Option<i64>,
    ) -> Option<Arc<SemanticExpression>> {
        let current = Self::peel_through_casts(expression, definitions);
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() == 2 =>
            {
                let offset = SemanticConstants::try_int64(&arguments[1])?;
                if Some(offset) == size_offset {
                    Self::try_token(&Arc::new(arguments[0].clone()), definitions)
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "sizeof" && arguments.len() == 1 => {
                Self::try_token(&Arc::new(arguments[0].clone()), definitions)
            }
            _ => None,
        }
    }

    /// C# `Shape.TryToken` (主文件 3073–3078)。
    pub(crate) fn try_token(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let peeled = Self::peel_local(expression, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &peeled.kind
            && (name.starts_with("metadata.type") || name.starts_with("typeof"))
        {
            Some(peeled)
        } else {
            None
        }
    }

    /// C# `Peel` (主文件 3491–3506，静态)。NOTE(port): 中心文件已有私有 `peel` 同签名
    /// 逻辑，本文件改名 `peel_local` 避开同名 inherent 方法重复定义（E0592）；
    /// 两者逻辑一致（单赋值局部链解引用，至多 8 层）。
    pub(crate) fn peel_local(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return current;
            };
            let Some(definition) = definitions.get(id) else {
                return current;
            };
            current = definition.clone();
        }
        current
    }

    /// C# `Shape.PeelThroughCasts` (主文件 3359–3374) + `StripCasts`（3384–3394）。
    pub(crate) fn peel_through_casts(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            let next = Self::strip_casts(&Self::peel_local(&current, definitions));
            if Arc::ptr_eq(&next, &current) {
                return current;
            }
            current = next;
        }
        current
    }

    pub(crate) fn strip_casts(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "sign_extend"
                            | "zero_extend"
                            | "truncate"
                            | "int_convert"
                            | "uint_convert"
                            | "cast"
                    ) =>
                {
                    current = operand.clone();
                }
                _ => return current,
            }
        }
    }
}

impl Shape<'_> {
    /// C# `Shape.Canonical`（Allocations.cs 50–74）的实例入口：走自由函数 `canonical`。
    fn canonical_key(&self, expression: &Arc<SemanticExpression>) -> String {
        let mut cache = self.canonical_locals.borrow_mut();
        FullySharedValueFolding::canonical(expression, &self.definitions, &mut cache, 0)
    }

    /// C# `Shape.IsSlotAllocation`（Allocations.cs 43–44）的实例入口。
    fn is_slot_allocation_expr(&self, expression: &SemanticExpression) -> bool {
        FullySharedValueFolding::is_slot_allocation(expression, &self.alloc_shape)
    }

    /// C# `Shape.NameAllocations` 一轮（Allocations.cs 77–242）：没有要改的返回空。
    pub(crate) fn name_allocations_round(&mut self) -> Option<SemanticMethod> {
        // 每把键的出现处：整颗值就是它的单赋值局部（现成的名字）、多次赋值的局部装它的那一次赋值、代进语句里的算式。
        let mut holders: IndexMap<String, Vec<(Arc<SemanticExpression>, i32, i32)>> =
            IndexMap::new();
        let mut merged: Vec<(String, i32, Arc<SemanticExpression>)> = Vec::new();
        let mut sites: IndexMap<String, Vec<(i32, i32)>> = IndexMap::new();
        let mut samples: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
        for block in &self.method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let index_i = index as i32;
                let mut whole: Option<Arc<SemanticExpression>> = None;
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && self.is_slot_allocation_expr(value)
                {
                    let target_id = *target_id;
                    whole = Some(value.clone());
                    let key = self.canonical_key(value);
                    Self::occurs(&mut samples, &mut sites, &key, value, block.id, index_i);
                    let write_count = self.writes.get(&target_id).map(|list| list.len());
                    match write_count {
                        Some(1) => {
                            holders.entry(key).or_default().push((
                                target.clone(),
                                block.id,
                                index_i,
                            ));
                        }
                        _ => {
                            merged.push((key, target_id, value.clone()));
                        }
                    }
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    // C# 以引用同一性跳过整颗值；Rust 以 Arc 同一性近似（同一分配即同一棵）。
                    let is_whole = whole
                        .as_ref()
                        .is_some_and(|whole| Arc::ptr_eq(&node, whole));
                    if !is_whole
                        && matches!(node.kind, SemanticExpressionKind::Binary { .. })
                        && self.is_slot_allocation_expr(&node)
                    {
                        let key = self.canonical_key(&node);
                        Self::occurs(&mut samples, &mut sites, &key, &node, block.id, index_i);
                    }
                }
            }
        }

        let mut names: IndexMap<String, Arc<SemanticExpression>> = IndexMap::new();
        let mut hoisted: Vec<(i32, i32, SemanticStatement)> = Vec::new();
        let mut next_local: i32 = self.first_local;
        let mut dominators: Option<SemanticDominators> = None;
        for (key, occurrences) in &sites {
            let owned_count = holders.get(key).map(|owned| owned.len()).unwrap_or(0);
            if owned_count == 1 && occurrences.len() == 1 {
                continue;
            }
            let dominators =
                dominators.get_or_insert_with(|| SemanticDominators::compute(self.method));
            let Some(sample) = samples.get(key) else {
                continue;
            };
            let Some((hoist_block, after)) = FullySharedValueFolding::hoist_point(
                sample,
                &self.writes,
                self.method.entry_block_id,
                dominators,
            ) else {
                continue;
            };
            let name = Arc::new(SemanticExpression::local(
                next_local,
                None,
                sample.ty.clone(),
                sample.evidence.clone(),
            ));
            next_local += 1;
            names.insert(key.clone(), name.clone());
            hoisted.push((
                hoist_block,
                after,
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: name,
                        value: sample.clone(),
                    },
                    evidence: sample.evidence.clone(),
                },
            ));
        }

        if names.is_empty() {
            return None;
        }

        // 多次赋值的局部装这块地址的那一次赋值（按写进去的那棵算式认）→ 这块的名字。
        // NOTE(port): C# 以 ReferenceEqualityComparer 按引用登记；Rust 以结构等价近似
        // （`ReachingDefinitions` 返回的是其内部克隆方法上的 Arc，指针必不同）。
        let mut renames: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        let mut shared: HashSet<i32> = HashSet::new();
        for (key, local, written) in &merged {
            if let Some(name) = names.get(key) {
                renames.push((written.clone(), name.clone()));
                shared.insert(*local);
            }
        }

        let reaching = if renames.is_empty() {
            None
        } else {
            Some(ReachingDefinitions::new(self.method))
        };

        let mut changed = !hoisted.is_empty();
        let mut rebuilt: Vec<SemanticBlock> = Vec::new();
        for block in &self.method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (hoist_block, after, hoisted_statement) in &hoisted {
                if *hoist_block == block.id && *after < 0 {
                    statements.push(hoisted_statement.clone());
                }
            }
            for (index, statement) in block.statements.iter().enumerate() {
                let index_i = index as i32;
                let mut next = if renames.is_empty() {
                    statement.clone()
                } else {
                    self.rename_reads(
                        statement,
                        block.id,
                        index_i,
                        &renames,
                        &shared,
                        reaching.as_ref().unwrap(),
                    )
                };
                next = self.replace_occurrences(&next, &names);
                // C# 以引用同一性判改动；Rust 无引用同一性，结构不等即改动（同 F5c 约定）。
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
                for (hoist_block, after, hoisted_statement) in &hoisted {
                    if *hoist_block == block.id && *after == index_i {
                        statements.push(hoisted_statement.clone());
                    }
                }
            }
            rebuilt.push(SemanticBlock::with_exception_successors(
                block.id,
                Arc::from(statements),
                block.exception_successors.clone(),
            ));
        }

        changed.then(|| AccessPathFolding::with_blocks(self.method, rebuilt))
    }

    fn occurs(
        samples: &mut HashMap<String, Arc<SemanticExpression>>,
        sites: &mut IndexMap<String, Vec<(i32, i32)>>,
        key: &str,
        expression: &Arc<SemanticExpression>,
        block: i32,
        index: i32,
    ) {
        samples
            .entry(key.to_string())
            .or_insert_with(|| expression.clone());
        let list = sites.entry(key.to_string()).or_default();
        let site = (block, index);
        if !list.contains(&site) {
            list.push(site);
        }
    }

    /// C# `Replace` / `ReplaceOccurrences`（200–221 行）。
    fn replace_occurrences(
        &self,
        statement: &SemanticStatement,
        names: &IndexMap<String, Arc<SemanticExpression>>,
    ) -> SemanticStatement {
        let replace = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if matches!(node.kind, SemanticExpressionKind::Binary { .. })
                && self.is_slot_allocation_expr(&node)
            {
                let key = self.canonical_key(&node);
                if let Some(name) = names.get(&key) {
                    return name.clone();
                }
            }
            node
        };
        // 名字自己的定义：整颗值留着，只换里面的（上一块的算式）。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &value.kind
            && self.is_slot_allocation_expr(value)
        {
            let key = self.canonical_key(value);
            let own_id = names.get(&key).and_then(|own| match &own.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            });
            if own_id == Some(*target_id) {
                let new_left = SemanticExpressionRewrite::expression(left.clone(), &replace, false);
                let new_right =
                    SemanticExpressionRewrite::expression(right.clone(), &replace, false);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    return statement.clone();
                }
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: operator.clone(),
                                left: new_left,
                                right: new_right,
                            },
                            ty: value.ty.clone(),
                            evidence: value.evidence.clone(),
                        }),
                    },
                    evidence: statement.evidence.clone(),
                };
            }
        }
        SemanticExpressionRewrite::statement(statement, &replace, false)
    }

    /// C# `RenameReads`（224–241 行）：只被装地址的那一次赋值到达的读也跟着换。
    fn rename_reads(
        &self,
        statement: &SemanticStatement,
        block: i32,
        index: i32,
        renames: &[(Arc<SemanticExpression>, Arc<SemanticExpression>)],
        shared: &HashSet<i32>,
        reaching: &ReachingDefinitions,
    ) -> SemanticStatement {
        let rename = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && shared.contains(id)
                && let Some(written) = reaching.try_resolve(*id, (block, index))
                && let Some((_, name)) = renames
                    .iter()
                    .find(|(known, _)| SemanticDefinitions::structurally_equal(known, &written))
            {
                return name.clone();
            }
            node
        };
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            let new_value = SemanticExpressionRewrite::expression(value.clone(), &rename, false);
            if Arc::ptr_eq(&new_value, value) {
                return statement.clone();
            }
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: new_value,
                },
                evidence: statement.evidence.clone(),
            };
        }
        SemanticExpressionRewrite::statement(statement, &rename, false)
    }
}

/// C# `Shape` 的本地状态投影（中心 `Shape` 的栈基址/分配判定投影）：仅带 Allocations 四件套
/// 与 `TryAllocation`/`AlignedAmount`/`IsStackBase` 所需字段。
pub(crate) struct AllocShape {
    pub definitions: Definitions,
    pub header_size: Option<i64>,
    pub size_offset: Option<i64>,
    stack_bases: std::cell::RefCell<HashMap<i32, bool>>,
}

impl AllocShape {
    pub fn new(method: &SemanticMethod, header_size: Option<i64>, size_offset: i64) -> Self {
        Self {
            definitions: SemanticDefinitions::collect(method),
            header_size,
            size_offset: Some(size_offset),
            stack_bases: std::cell::RefCell::new(HashMap::new()),
        }
    }

    /// C# `Shape.IsStackBase` (主文件 2660–2694)。
    pub fn is_stack_base(&self, expression: &SemanticExpression, depth: i32) -> bool {
        if depth > 16 {
            return false;
        }
        let arc = Arc::new(expression.clone());
        if FramePointerAddressFolding::is_frame_address(expression)
            || FramePointerAddressFolding::is_lost_stack_allocation(expression)
        {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(known) = self.stack_bases.borrow().get(id) {
                    return *known;
                }
                // 先记成否：定义链回到自己（环）时不算。算出来再改写。
                self.stack_bases.borrow_mut().insert(*id, false);
                let result = self
                    .definitions
                    .get(id)
                    .is_some_and(|definition| self.is_stack_base(definition, 0));
                self.stack_bases.borrow_mut().insert(*id, result);
                result
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub" | "+" | "add")
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                self.is_stack_base(left, depth + 1)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub")
                && (FullySharedValueFolding::aligned_amount(
                    right,
                    &self.definitions,
                    self.size_offset,
                )
                .is_some()
                    || aligned_dynamic_amount_local(right, &self.definitions).is_some()) =>
            {
                self.is_stack_base(left, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.store_writeback" && !arguments.is_empty() => {
                self.is_stack_base(&arguments[0], depth + 1)
            }
            _ => {
                let _ = arc;
                false
            }
        }
    }
}

/// C# `AlignedDynamicAmount` (主文件 3508–3532) 的本地镜像：中心文件的同名方法为
/// 私有（本模块不可见），故在此以自由函数承担 `AllocShape::is_stack_base` 的判据；
/// 逻辑与中心实现一致（`((x + C) & ~15)` 形，返回 `(padded, 0)`）。
fn aligned_dynamic_amount_local(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let peeled = FullySharedValueFolding::peel_local(expression, definitions);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return None;
    };
    if operator.as_ref() != "&" {
        return None;
    }
    let (bits, padded) = if let Some(right_bits) = SemanticConstants::try_int64(right) {
        (right_bits, left.clone())
    } else if let Some(left_bits) = SemanticConstants::try_int64(left) {
        (left_bits, right.clone())
    } else {
        return None;
    };
    if (bits & 0xF) != 0 || bits == 0 {
        return None;
    }
    let current = FullySharedValueFolding::peel_local(&padded, definitions);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
    else {
        return None;
    };
    if operator.as_ref() == "+" || operator.as_ref() == "add" {
        let left_const = SemanticConstants::try_int64(left).is_some();
        let right_const = SemanticConstants::try_int64(right).is_some();
        if left_const ^ right_const {
            return Some((current.clone(), 0));
        }
    }
    None
}

#[allow(dead_code)]
fn _writes_marker(_: &Writes) {}
#[allow(dead_code)]
fn _hashset_marker(_: &HashSet<i32>) {}
#[allow(dead_code)]
fn _stmt_marker(_: &SemanticStatementKind) {}
