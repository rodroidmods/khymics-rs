//! Port of `Khymics.Decompiler/Semantics/PreciseAccessFolding.cs`.
//! NOTE(port): C# `Apply(method, lookup)` requires `lookup is IAnalystCatalog`.
//! The borrowed `IInstanceFieldLookup` in the existing signature cannot be
//! downcast, so the faithful entry point is `apply_with_catalog`; `apply`
//! with only a field lookup keeps the method unchanged (documented blocker).

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::i_analyst_catalog::{AnalystField, IAnalystCatalog};
use super::lane_inserts::LaneInserts;
use super::proposal_verifier::ProposalVerifier;
use super::register_lanes::LANE_BYTES;
use super::register_lanes::LOAD as REGISTER_LANE_LOAD;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）— 内部；公开 `apply` 保持既有签名。
pub struct PreciseAccessFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// il2cpp 数组对象头（klass、monitor、bounds、max_length）之后才是元素：2020–6000 的 64 位都是 32 字节。
const ARRAY_HEADER: i64 = 32;

/// 精确访存：宽读/宽写按访存本身的字节语义落到字段上。
pub struct PreciseAccessFolding;

impl PreciseAccessFolding {
    pub fn apply(
        method: SemanticMethod,
        _lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        // NOTE(port): 见文件头 —— 需要 IAnalystCatalog，请用 apply_with_catalog。
        method
    }

    pub fn apply_with_catalog(
        method: SemanticMethod,
        catalog: Option<&dyn IAnalystCatalog>,
    ) -> SemanticMethod {
        let Some(catalog) = catalog else {
            return method;
        };
        let mut folding = Folding {
            method: method.clone(),
            catalog,
            context: method.method.declaring_type.clone(),
            definitions: SemanticDefinitions::collect(&method),
            folded: 0,
        };
        folding.run().method
    }
}

struct Folding<'a> {
    method: SemanticMethod,
    catalog: &'a dyn IAnalystCatalog,
    context: TypeKey,
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
    folded: i32,
}

impl<'a> Folding<'a> {
    fn run(&mut self) -> PreciseAccessFoldingResult {
        // plans/statement plans keyed by structural identity via Debug text
        // (C# uses reference equality on immutable nodes; Rust values are
        // cloned at each statement rewrite, so we match by structure).
        let mut plans: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        let mut stmt_plans: IndexMap<usize, Vec<SemanticStatement>> = IndexMap::new();
        let mut flat_index = 0usize;
        for block in &self.method.blocks.clone() {
            for statement in block.statements.iter() {
                let my_index = flat_index;
                flat_index += 1;
                if let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind
                    && matches!(name.as_ref(), "store.compound" | "store.unknown")
                    && let Some(element_assign) = self.whole_struct_element(statement)
                {
                    stmt_plans.insert(my_index, vec![element_assign]);
                    continue;
                }
                if let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind
                    && name.as_ref() == "store.compound"
                    && let Some(assigns) = self.split_store(statement)
                {
                    stmt_plans.insert(my_index, assigns);
                    continue;
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Field {
                        receiver: Some(_),
                        is_static: false,
                        ..
                    } = &target.kind
                    && let Some(lanes) = self.split_lanes(target, value, &statement.evidence)
                {
                    stmt_plans.insert(my_index, lanes);
                    continue;
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
                        && let Some(field) = self.lane(&expression)
                    {
                        plans.push((expression.clone(), field));
                    } else if let Some(chosen) = self.same_arms(&expression) {
                        plans.push((expression.clone(), chosen));
                    }
                }
            }
        }
        if plans.is_empty() && stmt_plans.is_empty() {
            return PreciseAccessFoldingResult {
                method: self.method.clone(),
                folded: 0,
            };
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut index_counter = 0usize;
        for block in self.method.blocks.clone() {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let my_index = index_counter;
                index_counter += 1;
                if let Some(replacement) = stmt_plans.get(&my_index) {
                    statements.extend(replacement.iter().cloned());
                    changed = true;
                } else {
                    statements.push(statement.clone());
                }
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
        let mut result = if rewritten.is_empty() {
            self.method.clone()
        } else {
            SemanticReachability::keep_reachable(&self.method, &rewritten)
        };
        if !plans.is_empty() {
            let pairs: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = plans;
            result = SemanticReachability::replace_by_reference(&result, &pairs);
        }
        PreciseAccessFoldingResult {
            method: result,
            folded: self.folded,
        }
    }

    fn lane(&mut self, lane: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: _,
            arguments,
            access_width,
            ..
        } = &lane.kind
        else {
            return None;
        };
        if arguments.len() != 2 {
            return None;
        }
        let position = SemanticConstants::try_int64(&arguments[1])?;
        if position < 0 {
            return None;
        }
        let typed = ProposalVerifier::width_of(&lane.ty);
        if typed <= 0 {
            return None;
        }
        // lane 的步长取自指令；类型比 lane 还宽时按 lane 宽。
        let stride = if *access_width > 0 {
            *access_width as i64
        } else {
            typed as i64
        };
        let width = typed.min(stride as i32) as i64;
        let mut offset = position * stride;
        let mut whole = Arc::new(arguments[0].clone());
        for _ in 0..4 {
            // lane 的 lane：位移逐层累加到根。
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name: inner_name,
                arguments: inner_args,
                access_width: inner_aw,
                ..
            } = &whole.kind
                && inner_name.as_ref() == "load.compound_part"
                && inner_args.len() == 2
                && let Some(inner_position) = SemanticConstants::try_int64(&inner_args[1])
                && inner_position >= 0
            {
                let inner_width = if *inner_aw > 0 {
                    *inner_aw as i64
                } else {
                    ProposalVerifier::width_of(&whole.ty) as i64
                };
                if inner_width > 0 && offset + width <= inner_width {
                    offset += inner_position * inner_width;
                    whole = Arc::new(inner_args[0].clone());
                    continue;
                }
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name: inner_name,
                arguments: inner_args,
                ..
            } = &whole.kind
                && inner_name.as_ref() == REGISTER_LANE_LOAD
                && inner_args.len() == 2
                && let Some(word_index) = SemanticConstants::try_int64(&inner_args[1])
                && word_index >= 0
                && offset + width <= LANE_BYTES as i64
            {
                offset += word_index * LANE_BYTES as i64;
                whole = Arc::new(inner_args[0].clone());
                continue;
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &whole.kind
                && matches!(operator.as_ref(), ">>u" | ">>")
                && let Some(bits) = SemanticConstants::try_int64(right)
                && bits > 0
                && bits % 8 == 0
            {
                let register_width = ProposalVerifier::width_of(&whole.ty) as i64;
                if register_width > 0 && offset + width <= register_width - bits / 8 {
                    offset += bits / 8;
                    whole = left.clone();
                    continue;
                }
            }
            // 移位/寄存器字先进了只写一次的局部：按它的定义看。
            if let SemanticExpressionKind::Local { id, .. } = &whole.kind
                && let Some(defined) = self.definitions.get(id)
                && let Some(source) = shifted_or_word_source(defined)
                && (matches!(source.kind, SemanticExpressionKind::Parameter { .. })
                    || matches!(&source.kind, SemanticExpressionKind::Local { id: src_id, .. } if self.definitions.contains_key(src_id)))
            {
                whole = defined.clone();
                continue;
            }
            break;
        }
        // 单赋值局部类型陈旧时顺定义看到真正的值类型宿主。
        if let SemanticExpressionKind::Local { id, .. } = &whole.kind
            && !matches!(whole.ty, TypeConstraint::ManagedValue { .. })
            && let Some(stale_defined) = self.definitions.get(id)
            && matches!(
                stale_defined.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
            )
            && matches!(stale_defined.ty, TypeConstraint::ManagedValue { .. })
        {
            whole = stale_defined.clone();
        }
        let nested = offset - position * stride;
        let mut field: Option<Arc<SemanticExpression>> = None;
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &whole.kind
            && let Some(container) = self.container(receiver)
            && let SemanticExpressionKind::Field { key, .. } = &whole.kind
            && let Some(start) = self.field_offset(&container, key)
        {
            field = self.lane_path(
                receiver,
                &container,
                start + nested + position * stride,
                width as i32,
            );
        } else if matches!(
            whole.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) && let TypeConstraint::ManagedValue { ty: structure, .. } = &whole.ty
        {
            field = self.lane_path(&whole, structure, nested + position * stride, width as i32);
        } else if nested != 0 {
            return None;
        } else if position == 0
            && matches!(
                whole.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
            && matches!(
                whole.ty,
                TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
            )
            && ProposalVerifier::width_of(&whole.ty) as i64 == width
            && compatible(&whole.ty, &lane.ty)
        {
            self.folded += 1;
            self.report("lane", lane, &whole);
            return Some(whole);
        } else if matches!(&whole.kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(&whole) == Some(0)
        {
            let zero = Arc::new(SemanticExpression::constant(
                if matches!(lane.ty, TypeConstraint::Float { .. }) {
                    ConstValue::F32(0.0)
                } else {
                    ConstValue::I64(0)
                },
                lane.ty.clone(),
                lane.evidence.clone(),
            ));
            self.folded += 1;
            self.report("lane", lane, &zero);
            return Some(zero);
        }
        let field = field?;
        if !compatible(&field.ty, &lane.ty) {
            return None;
        }
        self.folded += 1;
        self.report("lane", lane, &field);
        Some(field)
    }

    fn split_store(&mut self, statement: &SemanticStatement) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic {
            name: _,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if *access_width <= 0 || arguments.len() < 2 {
            return None;
        }
        let address_count =
            if arguments.len() >= 3 && SemanticConstants::try_int64(arguments.last()?).is_some() {
                2
            } else {
                1
            };
        let values: Vec<SemanticExpression> = arguments[..arguments.len() - address_count].to_vec();
        let basis_raw = Arc::new(arguments[arguments.len() - address_count].clone());
        let mut offset = if address_count == 2 {
            SemanticConstants::try_int64(arguments.last()?)? as i64
        } else {
            0
        };
        let (basis, displaced) = self.displaced(&basis_raw, offset);
        offset += displaced;
        if !values.is_empty()
            && access_width % values.len() as i32 == 0
            && let Some(declared_element) = ManagedArrayType::try_element(&basis.ty)
        {
            return self.split_into_elements(statement, &values, &basis, &declared_element, offset);
        }
        if values.is_empty()
            || *access_width % values.len() as i32 != 0
            || !matches!(
                &basis.ty,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            )
            || ManagedArrayType::is_array(&basis.ty)
        {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } = &basis.ty
        else {
            return None;
        };
        let owner = owner.clone();
        // 整颗 16 字节写回 9–16 字节结构体字段。
        if values.len() == 2
            && *access_width == 16
            && let TypeConstraint::ManagedValue { ty: whole_type, .. } = &values[0].ty
            && let Some(whole_field) = self.path_of(&basis, &owner, offset, 16)
            && matches!(&whole_field.ty, TypeConstraint::ManagedValue { ty: field_type, .. } if TypeKey::same_definition(field_type, whole_type))
            && self.is_high_register_word_of(
                &Arc::new(values[1].clone()),
                &Arc::new(values[0].clone()),
                whole_type,
            )
        {
            self.folded += 1;
            if trace_enabled() {
                eprintln!("[precise] {} whole 16B write", self.method.method.name);
            }
            return Some(vec![assign_stmt(
                whole_field,
                Arc::new(values[0].clone()),
                &statement.evidence,
            )]);
        }
        let lane_width = *access_width as i64 / values_components_len(&values) as i64;
        let mut assigns: Vec<SemanticStatement> = Vec::new();
        for lane in 0..values.len() {
            let value = self.low_bytes(&Arc::new(values[lane].clone()), lane_width as i32);
            let path = self.path_of(
                &basis,
                &owner,
                offset + lane as i64 * lane_width,
                lane_width as i32,
            );
            let field = match path {
                Some(p) => p,
                None => {
                    if SemanticConstants::try_int64(&value) == Some(0)
                        && let Some(leaves) = self.zeroed_leaves(
                            &basis,
                            &owner,
                            offset + lane as i64 * lane_width,
                            offset + (lane as i64 + 1) * lane_width,
                            0,
                        )
                    {
                        for leaf in leaves {
                            let zero = zero_of(&leaf.ty, &statement.evidence);
                            assigns.push(assign_stmt(leaf, zero, &statement.evidence));
                        }
                        continue;
                    }
                    return None;
                }
            };
            let field = self.scalar_slot(&field, Some(&value), lane_width as i32);
            if !assignable(&value, &field.ty) {
                return None;
            }
            assigns.push(assign_stmt(field, value, &statement.evidence));
        }
        self.folded += 1;
        if trace_enabled() {
            eprintln!(
                "[precise] {} 写 → {} 个字段",
                self.method.method.name,
                assigns.len()
            );
        }
        Some(assigns)
    }

    fn displaced(
        &self,
        basis: &Arc<SemanticExpression>,
        offset: i64,
    ) -> (Arc<SemanticExpression>, i64) {
        let mut root = basis.clone();
        let mut total = offset;
        let mut seen: IndexSet<i32> = IndexSet::new();
        for _ in 0..8 {
            let current = if let SemanticExpressionKind::Local { id, .. } = &root.kind
                && seen.insert(*id)
                && let Some(defined) = self.definitions.get(id)
            {
                defined.clone()
            } else {
                root.clone()
            };
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(
                    name.as_ref(),
                    "arm64.store_writeback"
                        | "arm64.address_writeback"
                        | "ptr.add"
                        | "arm64.add"
                        | "arm64.sub"
                )
                && arguments.len() == 2
                && let Some(extra) = SemanticConstants::try_int64(&arguments[1])
            {
                root = Arc::new(arguments[0].clone());
                total += if name.as_ref() == "arm64.sub" {
                    -extra
                } else {
                    extra
                };
                continue;
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && matches!(operator.as_ref(), "+" | "-")
                && let Some(added) = SemanticConstants::try_int64(right)
            {
                root = left.clone();
                total += if operator.as_ref() == "-" {
                    -added
                } else {
                    added
                };
                continue;
            }
            break;
        }
        if !std::ptr::eq(root.as_ref(), basis.as_ref()) && self.unchanging(&root) {
            (root, total - offset)
        } else {
            (basis.clone(), 0)
        }
    }

    fn unchanging(&self, root: &SemanticExpression) -> bool {
        match &root.kind {
            SemanticExpressionKind::Local { id, .. } => self.definitions.contains_key(id),
            SemanticExpressionKind::Parameter { index, .. } => {
                !self.method.blocks.iter().any(|b| {
                    b.statements.iter().any(|s| {
                        matches!(&s.kind, SemanticStatementKind::Assign { target, .. }
                            if matches!(&target.kind, SemanticExpressionKind::Parameter { index: assigned, .. } if assigned == index))
                    })
                })
            }
            _ => false,
        }
    }

    fn split_into_elements(
        &mut self,
        statement: &SemanticStatement,
        values: &[SemanticExpression],
        array: &Arc<SemanticExpression>,
        declared: &TypeConstraint,
        offset: i64,
    ) -> Option<Vec<SemanticStatement>> {
        let (access_width, evidence) = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { access_width, .. } => {
                (*access_width, statement.evidence.clone())
            }
            _ => return None,
        };
        let element: TypeConstraint = if let TypeConstraint::ManagedReference {
            ty: Some(key),
            evidence: ev,
        } = declared
            && self.catalog.is_value_type(key, &self.context) == Some(true)
        {
            TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: ev.clone(),
            }
        } else {
            declared.clone()
        };
        let size: i64 = match &element {
            TypeConstraint::ManagedValue { ty, .. } => self
                .catalog
                .instance_size(ty, &self.context)
                .map(|s| s as i64)
                .unwrap_or(0),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::Integer { width, .. } if *width >= 8 => (width / 8) as i64,
            TypeConstraint::Float { width, .. } => (width / 8) as i64,
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } => (width / 8) as i64,
                _ => 0,
            },
            _ => 0,
        };
        if values.is_empty() || access_width % values.len() as i32 != 0 || size <= 0 {
            return None;
        }
        let lane_width = (access_width / values.len() as i32) as i64;
        let mut assigns: Vec<SemanticStatement> = Vec::new();
        for (lane, value_expr) in values.iter().enumerate() {
            let position = offset + lane as i64 * lane_width - ARRAY_HEADER;
            if position < 0 || position % size + lane_width > size {
                return None;
            }
            let cell = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: array.clone(),
                    index: Arc::new(SemanticExpression::constant(
                        ConstValue::I64(position / size),
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence.clone(),
                    )),
                    second: None,
                    extra_indices: Arc::from(Vec::new()),
                },
                element.clone(),
                evidence.clone(),
            ));
            let within = position % size;
            let value = self.low_bytes(&Arc::new(value_expr.clone()), lane_width as i32);
            let target: Arc<SemanticExpression> = if let TypeConstraint::ManagedValue {
                ty: element_type,
                ..
            } = &element
            {
                match self.path_of(&cell, element_type, within, lane_width as i32) {
                    Some(path) => self.scalar_slot(&path, Some(&value), lane_width as i32),
                    None => {
                        if SemanticConstants::try_int64(&value) == Some(0)
                            && let Some(leaves) = self.zeroed_leaves(
                                &cell,
                                element_type,
                                within,
                                within + lane_width,
                                0,
                            )
                        {
                            for leaf in leaves {
                                let zero = zero_of(&leaf.ty, &evidence);
                                assigns.push(assign_stmt(leaf, zero, &evidence));
                            }
                            continue;
                        }
                        return None;
                    }
                }
            } else if within == 0 && lane_width == size {
                cell
            } else {
                return None;
            };
            if !assignable(&value, &target.ty) {
                return None;
            }
            assigns.push(assign_stmt(target, value, &evidence));
        }
        self.folded += 1;
        Some(assigns)
    }

    fn split_lanes(
        &mut self,
        target: &Arc<SemanticExpression>,
        packed: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticExpressionKind::Field {
            key: target_key,
            receiver: Some(receiver),
            is_static: false,
            ..
        } = &target.kind
        else {
            return None;
        };
        if !matches!(&packed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part")
        {
            return None;
        }
        let container = self.container(receiver)?;
        let start = self.field_offset(&container, target_key)?;
        let total = ProposalVerifier::width_of(&packed.ty);
        if total <= 0 {
            return None;
        }
        let mut lanes: IndexMap<i64, Arc<SemanticExpression>> = IndexMap::new();
        let mut units: IndexSet<i32> = IndexSet::new();
        let mut current = packed.clone();
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        {
            if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                break;
            }
            let position = SemanticConstants::try_int64(&arguments[1])?;
            let unit = {
                let recorded = LaneInserts::unit_bytes(&current);
                if recorded > 0 {
                    recorded
                } else {
                    ProposalVerifier::width_of(&arguments[2].ty)
                }
            };
            units.insert(unit);
            lanes
                .entry(position)
                .or_insert_with(|| Arc::new(arguments[2].clone()));
            current = Arc::new(arguments[0].clone());
        }
        let zero_base = matches!(&current.kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(&current) == Some(0);
        if units.len() != 1 {
            return None;
        }
        let width = *units.first().expect("one unit");
        if width <= 0 || total % width != 0 || total / width < 2 {
            return None;
        }
        let mut assigns: Vec<SemanticStatement> = Vec::new();
        for position in 0..(total / width) {
            let field = self.path_of(
                receiver,
                &container,
                start + position as i64 * width as i64,
                width,
            )?;
            let (slot, value) = if let Some(inserted) = lanes.get(&(position as i64)) {
                let slot = self.scalar_slot(&field, Some(inserted), width);
                if !assignable(inserted, &slot.ty) {
                    return None;
                }
                (slot, inserted.clone())
            } else if zero_base {
                let slot = self.scalar_slot(&field, None, width);
                let value = zero_of(&slot.ty, evidence);
                (slot, value)
            } else {
                return None;
            };
            assigns.push(assign_stmt(slot, value, evidence));
        }
        self.folded += 1;
        Some(assigns)
    }

    fn scalar_slot(
        &self,
        field: &Arc<SemanticExpression>,
        value: Option<&Arc<SemanticExpression>>,
        width: i32,
    ) -> Arc<SemanticExpression> {
        let mut current = field.clone();
        for _ in 0..6 {
            let TypeConstraint::ManagedValue { ty: nested, .. } = &current.ty else {
                return current;
            };
            if value.is_some_and(|v| {
                matches!(&v.ty, TypeConstraint::ManagedValue { ty: own, .. } if TypeKey::same_definition(own, nested))
            }) {
                return current;
            }
            let first = self
                .catalog
                .instance_fields(nested, &self.context)
                .into_iter()
                .find(|item| item.offset == 0 && item.width == width);
            let Some(first) = first else {
                return current;
            };
            if first.key.name.as_ref() == "value__" {
                return current;
            }
            current = Arc::new(field_expr(&first, current.clone()));
        }
        current
    }

    fn low_bytes(&self, value: &Arc<SemanticExpression>, width: i32) -> Arc<SemanticExpression> {
        let TypeConstraint::ManagedValue { ty: structure, .. } = &value.ty else {
            return value.clone();
        };
        let Some(size) = self.catalog.instance_size(structure, &self.context) else {
            return value.clone();
        };
        if size <= width {
            return value.clone();
        }
        let Some(first) = self
            .catalog
            .instance_fields(structure, &self.context)
            .into_iter()
            .find(|item| item.offset == 0 && item.width == width)
        else {
            return value.clone();
        };
        if first.key.name.as_ref() == "value__" {
            return value.clone();
        }
        Arc::new(field_expr(&first, value.clone()))
    }

    fn whole_struct_element(&mut self, statement: &SemanticStatement) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic {
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if arguments.len() < 3 {
            return None;
        }
        let displacement = SemanticConstants::try_int64(arguments.last()?)?;
        if displacement != ARRAY_HEADER {
            return None;
        }
        let values: Vec<SemanticExpression> = arguments[..arguments.len() - 2].to_vec();
        if values.is_empty() {
            return None;
        }
        let (array, index, size) =
            self.element_address(&Arc::new(arguments[arguments.len() - 2].clone()))?;
        let mut lane_width: i64 = if *access_width > 0 && *access_width % values.len() as i32 == 0 {
            (*access_width / values.len() as i32) as i64
        } else {
            0
        };
        let mut structure: Option<Arc<SemanticExpression>> = None;
        for (lane, value_expr) in values.iter().enumerate() {
            let resolved = self.resolve(&Arc::new(value_expr.clone()));
            let SemanticExpressionKind::Field {
                key,
                receiver: Some(owner),
                is_static: false,
                ..
            } = &resolved.kind
            else {
                return None;
            };
            let TypeConstraint::ManagedValue { ty: owner_type, .. } = &owner.ty else {
                return None;
            };
            if structure
                .as_ref()
                .is_some_and(|s| !matches!(&s.kind, SemanticExpressionKind::Local { id: existing, .. } if Some(*existing) == match &owner.kind { SemanticExpressionKind::Local { id, .. } => Some(*id), _ => None }))
            {
                return None;
            }
            let field_info = self
                .catalog
                .instance_fields(owner_type, &self.context)
                .into_iter()
                .find(|item| item.key.name == key.name);
            let Some(field_info) = field_info else {
                return None;
            };
            if field_info.width <= 0 {
                return None;
            }
            if lane_width == 0 {
                lane_width = field_info.width as i64;
            }
            if field_info.width as i64 != lane_width
                || field_info.offset != lane as i64 * lane_width
            {
                return None;
            }
            structure = Some(owner.clone());
        }
        let structure = structure?;
        let total = lane_width * values.len() as i64;
        let TypeConstraint::ManagedValue {
            ty: structure_type, ..
        } = &structure.ty
        else {
            return None;
        };
        let structure_size = self.catalog.instance_size(structure_type, &self.context)? as i64;
        if structure_size != total
            || (*access_width > 0 && *access_width as i64 != total)
            || size != structure_size
        {
            return None;
        }
        let structure_id = match &structure.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        if !self.assigned_once_whole(structure_id) {
            return None;
        }
        self.folded += 1;
        Some(assign_stmt(
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second: None,
                    extra_indices: Arc::from(Vec::new()),
                },
                structure.ty.clone(),
                statement.evidence.clone(),
            )),
            structure,
            &statement.evidence,
        ))
    }

    fn element_address(
        &self,
        address: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64)> {
        let current = self.resolve(address);
        let (array, offset) = match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => (
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
            ),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => (left.clone(), right.clone()),
            _ => return None,
        };
        if !ManagedArrayType::is_array(&array.ty) {
            return None;
        }
        let resolved_offset = self.resolve(&offset);
        match &resolved_offset.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "<<"
                && SemanticConstants::try_int64(right)
                    .is_some_and(|bits| (0..16).contains(&bits)) =>
            {
                let bits = SemanticConstants::try_int64(right)?;
                Some((array, left.clone(), 1i64 << bits))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "*" | "*u")
                && SemanticConstants::try_int64(right).is_some_and(|s| s > 0) =>
            {
                Some((array, left.clone(), SemanticConstants::try_int64(right)?))
            }
            _ => None,
        }
    }

    fn resolve(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = self.definitions.get(id)
            {
                current = definition.clone();
            } else {
                break;
            }
        }
        current
    }

    fn assigned_once_whole(&self, id: i32) -> bool {
        if !self.definitions.contains_key(&id) {
            return false;
        }
        !self.method.blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(&s.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Field { .. } if rooted_at(target, id)))
            })
        })
    }

    fn container(&self, receiver: &Arc<SemanticExpression>) -> Option<TypeKey> {
        match &receiver.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } if !ManagedArrayType::is_array(&receiver.ty) => Some(reference.clone()),
            _ => None,
        }
    }

    fn field_offset(&self, container: &TypeKey, field: &FieldKey) -> Option<i64> {
        self.catalog
            .instance_fields(container, &self.context)
            .into_iter()
            .find(|item| {
                item.key.name == field.name
                    && TypeKey::same_definition(&item.key.declaring_type, &field.declaring_type)
            })
            .map(|item| item.offset)
    }

    fn zeroed_leaves(
        &self,
        receiver: &Arc<SemanticExpression>,
        container: &TypeKey,
        start: i64,
        end: i64,
        depth: usize,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        if depth > 6 {
            return None;
        }
        let fields = self.catalog.instance_fields(container, &self.context);
        if fields.is_empty() {
            return None;
        }
        let mut leaves: Vec<Arc<SemanticExpression>> = Vec::new();
        for field in &fields {
            let field_end = field.offset + field.width as i64;
            if field.width > 0 && (field_end <= start || field.offset >= end) {
                continue;
            }
            if field.width <= 0 {
                return None;
            }
            let access = Arc::new(field_expr(field, receiver.clone()));
            let inside = field.offset >= start && field_end <= end;
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty {
                let inner = self.zeroed_leaves(
                    &access,
                    nested,
                    start.max(field.offset) - field.offset,
                    end.min(field_end) - field.offset,
                    depth + 1,
                )?;
                leaves.extend(inner);
                continue;
            }
            if !inside {
                return None;
            }
            leaves.push(access);
        }
        Some(leaves)
    }

    fn lane_path(
        &self,
        receiver: &Arc<SemanticExpression>,
        container: &TypeKey,
        offset: i64,
        width: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(exact) = self.path_of(receiver, container, offset, width) {
            return Some(exact);
        }
        let fields = self.catalog.instance_fields(container, &self.context);
        if fields.is_empty() {
            return None;
        }
        let container_size = self.catalog.instance_size(container, &self.context)? as i64;
        if offset < 0
            || offset >= container_size
            || offset + width as i64 > ((container_size + 7) & !7)
        {
            return None;
        }
        let covering = fields.iter().find(|field| {
            field.width > 0 && field.offset <= offset && offset < field.offset + field.width as i64
        })?;
        if covering.offset != offset || covering.width >= width {
            return None;
        }
        let tail_start = covering.offset + covering.width as i64;
        let tail_end = offset + width as i64;
        for other in &fields {
            if std::ptr::eq(other, covering) {
                continue;
            }
            let other_end = if other.width > 0 {
                other.offset + other.width as i64
            } else {
                i64::MAX
            };
            if other.offset < tail_end && tail_start < other_end {
                return None;
            }
        }
        let access = Arc::new(field_expr(covering, receiver.clone()));
        if let TypeConstraint::ManagedValue { ty: nested, .. } = &covering.ty {
            self.lane_path(&access, nested, 0, covering.width)
                .or(Some(access))
        } else {
            Some(access)
        }
    }

    fn path_of(
        &self,
        receiver: &Arc<SemanticExpression>,
        container: &TypeKey,
        offset: i64,
        width: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let mut receiver = receiver.clone();
        let mut container = container.clone();
        let mut offset = offset;
        for _ in 0..6 {
            let fields = self.catalog.instance_fields(&container, &self.context);
            let covering = fields.iter().find(|field| {
                field.width > 0
                    && field.offset <= offset
                    && offset < field.offset + field.width as i64
            })?;
            if offset + width as i64 > covering.offset + covering.width as i64 {
                return None;
            }
            let access = Arc::new(field_expr(covering, receiver.clone()));
            if covering.offset == offset && covering.width == width {
                return Some(access);
            }
            let TypeConstraint::ManagedValue { ty: nested, .. } = &covering.ty else {
                return None;
            };
            receiver = access;
            container = nested.clone();
            offset -= covering.offset;
        }
        None
    }

    fn same_arms(
        &mut self,
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "ssa.select" | "cselect") || arguments.len() != 3 {
            return None;
        }
        let (condition, first, second) = (&arguments[0], &arguments[1], &arguments[2]);
        if !same_value(first, second) {
            return None;
        }
        let impure = SemanticExpressionWalk::all(Some(&Arc::new(condition.clone())))
            .iter()
            .any(|item| {
                matches!(&item.kind, SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. })
                    || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, .. } if n.as_ref().starts_with("call."))
            });
        if impure {
            return None;
        }
        self.folded += 1;
        self.report("同臂", expression, &Arc::new(first.clone()));
        Some(Arc::new(first.clone()))
    }

    fn is_high_register_word_of(
        &self,
        high: &Arc<SemanticExpression>,
        whole: &Arc<SemanticExpression>,
        whole_type: &TypeKey,
    ) -> bool {
        if self.is_direct_high_word(high, whole, whole_type) {
            return true;
        }
        if let SemanticExpressionKind::Local { id: high_id, .. } = &high.kind {
            let mut found = false;
            for block in &self.method.blocks {
                for stmt in block.statements.iter() {
                    if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                        && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if id == high_id)
                    {
                        found = true;
                        if !self.is_direct_high_word(value, whole, whole_type) {
                            return false;
                        }
                    }
                }
            }
            return found;
        }
        false
    }

    fn is_direct_high_word(
        &self,
        expr: &Arc<SemanticExpression>,
        whole: &Arc<SemanticExpression>,
        whole_type: &TypeKey,
    ) -> bool {
        let mut current = expr.clone();
        while let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &current.kind
        {
            if !matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "sign_extend" | "truncate"
            ) {
                break;
            }
            current = operand.clone();
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.compound_part" | REGISTER_LANE_LOAD)
            && arguments.len() == 2
            && same_value(&arguments[0], whole)
            && SemanticConstants::try_int64(&arguments[1]) == Some(1)
        {
            return true;
        }
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            key,
            is_static: false,
        } = &current.kind
            && same_value(receiver, whole)
            && self
                .field_offset(whole_type, key)
                .is_some_and(|off| off >= 8)
        {
            return true;
        }
        false
    }

    fn report(&self, action: &str, _from: &SemanticExpression, _to: &SemanticExpression) {
        if trace_enabled() {
            eprintln!("[precise] {} {}", self.method.method.name, action);
        }
    }
}

fn values_components_len(values: &[SemanticExpression]) -> usize {
    values.len()
}

fn trace_enabled() -> bool {
    crate::cached_env!("IL2CPP_TRACE_PRECISE") == Some("1")
}

fn shifted_or_word_source(defined: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    match &defined.kind {
        SemanticExpressionKind::Binary { operator, left, .. }
            if matches!(operator.as_ref(), ">>u" | ">>") =>
        {
            Some(left.clone())
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == REGISTER_LANE_LOAD && !arguments.is_empty() => {
            Some(Arc::new(arguments[0].clone()))
        }
        _ => None,
    }
}

fn field_expr(field: &AnalystField, receiver: Arc<SemanticExpression>) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Field {
            key: field.key.clone(),
            receiver: Some(receiver),
            is_static: false,
        },
        field.ty.clone(),
        EvidenceSet::empty(),
    )
}

fn assign_stmt(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

fn rooted_at(target: &SemanticExpression, id: i32) -> bool {
    match &target.kind {
        SemanticExpressionKind::Local { id: local_id, .. } => *local_id == id,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => rooted_at(receiver, id),
        _ => false,
    }
}

fn zero_of(ty: &TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    let value = match ty {
        TypeConstraint::Float { width: 64, .. } => ConstValue::F64(0.0),
        TypeConstraint::Float { .. } => ConstValue::F32(0.0),
        TypeConstraint::ManagedReference { .. }
        | TypeConstraint::NativePointer { .. }
        | TypeConstraint::ManagedByRef { .. } => ConstValue::Null,
        _ => ConstValue::I64(0),
    };
    Arc::new(SemanticExpression::constant(
        value,
        ty.clone(),
        evidence.clone(),
    ))
}

fn same_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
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
            SemanticExpressionKind::Constant { value: a, .. },
            SemanticExpressionKind::Constant { value: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => {
            ka == kb
                && sa == sb
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(a), Some(b)) => same_value(a, b),
                    _ => false,
                }
        }
        _ => false,
    }
}

fn compatible(field: &TypeConstraint, lane: &TypeConstraint) -> bool {
    matches!(lane, TypeConstraint::Unknown { .. })
        || matches!(field, TypeConstraint::Float { .. })
            == matches!(lane, TypeConstraint::Float { .. })
}

fn assignable(value: &SemanticExpression, field: &TypeConstraint) -> bool {
    matches!(value.kind, SemanticExpressionKind::Constant { .. })
        || matches!(value.ty, TypeConstraint::Unknown { .. })
        || matches!(field, TypeConstraint::Float { .. })
            == matches!(value.ty, TypeConstraint::Float { .. })
}
