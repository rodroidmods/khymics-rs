//! Port of `Khymics.Decompiler/Semantics/UnmanagedPointerTyping.cs`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, MemoryRegion, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::definition_coverage::DefinitionCoverage;
use super::semantic_cfg::SemanticCfg;
use super::semantic_constants::SemanticConstants;
use super::semantic_flow::SemanticFlow;
use super::semantic_resolvers::IInstanceFieldLookup;

/// 非托管指针（`T*`）沿局部传开：每一次定义都是 T* 的值的局部定成 T*（乐观不动点）。
pub struct UnmanagedPointerTyping;

impl UnmanagedPointerTyping {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let address_taken = address_taken(&method);
        let mut excluded: HashSet<i32> = address_taken.clone();
        excluded.extend(DefinitionCoverage::uncovered(&method));
        let known_null = collect_known_null_locals_by_block(&method, &address_taken);

        let mut definitions: IndexMap<i32, Vec<(Arc<SemanticExpression>, bool)>> = IndexMap::new();
        for block in &method.blocks {
            let mut current_null: Option<HashSet<i32>> =
                known_null.get(&block.id).filter(|s| !s.is_empty()).cloned();
            for statement in block.statements.iter() {
                track_intra_block_null(statement, &mut current_null, &address_taken);
                // C# order: record definition with null-state BEFORE tracking this stmt?
                // C# records, then tracks. Mirror exactly below by re-deriving:
                // (We already tracked; instead record first — see apply_inner note.)
                let _ = &current_null;
            }
            let _ = block;
        }
        // Rebuild definitions in exact C# order (record, then track).
        definitions.clear();
        for block in &method.blocks {
            let mut current_null: Option<HashSet<i32>> =
                known_null.get(&block.id).filter(|s| !s.is_empty()).cloned();
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    let is_known_null_rhs = current_null.as_ref().is_some_and(|s| {
                        matches!(&value.kind, SemanticExpressionKind::Local { id: rhs, .. } if s.contains(rhs))
                    });
                    definitions
                        .entry(*id)
                        .or_default()
                        .push((value.clone(), is_known_null_rhs));
                }
                if current_null.is_some() {
                    // C# mutates the set in place; our Option<HashSet> mirrors that
                    // when the block entry exists.
                    let mut set = current_null.take().expect("some");
                    track_intra_block_null_set(statement, &mut set, &address_taken);
                    current_null = Some(set);
                }
            }
        }

        let mut solver = Solver {
            definitions: &definitions,
            lookup,
            context: method.method.declaring_type.clone(),
            pointers: IndexMap::new(),
            void_pointers: HashSet::new(),
            rejected: excluded.clone(),
        };
        solver.solve();

        let mut changed = false;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut current_null: Option<HashSet<i32>> =
                known_null.get(&block.id).filter(|s| !s.is_empty()).cloned();
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let rewritten = if let Some(null_set) = &current_null
                    && !null_set.is_empty()
                    && let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && let SemanticExpressionKind::Local { id: rhs_id, .. } = &value.kind
                    && null_set.contains(rhs_id)
                    && let Some(target_pointee) = solver.pointers.get(target_id)
                {
                    let ptr_ty = pointer_type(target_pointee, &target.evidence);
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(SemanticExpression {
                                kind: target.kind.clone(),
                                ty: ptr_ty.clone(),
                                evidence: target.evidence.clone(),
                            }),
                            value: Arc::new(SemanticExpression::constant(
                                ConstValue::Null,
                                ptr_ty,
                                value.evidence.clone(),
                            )),
                        },
                        evidence: statement.evidence.clone(),
                    }
                } else {
                    SemanticExpressionMap::map_statement(statement, &|expr: Arc<
                        SemanticExpression,
                    >| {
                        solver.retype(expr)
                    })
                };
                statements.push(rewritten);
                if let Some(set) = current_null.as_mut() {
                    let stmt2 = statements.last().expect("last").clone();
                    track_intra_block_null_set(&stmt2, set, &address_taken);
                }
                let _ = statement;
            }
            if statements
                .iter()
                .zip(block.statements.iter())
                .any(|(a, b)| !std::ptr::eq(a, b))
            {
                changed = true;
                blocks.push(SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ));
            } else {
                blocks.push(block.clone());
            }
        }
        if changed {
            AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    /// 能写成 C# 指针元素的非托管类型（CS0208：禁止含托管引用字段的结构体）。
    pub fn is_element(
        pointee: Option<&TypeConstraint>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> bool {
        is_element_core(pointee, lookup, context, 0)
    }

    /// 元素能写成 C# 指针的那种指针类型（`char*`、`byte*`…）。
    pub fn is_typed_pointer(
        ty: Option<&TypeConstraint>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> bool {
        ty.is_some_and(|t| is_typed_pointer(t, lookup, context))
    }
}

fn pointer_type(pointee: &TypeConstraint, ev: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::NativePointer {
        pointee: Some(Box::new(pointee.clone())),
        address_space: MemoryRegion::UnknownHeap,
        evidence: ev.clone(),
    }
}

fn track_intra_block_null(
    _statement: &SemanticStatement,
    _current_null: &mut Option<HashSet<i32>>,
    _address_taken: &HashSet<i32>,
) {
    // 占位：真正的跟踪在 track_intra_block_null_set（与 C# 同步顺序在重建循环里）。
}

fn track_intra_block_null_set(
    statement: &SemanticStatement,
    current_null: &mut HashSet<i32>,
    address_taken: &HashSet<i32>,
) {
    for expr in SemanticExpressionWalk::all_statement(statement) {
        for by_ref_id in SemanticFlow::by_ref_locals(&expr) {
            current_null.remove(&by_ref_id);
        }
        match &expr.kind {
            SemanticExpressionKind::AddressOf { target } => {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    current_null.remove(id);
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                for captured in SemanticExpressionWalk::all(Some(&expr)) {
                    if let SemanticExpressionKind::Local { id, .. } = &captured.kind {
                        current_null.remove(id);
                    }
                }
            }
            _ => {}
        }
    }
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let SemanticExpressionKind::Local { id: written, .. } = &target.kind
    {
        let is_null_assign = matches!(
            &value.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(value) == Some(0);
        let is_copy_of_null = matches!(&value.kind, SemanticExpressionKind::Local { id: src, .. } if current_null.contains(src));
        if !address_taken.contains(written) && (is_null_assign || is_copy_of_null) {
            current_null.insert(*written);
        } else {
            current_null.remove(written);
        }
    }
}

/// 前向必空数据流（交集格）：入口每条前驱边都被条件分支证明为空且沿途未重赋值。
fn collect_known_null_locals_by_block(
    method: &SemanticMethod,
    address_taken: &HashSet<i32>,
) -> IndexMap<i32, HashSet<i32>> {
    let cfg = SemanticCfg::build(method, None);
    if cfg.has_unresolved_indirect_branch() {
        return IndexMap::new();
    }
    let mut normal_preds: IndexMap<i32, Vec<i32>> = IndexMap::new();
    let mut exception_preds: IndexMap<i32, Vec<i32>> = IndexMap::new();
    let mut edge_nulls: IndexMap<(i32, i32), HashSet<i32>> = IndexMap::new();
    let mut assigned_in_block: IndexMap<i32, HashSet<i32>> = IndexMap::new();
    for block in &method.blocks {
        let mut assigned: HashSet<i32> = HashSet::new();
        for stmt in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned.insert(*id);
            }
            for expr in SemanticExpressionWalk::all_statement(stmt) {
                for by_ref_id in SemanticFlow::by_ref_locals(&expr) {
                    assigned.insert(by_ref_id);
                }
                match &expr.kind {
                    SemanticExpressionKind::AddressOf { target } => {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            assigned.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Lambda { .. } => {
                        for captured in SemanticExpressionWalk::all(Some(&expr)) {
                            if let SemanticExpressionKind::Local { id, .. } = &captured.kind {
                                assigned.insert(*id);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        assigned_in_block.insert(block.id, assigned);
        for succ in cfg.successors_of(block.id, false).iter() {
            normal_preds.entry(*succ).or_default().push(block.id);
        }
        for exc_succ in block.exception_successors.iter() {
            exception_preds.entry(*exc_succ).or_default().push(block.id);
        }
        if let Some(last) = block.statements.last()
            && let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            && true_block != false_block
            && let SemanticExpressionKind::Binary { operator, .. } = &condition.kind
            && matches!(operator.as_ref(), "==" | "!=")
            && let Some(tested_id) = try_null_tested_local(condition)
            && !address_taken.contains(&tested_id)
        {
            let null_target = if operator.as_ref() == "==" {
                *true_block
            } else {
                *false_block
            };
            edge_nulls
                .entry((block.id, null_target))
                .or_default()
                .insert(tested_id);
        }
    }
    let mut known: IndexMap<i32, HashSet<i32>> = IndexMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for block in &method.blocks {
            if block.id == method.entry_block_id {
                continue;
            }
            let has_normal = normal_preds.get(&block.id).is_some_and(|v| !v.is_empty());
            let has_exc = exception_preds
                .get(&block.id)
                .is_some_and(|v| !v.is_empty());
            if !has_normal && !has_exc {
                continue;
            }
            let mut intersection: Option<HashSet<i32>> = None;
            if has_normal {
                for pred in normal_preds[&block.id].clone() {
                    let mut out_set: HashSet<i32> = HashSet::new();
                    if let Some(pred_in) = known.get(&pred) {
                        out_set.extend(pred_in.iter().copied());
                        out_set.retain(|id| !assigned_in_block[&pred].contains(id));
                    }
                    if let Some(edge) = edge_nulls.get(&(pred, block.id)) {
                        out_set.extend(edge.iter().copied());
                    }
                    intersect_into(&mut intersection, out_set);
                }
            }
            if has_exc {
                for pred in exception_preds[&block.id].clone() {
                    let mut out_set: HashSet<i32> = HashSet::new();
                    if let Some(pred_in) = known.get(&pred) {
                        out_set.extend(pred_in.iter().copied());
                        out_set.retain(|id| !assigned_in_block[&pred].contains(id));
                    }
                    intersect_into(&mut intersection, out_set);
                }
            }
            if let Some(intersection) = intersection
                && known.get(&block.id) != Some(&intersection)
            {
                known.insert(block.id, intersection);
                changed = true;
            }
        }
    }
    known
}

fn intersect_into(intersection: &mut Option<HashSet<i32>>, out_set: HashSet<i32>) {
    match intersection {
        None => *intersection = Some(out_set),
        Some(current) => current.retain(|id| out_set.contains(id)),
    }
}

fn try_null_tested_local(condition: &Arc<SemanticExpression>) -> Option<i32> {
    let SemanticExpressionKind::Binary { left, right, .. } = &condition.kind else {
        return None;
    };
    if let SemanticExpressionKind::Local { id, .. } = &left.kind
        && is_zero_or_null_const(right)
    {
        return Some(*id);
    }
    if let SemanticExpressionKind::Local { id, .. } = &right.kind
        && is_zero_or_null_const(left)
    {
        return Some(*id);
    }
    None
}

fn is_zero_or_null_const(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(expression) == Some(0)
}

fn is_element_core(
    pointee: Option<&TypeConstraint>,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: Option<&TypeKey>,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    match pointee {
        Some(TypeConstraint::Integer { width, .. }) => matches!(width, 1 | 8 | 16 | 32 | 64),
        Some(TypeConstraint::Float { width, .. }) => matches!(width, 32 | 64),
        Some(TypeConstraint::Enum { .. }) => true,
        Some(TypeConstraint::FunctionPointer { .. }) => true,
        Some(TypeConstraint::NativePointer { pointee: None, .. }) => true,
        Some(TypeConstraint::NativePointer {
            pointee: Some(inner),
            ..
        }) => is_element_core(Some(inner), lookup, context, depth + 1),
        Some(TypeConstraint::ManagedValue { ty, .. })
            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void" =>
        {
            false
        }
        Some(TypeConstraint::ManagedValue { ty, .. }) => {
            is_unmanaged_struct(ty, lookup, context, depth + 1)
        }
        _ => false,
    }
}

fn is_unmanaged_struct(
    struct_key: &TypeKey,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: Option<&TypeKey>,
    depth: usize,
) -> bool {
    let Some(lookup) = lookup else {
        return true;
    };
    if lookup.is_value_type(struct_key, context) == Some(false) {
        return false;
    }
    if let Some(complete) = lookup.complete_unboxed_instance_fields(struct_key, context) {
        return complete
            .iter()
            .all(|(_, binding)| is_element_core(Some(&binding.ty), Some(lookup), context, depth));
    }
    if let Some(fields) = lookup.value_type_instance_fields(struct_key, context) {
        return fields
            .iter()
            .all(|field| is_element_core(Some(&field.ty), Some(lookup), context, depth));
    }
    true
}

fn is_typed_pointer(
    ty: &TypeConstraint,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: Option<&TypeKey>,
) -> bool {
    matches!(ty, TypeConstraint::NativePointer { pointee: Some(inner), .. }
        if is_element_core(Some(inner), lookup, context, 0))
}

fn is_void_pointer_type(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::NativePointer { pointee: None, .. })
        || matches!(ty, TypeConstraint::NativePointer { pointee: Some(inner), .. }
            if matches!(&**inner, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void"))
}

fn address_taken(method: &SemanticMethod) -> HashSet<i32> {
    let mut taken: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::Lambda { .. } => {
                        for local in SemanticExpressionWalk::all(Some(&node)) {
                            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                                taken.insert(*id);
                            }
                        }
                    }
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            taken.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Unary {
                        operator, operand, ..
                    } if operator.to_ascii_lowercase().contains("addr")
                        || matches!(operator.as_ref(), "&" | "ref" | "out") =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                            taken.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        for (index, argument) in arguments.iter().enumerate() {
                            if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                                let by_ref = if index < parameter_types.len() {
                                    matches!(
                                        parameter_types[index],
                                        TypeConstraint::ManagedByRef { .. }
                                    )
                                } else {
                                    matches!(argument.ty, TypeConstraint::ManagedByRef { .. })
                                };
                                if by_ref {
                                    taken.insert(*id);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    taken
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ShapeKind {
    Not,
    Null,
    Pending,
    VoidPointer,
    Pointer,
}

#[derive(Clone)]
struct Shape {
    kind: ShapeKind,
    pointee: Option<TypeConstraint>,
}

impl Shape {
    fn not() -> Shape {
        Shape {
            kind: ShapeKind::Not,
            pointee: None,
        }
    }
    fn null() -> Shape {
        Shape {
            kind: ShapeKind::Null,
            pointee: None,
        }
    }
    fn pending() -> Shape {
        Shape {
            kind: ShapeKind::Pending,
            pointee: None,
        }
    }
    fn void_ptr() -> Shape {
        Shape {
            kind: ShapeKind::VoidPointer,
            pointee: None,
        }
    }
    fn of(pointee: TypeConstraint) -> Shape {
        Shape {
            kind: ShapeKind::Pointer,
            pointee: Some(pointee),
        }
    }
    fn is_pointer_like(&self) -> bool {
        matches!(self.kind, ShapeKind::Pointer | ShapeKind::Pending)
    }
    fn join(&self, other: &Shape) -> Shape {
        use ShapeKind::*;
        match (self.kind, other.kind) {
            (Not, _) | (_, Not) => Shape::not(),
            (Null, _) => other.clone(),
            (_, Null) => self.clone(),
            (Pending, _) => other.clone(),
            (_, Pending) => self.clone(),
            (VoidPointer, VoidPointer) => Shape::void_ptr(),
            (VoidPointer, _) | (_, VoidPointer) => Shape::not(),
            _ => {
                let same = match (&self.pointee, &other.pointee) {
                    (Some(a), Some(b)) => same_shape(a, b),
                    _ => false,
                };
                if same { self.clone() } else { Shape::not() }
            }
        }
    }
}

fn same_shape(a: &TypeConstraint, b: &TypeConstraint) -> bool {
    match (a, b) {
        (TypeConstraint::Unknown { .. }, TypeConstraint::Unknown { .. }) => true,
        (
            TypeConstraint::Integer {
                width: wa,
                signedness: sa,
                ..
            },
            TypeConstraint::Integer {
                width: wb,
                signedness: sb,
                ..
            },
        ) => wa == wb && sa == sb,
        (TypeConstraint::Float { width: wa, .. }, TypeConstraint::Float { width: wb, .. }) => {
            wa == wb
        }
        (
            TypeConstraint::ManagedReference { ty: ta, .. },
            TypeConstraint::ManagedReference { ty: tb, .. },
        ) => ta == tb,
        (
            TypeConstraint::ManagedValue { ty: ta, .. },
            TypeConstraint::ManagedValue { ty: tb, .. },
        ) => ta == tb,
        (
            TypeConstraint::NativePointer { pointee: pa, .. },
            TypeConstraint::NativePointer { pointee: pb, .. },
        ) => match (pa, pb) {
            (None, None) => true,
            (Some(x), Some(y)) => same_shape(x, y),
            _ => false,
        },
        (
            TypeConstraint::Enum {
                ty: ta,
                underlying: ua,
                ..
            },
            TypeConstraint::Enum {
                ty: tb,
                underlying: ub,
                ..
            },
        ) => ta == tb && same_shape(ua, ub),
        _ => false,
    }
}

struct Solver<'a> {
    definitions: &'a IndexMap<i32, Vec<(Arc<SemanticExpression>, bool)>>,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    context: TypeKey,
    pointers: IndexMap<i32, TypeConstraint>,
    void_pointers: HashSet<i32>,
    rejected: HashSet<i32>,
}

impl<'a> Solver<'a> {
    fn solve(&mut self) {
        for _outer in 0..64 {
            let mut changed = true;
            for _round in 0..64 {
                if !changed {
                    break;
                }
                changed = false;
                for (id, values) in self.definitions.clone() {
                    if self.rejected.contains(&id) {
                        continue;
                    }
                    let mut shape = Shape::null();
                    for (value, is_known_null_rhs) in &values {
                        let item_shape = if *is_known_null_rhs {
                            Shape::null()
                        } else {
                            self.evaluate(value)
                        };
                        shape = shape.join(&item_shape);
                        if shape.kind == ShapeKind::Not {
                            break;
                        }
                    }
                    match shape.kind {
                        ShapeKind::Pointer => {
                            let pointee = shape.pointee.clone().expect("pointer pointee");
                            if self.void_pointers.contains(&id) {
                                self.reject(id);
                                changed = true;
                            } else if !self.pointers.contains_key(&id) {
                                self.pointers.insert(id, pointee);
                                changed = true;
                            } else if !same_shape(&self.pointers[&id].clone(), &pointee) {
                                self.reject(id);
                                changed = true;
                            }
                        }
                        ShapeKind::VoidPointer => {
                            if self.pointers.contains_key(&id) {
                                self.reject(id);
                                changed = true;
                            } else if self.void_pointers.insert(id) {
                                changed = true;
                            }
                        }
                        ShapeKind::Not => {
                            self.reject(id);
                            changed = true;
                        }
                        _ => {}
                    }
                }
            }
            if !self.verify() {
                break;
            }
        }
    }

    fn verify(&mut self) -> bool {
        let mut rejected_any = false;
        let candidates: Vec<i32> = self
            .pointers
            .keys()
            .copied()
            .chain(self.void_pointers.iter().copied())
            .collect();
        for id in candidates {
            let Some(values) = self.definitions.get(&id) else {
                continue;
            };
            for (value, is_known_null_rhs) in values.clone() {
                if is_known_null_rhs {
                    continue;
                }
                let item_shape = self.evaluate(&value);
                if matches!(item_shape.kind, ShapeKind::Pending | ShapeKind::Not) {
                    self.reject(id);
                    rejected_any = true;
                    break;
                }
            }
        }
        rejected_any
    }

    fn reject(&mut self, id: i32) {
        self.rejected.insert(id);
        self.pointers.shift_remove(&id);
        self.void_pointers.remove(&id);
    }

    fn evaluate(&self, value: &SemanticExpression) -> Shape {
        match &value.kind {
            SemanticExpressionKind::Constant { .. }
                if matches!(
                    &value.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        ..
                    }
                ) || SemanticConstants::try_int64(value) == Some(0) =>
            {
                Shape::null()
            }
            SemanticExpressionKind::AddressOf { target } => {
                if self.is_element_allowed(Some(&target.ty)) {
                    Shape::of(target.ty.clone())
                } else {
                    Shape::not()
                }
            }
            SemanticExpressionKind::StackAlloc { element_type, .. } => {
                if self.is_element_allowed(Some(element_type)) {
                    Shape::of(element_type.clone())
                } else {
                    Shape::not()
                }
            }
            SemanticExpressionKind::Local { id, .. } => {
                if self.rejected.contains(id) {
                    return Shape::not();
                }
                if let Some(pointee) = self.pointers.get(id) {
                    return Shape::of(pointee.clone());
                }
                if self.void_pointers.contains(id) {
                    return Shape::void_ptr();
                }
                if self.definitions.contains_key(id) {
                    return Shape::pending();
                }
                if is_typed_pointer(&value.ty, self.lookup, Some(&self.context)) {
                    if let TypeConstraint::NativePointer {
                        pointee: Some(inner),
                        ..
                    } = &value.ty
                    {
                        return Shape::of((**inner).clone());
                    }
                }
                if is_void_pointer_type(&value.ty) {
                    return Shape::void_ptr();
                }
                Shape::not()
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if operator.as_ref() == "+" => {
                let left_shape = self.evaluate(left);
                let right_shape = self.evaluate(right);
                if left_shape.is_pointer_like() && is_offset(right, &right_shape) {
                    return left_shape;
                }
                if right_shape.is_pointer_like() && is_offset(left, &left_shape) {
                    return right_shape;
                }
                Shape::not()
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if operator.as_ref() == "-" => {
                let left_shape = self.evaluate(left);
                let right_shape = self.evaluate(right);
                if left_shape.is_pointer_like() && is_offset(right, &right_shape) {
                    return left_shape;
                }
                Shape::not()
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add"
                    | "arm64.add"
                    | "arm64.store_writeback"
                    | "arm64.load_writeback"
                    | "arm64.address_writeback"
            ) && arguments.len() == 2 =>
            {
                let left_shape = self.evaluate(&Arc::new(arguments[0].clone()));
                let right_shape = self.evaluate(&Arc::new(arguments[1].clone()));
                if left_shape.is_pointer_like() && is_offset(&arguments[1], &right_shape) {
                    return left_shape;
                }
                if right_shape.is_pointer_like() && is_offset(&arguments[0], &left_shape) {
                    return right_shape;
                }
                Shape::not()
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub") && arguments.len() == 2 => {
                let left_shape = self.evaluate(&Arc::new(arguments[0].clone()));
                let right_shape = self.evaluate(&Arc::new(arguments[1].clone()));
                if left_shape.is_pointer_like() && is_offset(&arguments[1], &right_shape) {
                    return left_shape;
                }
                Shape::not()
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "zero_extend" | "sign_extend" | "cast" | "copy"
            ) =>
            {
                if is_typed_pointer(&value.ty, self.lookup, Some(&self.context)) {
                    if let TypeConstraint::NativePointer {
                        pointee: Some(inner),
                        ..
                    } = &value.ty
                    {
                        return Shape::of((**inner).clone());
                    }
                }
                if matches!(&value.ty, TypeConstraint::Integer { width: 64, .. })
                    || matches!(
                        value.ty,
                        TypeConstraint::NativePointer { .. } | TypeConstraint::Unknown { .. }
                    )
                {
                    return self.evaluate(operand);
                }
                Shape::not()
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let t = self.evaluate(&Arc::new(arguments[1].clone()));
                let f = self.evaluate(&Arc::new(arguments[2].clone()));
                t.join(&f)
            }
            _ => {
                if is_typed_pointer(&value.ty, self.lookup, Some(&self.context)) {
                    if let TypeConstraint::NativePointer {
                        pointee: Some(inner),
                        ..
                    } = &value.ty
                    {
                        return Shape::of((**inner).clone());
                    }
                }
                if is_void_pointer_type(&value.ty) {
                    return Shape::void_ptr();
                }
                Shape::not()
            }
        }
    }

    fn is_element_allowed(&self, pointee: Option<&TypeConstraint>) -> bool {
        is_element_core(pointee, self.lookup, Some(&self.context), 0)
    }

    fn retype(&self, node: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &node.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(pointee) = self.pointers.get(id) {
                    let already = matches!(&node.ty, TypeConstraint::NativePointer { pointee: Some(existing), .. }
                        if same_shape(existing, pointee));
                    if already {
                        return node;
                    }
                    return Arc::new(SemanticExpression {
                        kind: node.kind.clone(),
                        ty: pointer_type(pointee, &node.evidence),
                        evidence: node.evidence.clone(),
                    });
                }
                if self.void_pointers.contains(id) {
                    if is_void_pointer_type(&node.ty) {
                        return node;
                    }
                    return Arc::new(SemanticExpression {
                        kind: node.kind.clone(),
                        ty: TypeConstraint::NativePointer {
                            pointee: None,
                            address_space: MemoryRegion::UnknownHeap,
                            evidence: node.evidence.clone(),
                        },
                        evidence: node.evidence.clone(),
                    });
                }
                node
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "+" | "-")
                && !is_typed_pointer(&node.ty, self.lookup, Some(&self.context)) =>
            {
                if let Some(pointee) = self.offset_pointee(operator, left, right) {
                    return Arc::new(SemanticExpression {
                        kind: node.kind.clone(),
                        ty: pointer_type(&pointee, &node.evidence),
                        evidence: node.evidence.clone(),
                    });
                }
                node
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add"
                    | "arm64.add"
                    | "ptr.subtract"
                    | "arm64.sub"
                    | "arm64.store_writeback"
                    | "arm64.load_writeback"
                    | "arm64.address_writeback"
            ) && arguments.len() == 2 =>
            {
                let op = if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub") {
                    "-"
                } else {
                    "+"
                };
                let Some(pointee) = self.offset_pointee(
                    op,
                    &Arc::new(arguments[0].clone()),
                    &Arc::new(arguments[1].clone()),
                ) else {
                    return node;
                };
                let mut expr = (*node).clone();
                if matches!(
                    name.as_ref(),
                    "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
                ) {
                    if let SemanticExpressionKind::RuntimeIntrinsic { name: n, .. } = &mut expr.kind
                    {
                        *n = Arc::from("ptr.add");
                    }
                    expr.ty = pointer_type(&pointee, &node.evidence);
                } else if !is_typed_pointer(&node.ty, self.lookup, Some(&self.context)) {
                    expr.ty = pointer_type(&pointee, &node.evidence);
                } else {
                    return node;
                }
                Arc::new(expr)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if operator.as_ref() == "copy"
                && matches!(node.ty, TypeConstraint::ManagedReference { .. }) =>
            {
                self.unwrap_typed_pointer(operand).unwrap_or(node)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect")
                && arguments.len() == 3
                && !is_typed_pointer(&node.ty, self.lookup, Some(&self.context)) =>
            {
                if let Some(pointee) = self.select_pointee(
                    &Arc::new(arguments[1].clone()),
                    &Arc::new(arguments[2].clone()),
                ) {
                    return Arc::new(SemanticExpression {
                        kind: node.kind.clone(),
                        ty: pointer_type(&pointee, &node.evidence),
                        evidence: node.evidence.clone(),
                    });
                }
                node
            }
            _ => node,
        }
    }

    fn unwrap_typed_pointer(
        &self,
        expr: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut cur = expr.clone();
        for _ in 0..4 {
            if is_typed_pointer(&cur.ty, self.lookup, Some(&self.context)) {
                return Some(cur);
            }
            match &cur.kind {
                SemanticExpressionKind::Unary {
                    operator, operand, ..
                } if matches!(
                    operator.as_ref(),
                    "cast" | "copy" | "zero_extend" | "sign_extend"
                ) && (matches!(&cur.ty, TypeConstraint::Integer { width: 64, .. })
                    || matches!(cur.ty, TypeConstraint::Unknown { .. })) =>
                {
                    cur = operand.clone();
                }
                _ => break,
            }
        }
        None
    }

    fn select_pointee(
        &self,
        when_true: &Arc<SemanticExpression>,
        when_false: &Arc<SemanticExpression>,
    ) -> Option<TypeConstraint> {
        let true_ptr = if is_typed_pointer(&when_true.ty, self.lookup, Some(&self.context)) {
            match &when_true.ty {
                TypeConstraint::NativePointer {
                    pointee: Some(inner),
                    ..
                } => Some((**inner).clone()),
                _ => None,
            }
        } else {
            None
        };
        let false_ptr = if is_typed_pointer(&when_false.ty, self.lookup, Some(&self.context)) {
            match &when_false.ty {
                TypeConstraint::NativePointer {
                    pointee: Some(inner),
                    ..
                } => Some((**inner).clone()),
                _ => None,
            }
        } else {
            None
        };
        match (true_ptr, false_ptr) {
            (Some(a), Some(b)) => same_shape(&a, &b).then_some(a),
            (Some(a), None) if is_null_constant(when_false) => Some(a),
            (None, Some(b)) if is_null_constant(when_true) => Some(b),
            _ => None,
        }
    }

    fn offset_pointee(
        &self,
        op: &str,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> Option<TypeConstraint> {
        let left_pointer = is_typed_pointer(&left.ty, self.lookup, Some(&self.context));
        let right_pointer = is_typed_pointer(&right.ty, self.lookup, Some(&self.context));
        let is_int_like = |ty: &TypeConstraint| {
            matches!(
                ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Unknown { .. }
                    | TypeConstraint::Enum { .. }
            )
        };
        if left_pointer && !right_pointer && is_int_like(&right.ty) {
            if let TypeConstraint::NativePointer {
                pointee: Some(inner),
                ..
            } = &left.ty
            {
                return Some((**inner).clone());
            }
        }
        if op == "+"
            && right_pointer
            && !left_pointer
            && is_int_like(&left.ty)
            && let TypeConstraint::NativePointer {
                pointee: Some(inner),
                ..
            } = &right.ty
        {
            return Some((**inner).clone());
        }
        None
    }
}

fn is_offset(operand: &SemanticExpression, shape: &Shape) -> bool {
    matches!(shape.kind, ShapeKind::Not | ShapeKind::Null)
        && matches!(
            operand.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Unknown { .. }
                | TypeConstraint::Enum { .. }
        )
}

fn is_null_constant(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || SemanticConstants::try_int64(expression) == Some(0)
}
