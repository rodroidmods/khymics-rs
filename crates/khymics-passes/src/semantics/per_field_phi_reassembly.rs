//! Port of `Khymics.Decompiler/Semantics/PerFieldPhiReassembly.cs` (730 lines).
//!
//! 编译器的标量替换（SROA）把一颗值类型的 φ 拆成每个叶子字段一个 φ：每条来路给一组标量局部赋值——要么都取自同一颗值的叶子，要么全是 0——
//! 汇合之后再一个叶子一个叶子地写满一颗同类型的值类型局部。这里做它的逆变换：每条来路上补一句整值局部 `w = 那颗值` / `w = default`，
//! 汇合处那串逐叶子写换成 `目标 = w`。
//!
//! C# `lookup as ITrivialConstructorLookup` 经
//! `IInstanceFieldLookup::trivial_constructor_lookup` 借用面取得同一对象。
//! NOTE(port): C# `StructuralEquality.Equal` 未落地，用 foundation
//! `SemanticDefinitions::structurally_equal`（忽略 evidence/宽度）。
//! NOTE(port): C# `ReferenceEqualityComparer` 字典按 `Arc` 指针相等或结构相等查找
//! （`arguments` 元素是值、走访/改写会重新包 `Arc`）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::dead_local_elimination::DeadLocalElimination;
use super::frame_slot_promotion::FrameSlotPromotion;
use super::indirect_result_abi::IndirectResultAbi;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, ITrivialConstructorLookup, ValueTypeField};

const MAXIMUM_DEPTH: i32 = 4;
const NULLABLE_HAS_VALUE: &str = "hasValue";
const NULLABLE_VALUE: &str = "value";

/// C# `record PerFieldPhiReassemblyResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct PerFieldPhiReassemblyResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct PerFieldPhiReassembly;

type Path = Vec<Arc<str>>;
type WriteEntry = (Path, Arc<SemanticExpression>);
type Definition = (i32, i32, Arc<SemanticExpression>);

fn make_local(id: i32, ty: TypeConstraint, evidence: EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id,
            preferred_name: None,
            ssa_identity: 0,
        },
        ty,
        evidence,
    })
}

fn make_default(ty: TypeConstraint, evidence: EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("Default"),
            arguments: Arc::from(Vec::<SemanticExpression>::new()),
            access: None,
            is_slot_address: false,
            access_width: 0,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
            usage_method: None,
            usage_field: None,
        },
        ty,
        evidence,
    })
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        Some(*id)
    } else {
        None
    }
}

fn path_of(names: &[&str]) -> Path {
    names.iter().map(|n| Arc::from(*n)).collect()
}

impl PerFieldPhiReassembly {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> PerFieldPhiReassemblyResult {
        let Some(lookup) = lookup else {
            return PerFieldPhiReassemblyResult { method, folded: 0 };
        };

        let mut definitions: HashMap<i32, Vec<Definition>> = HashMap::new();
        let mut uses: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let target: Option<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let Some(id) = local_id(target) {
                            definitions.entry(id).or_default().push((
                                block.id,
                                index as i32,
                                value.clone(),
                            ));
                        }
                        Some(target.clone())
                    }
                    _ => None,
                };

                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let Some(used_id) = local_id(&node) {
                        let is_target = target.as_ref().is_some_and(|t| Arc::ptr_eq(t, &node));
                        if !is_target {
                            *uses.entry(used_id).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        // C# `lookup as ITrivialConstructorLookup`：经借用面取回同一对象。
        let constructors: Option<&dyn ITrivialConstructorLookup> = lookup
            .trivial_constructor_lookup()
            .map(|lookup| lookup as &dyn ITrivialConstructorLookup);

        let mut assigned_parameters: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                    && let SemanticExpressionKind::Parameter { index, .. } = &target.kind
                {
                    assigned_parameters.insert(*index);
                }
            }
        }

        let context = method.method.declaring_type.clone();
        let mut inserts: HashMap<i32, Vec<(i32, SemanticStatement)>> = HashMap::new();
        let mut replaced: HashMap<i32, Vec<(usize, usize, SemanticStatement)>> = HashMap::new();
        let mut claimed: HashSet<i32> = HashSet::new();
        let mut packed: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        let mut packed_carried: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> =
            Vec::new();
        let mut next_local: Option<i32> = None;
        let mut folded = 0i32;

        for block in &method.blocks {
            let mut start = 0usize;
            while start < block.statements.len() {
                // 汇合处逐叶子写满一颗值类型局部。
                if let Some((root, statement_count, writes)) =
                    Self::run(&block.statements, start, constructors, lookup, &context)
                    && let Some(whole) = Self::reassemble(
                        &root.ty.clone(),
                        &writes,
                        &block.statements[start].evidence,
                        &method,
                        &definitions,
                        &uses,
                        &mut claimed,
                        &assigned_parameters,
                        lookup,
                        &context,
                        &mut inserts,
                        &mut next_local,
                        &mut folded,
                    )
                {
                    let statement = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: root,
                            value: whole,
                        },
                        evidence: block.statements[start].evidence.clone(),
                    };
                    replaced
                        .entry(block.id)
                        .or_default()
                        .push((start, statement_count, statement));
                    start += statement_count;
                    continue;
                }

                // 9–16 字节的 Nullable 经两个通用寄存器汇合，汇合处按两寄存器打包：`hasValue ? new T?(value) : default`。
                for node in SemanticExpressionWalk::all_statement(&block.statements[start]) {
                    let Some((has_value, value)) = Self::packed_nullable(&node) else {
                        continue;
                    };

                    if let Some(carried) =
                        Self::carried_whole(&has_value, &value, &definitions, lookup, &context)
                    {
                        packed_carried.push((node.clone(), carried));
                        folded += 1;
                    } else if let Some(packed_whole) = Self::reassemble(
                        &node.ty.clone(),
                        &[
                            (path_of(&[NULLABLE_HAS_VALUE]), has_value),
                            (path_of(&[NULLABLE_VALUE]), value),
                        ],
                        &node.evidence.clone(),
                        &method,
                        &definitions,
                        &uses,
                        &mut claimed,
                        &assigned_parameters,
                        lookup,
                        &context,
                        &mut inserts,
                        &mut next_local,
                        &mut folded,
                    ) {
                        packed.push((node.clone(), packed_whole));
                    }
                }
                start += 1;
            }
        }

        if folded == 0 {
            return PerFieldPhiReassemblyResult { method, folded: 0 };
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let packed_any = !(packed.is_empty() && packed_carried.is_empty());
            let block_mentions_packed = packed_any
                && block
                    .statements
                    .iter()
                    .flat_map(SemanticExpressionWalk::all_statement)
                    .any(|node| {
                        packed.iter().chain(packed_carried.iter()).any(|(from, _)| {
                            Arc::ptr_eq(from, &node) || from.as_ref() == node.as_ref()
                        })
                    });
            if !inserts.contains_key(&block.id)
                && !replaced.contains_key(&block.id)
                && !block_mentions_packed
            {
                continue;
            }

            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut index = 0usize;
            while index < block.statements.len() {
                if let Some(list) = inserts.get(&block.id) {
                    for (before, statement) in list {
                        if *before == index as i32 {
                            statements.push(statement.clone());
                        }
                    }
                }

                if let Some(run) = replaced
                    .get(&block.id)
                    .and_then(|runs| runs.iter().find(|run| run.0 == index))
                {
                    statements.push(run.2.clone());
                    index += run.1;
                    continue;
                }

                statements.push(if !packed_any {
                    block.statements[index].clone()
                } else {
                    let packed_ref = &packed;
                    let carried_ref = &packed_carried;
                    SemanticExpressionRewrite::statement(
                        &block.statements[index],
                        &|node: Arc<SemanticExpression>| {
                            if let Some((_, whole)) = packed_ref.iter().find(|(from, _)| {
                                Arc::ptr_eq(from, &node) || from.as_ref() == node.as_ref()
                            }) {
                                return whole.clone();
                            }
                            if let Some((_, carried)) = carried_ref.iter().find(|(from, _)| {
                                Arc::ptr_eq(from, &node) || from.as_ref() == node.as_ref()
                            }) {
                                return carried.clone();
                            }
                            node
                        },
                        false,
                    )
                });
                index += 1;
            }

            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }

        PerFieldPhiReassemblyResult {
            method: DeadLocalElimination::apply(SemanticReachability::keep_reachable(
                &method, &rewritten,
            )),
            folded,
        }
    }

    /// 计划成了：每条来路补一句整值赋值，返回那颗整值局部。
    #[allow(clippy::too_many_arguments)]
    fn reassemble(
        whole_type: &TypeConstraint,
        writes: &[WriteEntry],
        evidence: &EvidenceSet,
        method: &SemanticMethod,
        definitions: &HashMap<i32, Vec<Definition>>,
        uses: &HashMap<i32, i32>,
        claimed: &mut HashSet<i32>,
        assigned_parameters: &HashSet<i32>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        inserts: &mut HashMap<i32, Vec<(i32, SemanticStatement)>>,
        next_local: &mut Option<i32>,
        folded: &mut i32,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty: type_key, .. } = whole_type else {
            return None;
        };
        let paths: Vec<Path> = writes.iter().map(|(path, _)| path.clone()).collect();
        if !Self::covers(type_key, &paths, lookup, context, 0) {
            return None;
        }
        let plan = Self::plan(
            type_key,
            writes,
            definitions,
            uses,
            claimed,
            assigned_parameters,
            lookup,
            context,
        )?;

        if next_local.is_none() {
            let mut max = 0i32;
            let mut seen = false;
            for item in method.blocks.iter() {
                for stmt in item.statements.iter() {
                    // C# `.DefaultIfEmpty(0).Max() + 1`
                    for node in SemanticExpressionWalk::all_statement(stmt) {
                        if let Some(id) = local_id(&node) {
                            if !seen || id > max {
                                max = id;
                            }
                            seen = true;
                        }
                    }
                }
            }
            *next_local = Some(if seen { max + 1 } else { 1 });
        }
        let id = next_local.unwrap();
        *next_local = Some(id + 1);

        let whole = make_local(id, whole_type.clone(), evidence.clone());
        for (arm, before, source) in plan {
            let value =
                source.unwrap_or_else(|| make_default(whole_type.clone(), evidence.clone()));
            inserts.entry(arm).or_default().push((
                before,
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: whole.clone(),
                        value,
                    },
                    evidence: evidence.clone(),
                },
            ));
        }

        *folded += 1;
        Some(whole)
    }

    /// 从 `start` 起连着几句写同一颗值类型局部的字段（含已折回的平凡内联 setter，如 `t.set_mode(v)`）：
    /// 返回那颗局部、消费的语句条数，以及展开后的叶子路径与右值（右值为平凡值类型构造如 `new Color(r, g, b, a)` 时按构造字段展开成叶子）。
    fn run(
        statements: &[SemanticStatement],
        start: usize,
        constructors: Option<&dyn ITrivialConstructorLookup>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, usize, Vec<WriteEntry>)> {
        let mut root: Option<Arc<SemanticExpression>> = None;
        let mut writes: Vec<WriteEntry> = Vec::new();
        let mut statement_count = 0usize;
        for index in start..statements.len() {
            let Some((owner, path, value)) = Self::try_field_write(&statements[index]) else {
                break;
            };
            let Some(owner_id) = local_id(&owner) else {
                break;
            };
            if let Some(existing_root) = &root
                && local_id(existing_root) != Some(owner_id)
            {
                break;
            }

            root.get_or_insert_with(|| owner.clone());
            statement_count += 1;
            Self::expand_write_value(path, value, &mut writes, constructors, lookup, context, 0);
        }

        if root.is_none() || statement_count < 2 {
            None
        } else {
            Some((root.unwrap(), statement_count, writes))
        }
    }

    fn try_field_write(
        statement: &SemanticStatement,
    ) -> Option<(Arc<SemanticExpression>, Path, Arc<SemanticExpression>)> {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Field { .. })
            && let Some((field_owner, field_path)) = Self::field_path(target)
        {
            return Some((field_owner, field_path, value.clone()));
        }

        if let SemanticStatementKind::Expression { value } = &statement.kind
            && let SemanticExpressionKind::Call {
                inlined_accessor,
                inlined_field: Some(setter_field),
                receiver: Some(receiver),
                arguments,
                ..
            } = &value.kind
            && *inlined_accessor == InlinedAccessorKind::Setter
            && arguments.len() == 1
        {
            let setter_value = Arc::new(arguments[0].clone());
            if let Some((nested_owner, mut nested_path)) = Self::field_path(receiver) {
                nested_path.push(setter_field.name.clone());
                return Some((nested_owner, nested_path, setter_value));
            }

            return Some((
                receiver.clone(),
                vec![setter_field.name.clone()],
                setter_value,
            ));
        }

        None
    }

    fn expand_write_value(
        path: Path,
        value: Arc<SemanticExpression>,
        writes: &mut Vec<WriteEntry>,
        constructors: Option<&dyn ITrivialConstructorLookup>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        depth: i32,
    ) {
        if depth < 2
            && let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } = &value.kind
            && matches!(&value.ty, TypeConstraint::ManagedValue { .. })
            && !arguments.is_empty()
            && members.is_empty()
            && let Some(ctor_fields) = constructors
                .and_then(|c| c.trivial_constructor_fields(object_type, arguments.len() as i32))
            && !ctor_fields.is_empty()
            && ctor_fields.len() == arguments.len()
        {
            for (i, arg) in arguments.iter().enumerate() {
                let mut next_path = path.clone();
                next_path.push(ctor_fields[i].name.clone());
                Self::expand_write_value(
                    next_path,
                    Arc::new(arg.clone()),
                    writes,
                    constructors,
                    lookup,
                    context,
                    depth + 1,
                );
            }
            return;
        }

        writes.push((path, value));
    }

    /// 字段访问链：最里面的接收者和由外到内排好的字段名。被收成取值器的读（`s.GetValueOrDefault()`）按它读的字段算。
    fn field_path(expression: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, Path)> {
        let mut names: Path = Vec::new();
        let mut current = expression.clone();
        for _depth in 0..=MAXIMUM_DEPTH {
            match &current.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } => {
                    names.push(key.name.clone());
                    current = receiver.clone();
                    continue;
                }
                SemanticExpressionKind::Call {
                    inlined_accessor,
                    inlined_field: Some(field),
                    receiver: Some(owner),
                    arguments,
                    ..
                } if *inlined_accessor == InlinedAccessorKind::Getter && arguments.is_empty() => {
                    names.push(field.name.clone());
                    current = owner.clone();
                    continue;
                }
                _ => {}
            }
            break;
        }

        if names.is_empty() {
            return None;
        }
        names.reverse();
        Some((current, names))
    }

    /// 寄存器对里的一条 lane（`load.compound_part(v, k)`，lane 宽取它自己的整数宽度）正好是 v 的类型在 [k·宽, (k+1)·宽) 上的一个同宽字段：
    /// 按那个字段读（Nullable<double> 在 x0:x1 里，lane 1 就是 value）。字节对不上一个字段就不认。
    fn lane_path(
        expression: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, Path)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() < 2 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &arguments[0].ty else {
            return None;
        };
        if !matches!(&expression.ty, TypeConstraint::Integer { width: 64, .. }) {
            return None;
        }
        let index = SemanticConstants::try_int64(&arguments[1])?;
        if !(0..=1).contains(&index) {
            return None;
        }
        let fields = lookup.value_type_instance_fields(owner, Some(context))?;
        if fields.is_empty() {
            return None;
        }
        let want_offset = (index * 8) as i32;
        let field = fields.iter().find(|f| f.offset == want_offset)?;
        if fields.iter().filter(|f| f.offset == field.offset).count() != 1 {
            return None;
        }
        if Self::field_width(&field.ty, lookup, context) != Some(8) {
            return None;
        }
        Some((Arc::new(arguments[0].clone()), vec![field.key.name.clone()]))
    }

    /// 这几条访问路径正好盖住这个值类型的全部字段、互不重叠：每个字段要么整颗写（路径到它为止），要么它是结构体、子字段被这几条路径同样盖满。
    /// 量不到布局（字段表不全、枚举）不算。
    fn covers(
        type_key: &TypeKey,
        paths: &[Path],
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        depth: i32,
    ) -> bool {
        if depth > MAXIMUM_DEPTH || paths.is_empty() || paths.iter().any(|p| p.is_empty()) {
            return false;
        }
        let Some(fields) = lookup.value_type_instance_fields(type_key, Some(context)) else {
            return false;
        };
        if fields.is_empty()
            || fields.iter().any(|f| f.key.name.as_ref() == "value__")
            || paths
                .iter()
                .any(|p| !fields.iter().any(|f| f.key.name == p[0]))
        {
            return false;
        }

        // 显式布局的联合：叠在别的字段上的成员（Decimal 的 ulomidLE 叠在 lo、mid 上）没人写不要紧，它的字节都被写到的字段盖住就行。
        let mut covered_bytes: Vec<(i64, i64)> = Vec::new();
        let mut unwritten: Vec<ValueTypeField> = Vec::new();
        for field in fields.iter() {
            let group: Vec<&Path> = paths.iter().filter(|p| p[0] == field.key.name).collect();
            if group.is_empty() {
                unwritten.push(field.clone());
                continue;
            }

            let single_whole = group.len() == 1 && group[0].len() == 1;
            let nested = match &field.ty {
                TypeConstraint::ManagedValue { ty: n, .. } => Some(n.clone()),
                _ => None,
            };
            if !single_whole
                && (group.iter().any(|p| p.len() == 1)
                    || nested.is_none()
                    || IndirectResultAbi::is_primitive(&field.ty)
                    || !Self::covers(
                        nested.as_ref().unwrap(),
                        &group.iter().map(|p| p[1..].to_vec()).collect::<Vec<_>>(),
                        lookup,
                        context,
                        depth + 1,
                    ))
            {
                return false;
            }

            let Some(width) = Self::field_width(&field.ty, lookup, context) else {
                return false;
            };
            covered_bytes.push((field.offset as i64, field.offset as i64 + width as i64));
        }

        unwritten.iter().all(|field| {
            let Some(width) = Self::field_width(&field.ty, lookup, context) else {
                return false;
            };
            (field.offset..field.offset + width).all(|at| {
                covered_bytes
                    .iter()
                    .any(|(start, end)| *start <= (at as i64) && (at as i64) < *end)
            })
        })
    }

    fn field_width(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty {
            lookup.unboxed_instance_size(key, Some(context))
        } else {
            FrameSlotPromotion::width(ty)
        }
    }

    /// 每个叶子写的值回到一个 φ 局部（直接是分量 φ，或经字段/内联取值器读自一个承载整颗结构体的 φ，允许同个结构体 φ 被本串的多个叶子共享）；
    /// 这些 φ 局部在同几块里各赋值一次，每块里的值要么全是 0，要么是同一颗稳定源值（单赋值局部或未被重赋值的形参）上的这条叶子路径。
    fn plan(
        type_key: &TypeKey,
        writes: &[WriteEntry],
        definitions: &HashMap<i32, Vec<Definition>>,
        uses: &HashMap<i32, i32>,
        claimed: &mut HashSet<i32>,
        assigned_parameters: &HashSet<i32>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Vec<(i32, i32, Option<Arc<SemanticExpression>>)>> {
        let mut bindings: Vec<(i32, Path)> = Vec::with_capacity(writes.len());
        let mut phi_uses_in_run: HashMap<i32, i32> = HashMap::new();
        for (_, value) in writes {
            if let Some(direct_phi) = Self::phi(value, definitions, uses, false)
                && !claimed.contains(&direct_phi)
            {
                bindings.push((direct_phi, Vec::new()));
                *phi_uses_in_run.entry(direct_phi).or_insert(0) += 1;
                continue;
            }

            if let Some((owner_expr, suffix_path)) = Self::field_path(value)
                && let Some(carrier_phi) = Self::phi(&owner_expr, definitions, uses, true)
                && !claimed.contains(&carrier_phi)
            {
                bindings.push((carrier_phi, suffix_path));
                *phi_uses_in_run.entry(carrier_phi).or_insert(0) += 1;
                continue;
            }

            return None;
        }

        // 每个非共享分量 φ 不能同时给两个不同字段用；共享的结构体承载 φ 必须所有使用都在当前这串重组里（或者至少能被安全替换）。
        let mut distinct_phis: Vec<i32> = Vec::new();
        for (phi_id, _) in &bindings {
            if !distinct_phis.contains(phi_id) {
                distinct_phis.push(*phi_id);
            }
        }
        for (phi_id, suffix) in &bindings {
            if suffix.is_empty() && phi_uses_in_run.get(phi_id).copied().unwrap_or(0) != 1 {
                return None;
            }
        }

        let arms: Vec<i32> = definitions[&distinct_phis[0]].iter().map(|d| d.0).collect();
        let mut arms_distinct: Vec<i32> = arms.clone();
        arms_distinct.sort_unstable();
        arms_distinct.dedup();
        if arms_distinct.len() != arms.len() {
            return None;
        }
        let mut sorted_arms = arms.clone();
        sorted_arms.sort_unstable();
        for phi in &distinct_phis {
            let mut blocks: Vec<i32> = definitions[phi].iter().map(|d| d.0).collect();
            blocks.sort_unstable();
            if blocks != sorted_arms {
                return None;
            }
        }

        let mut plan: Vec<(i32, i32, Option<Arc<SemanticExpression>>)> = Vec::new();
        for arm in &arms {
            let mut source: Option<Arc<SemanticExpression>> = None;
            let mut zero = 0usize;
            let mut first = i32::MAX;
            for (index, write) in writes.iter().enumerate() {
                let (phi_id, suffix_path) = &bindings[index];
                let definition = definitions[phi_id].iter().find(|d| &d.0 == arm).unwrap();
                first = first.min(definition.1);
                let value = Self::through(&definition.2, definitions, uses);
                if Self::is_zero(&value) {
                    zero += 1;
                    continue;
                }

                let (owner, path): (Arc<SemanticExpression>, Path) = if suffix_path.is_empty() {
                    let Some(found) = Self::field_path(&value)
                        .or_else(|| Self::lane_path(&value, lookup, context))
                    else {
                        return None;
                    };
                    found
                } else if let Some((inner_owner, inner_path)) = Self::field_path(&value) {
                    let mut combined = inner_path;
                    combined.extend(suffix_path.iter().cloned());
                    (inner_owner, combined)
                } else {
                    (value.clone(), suffix_path.clone())
                };

                if Self::sole_field_trimmed(type_key, &path, lookup, context)
                    != Self::sole_field_trimmed(type_key, &write.0, lookup, context)
                    || !Self::is_stable(&owner, definitions, assigned_parameters)
                    || source
                        .as_ref()
                        .is_some_and(|src| !SemanticDefinitions::structurally_equal(&owner, src))
                {
                    return None;
                }

                source = Some(owner);
            }

            if zero != 0 && zero != writes.len() {
                return None;
            }

            plan.push((
                *arm,
                first,
                if zero == writes.len() { None } else { source },
            ));
        }

        // 至少一路是那颗值本身：全 0 的几路合不成「哪一颗值」。
        if plan.iter().all(|item| item.2.is_none()) {
            return None;
        }

        claimed.extend(distinct_phis.iter().copied());
        Some(plan)
    }

    /// 两寄存器打包的 Nullable：`cselect(truncate x1, new T?(truncate x2), default)`（9–16 字节的 Nullable 按 AAPCS64 走 x0:x1，
    /// 低寄存器最低字节是 hasValue、高寄存器整格是 value，见 IntegerAggregateArgumentPacking）。
    /// 给出 hasValue、value 两个分量（窄化去掉：两臂写进寄存器的就是那个字段的值）。
    fn packed_nullable(
        node: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
        else {
            return None;
        };
        if name.as_ref() != "cselect" || arguments.len() != 3 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: nullable, .. } = &node.ty else {
            return None;
        };
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments: created_args,
            members,
            ..
        } = &arguments[1].kind
        else {
            return None;
        };
        if created_args.len() != 1 || !members.is_empty() {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: default_name,
            arguments: default_args,
            ..
        } = &arguments[2].kind
        else {
            return None;
        };
        if default_name.as_ref() != "Default" || !default_args.is_empty() {
            return None;
        }
        if !TypeKey::same_definition(object_type, nullable) {
            return None;
        }
        Some((
            Self::narrowed(Arc::new(arguments[0].clone())),
            Self::narrowed(Arc::new(created_args[0].clone())),
        ))
    }

    /// 打包的两格本来就是同一颗 Nullable 局部 W 的两格：hasValue 那格是 `W.hasValue`，值那格是一个汇合局部，它的每处赋值要么是 `W` 的值字段
    /// （`W.GetValueOrDefault().Ticks`，独占整颗的唯一字段可以多读一层），要么是 0、且同一块里在它之前 W 被赋成 default。
    /// W 自己的每处赋值都与值那格的某处赋值同块、在它之前（之后到汇合不再改 W）。
    fn carried_whole(
        has_value: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &HashMap<i32, Vec<Definition>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let (whole, path) = Self::field_path(has_value)?;
        let TypeConstraint::ManagedValue { ty: nullable, .. } = &whole.ty else {
            return None;
        };
        if path.len() != 1 || path[0].as_ref() != NULLABLE_HAS_VALUE {
            return None;
        }
        let whole_id = local_id(&whole)?;
        let carrier_id = local_id(value)?;
        let whole_definitions = definitions.get(&whole_id)?;
        let carrier_definitions = definitions.get(&carrier_id)?;
        if whole_definitions.len() != carrier_definitions.len() {
            return None;
        }
        let nullable = nullable.clone();

        for (block, index, assigned) in carrier_definitions {
            // W 在这一块里、这次赋值之前的最后一处赋值；块里这次赋值之后不能再改 W。
            let before = whole_definitions
                .iter()
                .filter(|d| &d.0 == block && &d.1 < index)
                .max_by_key(|d| d.1);
            if before.is_none()
                || whole_definitions
                    .iter()
                    .any(|d| &d.0 == block && &d.1 > index)
            {
                return None;
            }
            let before = before.unwrap();

            if SemanticConstants::try_int64(assigned) == Some(0) {
                if !Self::is_zero(&before.2) {
                    return None;
                }
                continue;
            }

            let Some((owner_expr, assigned_path)) = Self::field_path(assigned) else {
                return None;
            };
            if local_id(&owner_expr) != Some(whole_id)
                || assigned_path.is_empty()
                || assigned_path[0].as_ref() != NULLABLE_VALUE
                || Self::sole_field_trimmed(&nullable, &assigned_path, lookup, context)
                    != path_of(&[NULLABLE_VALUE])
            {
                return None;
            }
        }

        Some(whole)
    }

    fn narrowed(value: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
            && operator.as_ref() == "truncate"
        {
            operand.clone()
        } else {
            value
        }
    }

    /// 去掉路径末尾「独占整颗值的唯一字段」那几步：TimeSpan 只有 _ticks、DateTime 只有 _dateData，
    /// 它们的字节就是整颗值的字节，`value._ticks` 与 `value` 是同一段。
    fn sole_field_trimmed(
        root: &TypeKey,
        path: &[Arc<str>],
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Path {
        let mut owners: Vec<Option<TypeKey>> = vec![Some(root.clone())];
        let mut current: Option<TypeKey> = Some(root.clone());
        for name in path {
            current = match &current {
                Some(owner) => lookup
                    .value_type_instance_fields(owner, Some(context))
                    .filter(|fields| !fields.is_empty())
                    .and_then(|fields| fields.iter().find(|f| &f.key.name == name).cloned())
                    .and_then(|field| match &field.ty {
                        TypeConstraint::ManagedValue { ty: next, .. } => Some(next.clone()),
                        _ => None,
                    }),
                None => None,
            };
            owners.push(current.clone());
        }

        let mut length = path.len();
        while length > 1 && owners[length - 1].is_some() && {
            let parent = owners[length - 1].as_ref().unwrap();
            lookup
                .value_type_instance_fields(parent, Some(context))
                .is_some_and(|fields| {
                    fields.len() == 1
                        && fields[0].offset == 0
                        && fields[0].key.name == path[length - 1]
                        && Self::field_width(&fields[0].ty, lookup, context).is_some_and(|width| {
                            lookup.unboxed_instance_size(parent, Some(context)) == Some(width)
                        })
                })
        } {
            length -= 1;
        }

        path[..length].to_vec()
    }

    /// 经只赋值一次的局部拷贝往回走，到在好几块里各赋值一次的那个 φ 局部。
    fn phi(
        value: &Arc<SemanticExpression>,
        definitions: &HashMap<i32, Vec<Definition>>,
        uses: &HashMap<i32, i32>,
        allow_multi_use: bool,
    ) -> Option<i32> {
        let mut current = value.clone();
        for _depth in 0..=MAXIMUM_DEPTH {
            let id = local_id(&current)?;
            let assigned = definitions.get(&id)?;
            if assigned.len() > 1 {
                if !allow_multi_use && uses.get(&id).copied().unwrap_or(0) != 1 {
                    return None;
                }
                return Some(id);
            }
            if uses.get(&id).copied().unwrap_or(0) != 1 {
                return None;
            }
            current = assigned[0].2.clone();
        }
        None
    }

    /// φ 局部在一块里赋的值：经只赋值一次、只用一次的局部往回看穿（分量先读进一个局部再抄进 φ）。
    fn through(
        value: &Arc<SemanticExpression>,
        definitions: &HashMap<i32, Vec<Definition>>,
        uses: &HashMap<i32, i32>,
    ) -> Arc<SemanticExpression> {
        let mut current = value.clone();
        for _depth in 0..=MAXIMUM_DEPTH {
            let Some(id) = local_id(&current) else {
                break;
            };
            if uses.get(&id).copied().unwrap_or(0) != 1 {
                break;
            }
            let Some(assigned) = definitions.get(&id) else {
                break;
            };
            if assigned.len() != 1 {
                break;
            }
            current = assigned[0].2.clone();
        }
        current
    }

    /// 那颗值在补的那句整值赋值处还是读叶子时的值：只赋值一次的局部，或方法体内未被重赋值的形参。
    fn is_stable(
        owner: &Arc<SemanticExpression>,
        definitions: &HashMap<i32, Vec<Definition>>,
        assigned_parameters: &HashSet<i32>,
    ) -> bool {
        (matches!(&owner.kind, SemanticExpressionKind::Local { id, .. }
            if definitions.get(id).is_some_and(|assigned| assigned.len() == 1)))
            || (matches!(&owner.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0)
                && match &owner.kind {
                    SemanticExpressionKind::Parameter { index, .. } => {
                        !assigned_parameters.contains(index)
                    }
                    _ => false,
                })
    }

    fn is_zero(value: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(value) == Some(0)
            || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Default" && arguments.is_empty())
    }
}
