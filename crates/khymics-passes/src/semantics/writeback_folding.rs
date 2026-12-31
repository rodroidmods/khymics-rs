//! Port of `Khymics.Decompiler/Semantics/WritebackFolding.cs`.
//! NOTE(port): `PairFields` 的 CFG 可达性剪枝与 `WrapSingleFieldStructReturn`
//! 未移植（见文件尾注）；`TryRecoverFieldStore` 的字段写恢复仅保留主干
//! （配对到字段且类型为托管引用时把屏障恢复成字段写）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::array_empty_folding::ArrayEmptyFolding;
use super::collection_add_folding::CollectionAddFolding;
use super::collection_count_folding::CollectionCountFolding;
use super::definition_coverage::DefinitionCoverage;
use super::semantic_cfg::SemanticCfg;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub const ADDRESS_WRITEBACK: &str = "arm64.address_writeback";
pub const STORE_WRITEBACK: &str = "arm64.store_writeback";

pub struct WritebackFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 折掉字段写入后的 GC 写屏障，并把 writeback 地址上的再读收成字段。
pub struct WritebackFolding;

impl WritebackFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        apply_result(method, lookup).method
    }
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

fn try_constant(expression: &SemanticExpression) -> Option<i64> {
    SemanticConstants::try_int64(expression)
}

fn is_one(expression: &Arc<SemanticExpression>) -> bool {
    try_constant(expression) == Some(1)
}

fn offsets() -> (i64, i64, i64) {
    (
        CollectionAddFolding::LIST_ITEMS_OFFSET,
        CollectionCountFolding::LIST_SIZE_OFFSET,
        CollectionCountFolding::LIST_VERSION_OFFSET,
    )
}

fn is_known_instance_offset_from_displacement(offset: i64) -> bool {
    let (items, size, version) = offsets();
    offset == items || offset == size || offset == version
}

/// C# `TryKnownInstanceOffset(FieldKey, out long)`。
pub fn try_known_instance_offset(field: &FieldKey) -> Option<i64> {
    if !is_known_list_or_stack_type(&field.declaring_type) {
        return None;
    }
    let (items, size, version) = offsets();
    match field.name.as_ref() {
        "_items" | "_array" => Some(items),
        "_size" | "_count" => Some(size),
        "_version" => Some(version),
        _ => None,
    }
}

fn is_known_list_or_stack_type(declaring: &TypeKey) -> bool {
    (declaring.namespace.as_ref() == "System.Collections.Generic" || declaring.namespace.is_empty())
        && matches!(
            declaring.name.as_ref(),
            "List" | "List`1" | "Stack" | "Stack`1"
        )
}

pub fn is_writeback(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if matches!(name.as_ref(), ADDRESS_WRITEBACK | STORE_WRITEBACK))
}

/// C# `TryPeelFieldAddress`：`address_writeback(obj.field, d)` / `ptr.add(obj.field, d)`
/// → `(owner, fieldOff + d)`。返回 `Option<(owner, offset)>`。
pub fn try_peel_field_address(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let current = SemanticDefinitions::deref(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return None;
    };
    if !matches!(
        name.as_ref(),
        ADDRESS_WRITEBACK | STORE_WRITEBACK | "ptr.add" | "arm64.add"
    ) || arguments.len() < 2
    {
        return None;
    }
    let mut offset = try_constant(&arguments[1])?;
    let (owner, field_offset) =
        try_collection_field_base(&Arc::new(arguments[0].clone()), definitions)?;
    offset += field_offset;
    is_known_instance_offset_from_displacement(offset).then_some((owner, offset))
}

fn try_collection_field_base(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<(Arc<SemanticExpression>, i64)> {
    if let Some(field) = try_known_collection_field(expression, definitions) {
        let owner = match &field.kind {
            SemanticExpressionKind::Field {
                receiver: Some(r), ..
            } => r.clone(),
            _ => return None,
        };
        let off = match &field.kind {
            SemanticExpressionKind::Field { key, .. } => try_known_instance_offset(key)?,
            _ => return None,
        };
        return Some((owner, off));
    }
    let bound = peel_collection_increment(
        &SemanticDefinitions::deref(expression, definitions),
        definitions,
    );
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &bound.kind
        && matches!(
            name.as_ref(),
            "ptr.add" | "arm64.add" | ADDRESS_WRITEBACK | STORE_WRITEBACK
        )
        && arguments.len() >= 2
        && let Some(offset) = try_constant(&arguments[1])
        && is_known_instance_offset_from_displacement(offset)
    {
        let owner = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        if is_local_or_param_or_field(&owner) {
            return Some((owner, offset));
        }
        return None;
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &bound.kind
        && matches!(operator.as_ref(), "+" | "add")
    {
        if let Some(offset) = try_constant(right)
            && is_known_instance_offset_from_displacement(offset)
        {
            let owner = SemanticDefinitions::deref(left, definitions);
            if is_local_or_param_or_field(&owner) {
                return Some((owner, offset));
            }
            return None;
        }
        if let Some(offset) = try_constant(left)
            && is_known_instance_offset_from_displacement(offset)
        {
            let owner = SemanticDefinitions::deref(right, definitions);
            if is_local_or_param_or_field(&owner) {
                return Some((owner, offset));
            }
        }
    }
    None
}

fn is_local_or_param_or_field(expression: &Arc<SemanticExpression>) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
    )
}

/// C# `TryKnownCollectionField`：返回那颗字段表达式（本身）。
pub fn try_known_collection_field(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<Arc<SemanticExpression>> {
    let bound = peel_collection_increment(
        &SemanticDefinitions::deref(expression, definitions),
        definitions,
    );
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(_),
        is_static: false,
        ..
    } = &bound.kind
        && try_known_instance_offset(key).is_some()
    {
        return Some(bound);
    }
    None
}

/// C# `TryKnownCollectionFieldAt(owner, offset, evidence, out field)`：
/// 在已知实例偏移处按布局造一颗 List/Stack 字段表达式。
pub fn try_known_collection_field_at(
    owner: &Arc<SemanticExpression>,
    offset: i64,
    evidence: &EvidenceSet,
) -> Option<Arc<SemanticExpression>> {
    let (name, declaring) = try_known_field_name(owner, offset)?;
    let field_type = collection_field_type(&name, owner, evidence);
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key: FieldKey::new(declaring, name),
            receiver: Some(owner.clone()),
            is_static: false,
        },
        field_type,
        evidence.clone(),
    )))
}

/// C# `TryKnownFieldName`（WritebackFolding.cs 1808–1827 行）。
fn try_known_field_name(
    owner: &Arc<SemanticExpression>,
    offset: i64,
) -> Option<(String, TypeKey)> {
    let declaring = collection_declaring_type(owner);
    let (items, size, version) = offsets();
    let name = if offset == items {
        if declaring.name.starts_with("Stack") {
            "_array"
        } else {
            "_items"
        }
    } else if offset == size {
        "_size"
    } else if offset == version {
        "_version"
    } else {
        ""
    };
    if name.is_empty() {
        return None;
    }
    let accepted = declaring.name.starts_with("List`")
        || declaring.name.starts_with("Stack")
        || khymics_core::model::WellKnownBclMembers::has_inlined_count_at_list_size_offset(
            &declaring,
        );
    accepted.then(|| (name.to_string(), declaring))
}

/// C# `CollectionDeclaringType`（1829–1853 行）。
fn collection_declaring_type(owner: &Arc<SemanticExpression>) -> TypeKey {
    if let TypeConstraint::ManagedReference { ty: Some(typed), .. } = &owner.ty
        && khymics_core::model::WellKnownBclMembers::has_inlined_count_at_list_size_offset(typed)
    {
        return typed.clone();
    }
    if let SemanticExpressionKind::Field { key, .. } = &owner.kind {
        if let TypeConstraint::ManagedReference {
            ty: Some(field_type),
            ..
        } = &owner.ty
            && khymics_core::model::WellKnownBclMembers::has_inlined_count_at_list_size_offset(
                field_type,
            )
        {
            return field_type.clone();
        }
        if khymics_core::model::WellKnownBclMembers::has_inlined_count_at_list_size_offset(
            &key.declaring_type,
        ) || key.declaring_type.name.starts_with("List`")
        {
            return key.declaring_type.clone();
        }
    }
    TypeKey::new("mscorlib.dll", "System.Collections.Generic", "List`1")
}

/// C# `CollectionFieldType`（1855–1861 行）。
fn collection_field_type(
    name: &str,
    owner: &Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> TypeConstraint {
    if name == "_items" || name == "_array" {
        owner.ty.clone()
    } else {
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }
}

fn peel_collection_increment(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return expression.clone();
    };
    if !matches!(operator.as_ref(), "+" | "add") {
        return expression.clone();
    }
    let inner = if is_one(left) {
        right.clone()
    } else if is_one(right) {
        left.clone()
    } else {
        return expression.clone();
    };
    let derefed = SemanticDefinitions::deref(&inner, definitions);
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(_),
        is_static: false,
        ..
    } = &derefed.kind
        && try_known_instance_offset(key).is_some()
    {
        return derefed;
    }
    expression.clone()
}

/// C# `RememberFieldAddresses`（internal，F1/F7 依赖）：
/// Collect 会丢掉多次赋值的局部；同一寄存器先写 `1 + list._version` 再写
/// `list._version` 仍是那颗字段，writeback 若总能剥成同一颗字段地址，也补回定义。
pub fn remember_field_addresses(method: &SemanticMethod, definitions: &mut Definitions) {
    // C# 的 snapshot 是同一字典的只读别名（活视图）：accept 谓词看得到刚补回的定义。
    loop {
        let mut changed = false;
        changed |= remember_stable_assigns(method, definitions, &|value, defs| {
            try_known_collection_field(value, defs).is_some()
        });
        changed |= remember_stable_assigns(method, definitions, &|value, defs| {
            try_peel_field_address(value, defs).is_some()
        });
        if !changed {
            break;
        }
    }
}

fn remember_stable_assigns(
    method: &SemanticMethod,
    definitions: &mut Definitions,
    accept: &dyn Fn(&Arc<SemanticExpression>, &Definitions) -> bool,
) -> bool {
    let mut found: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && accept(value, definitions)
            {
                found.entry(*id).or_default().push(value.clone());
            }
        }
    }
    let mut added = false;
    for (id, values) in found {
        if definitions.contains_key(&id) {
            continue;
        }
        if let Some(representative) = try_stable_representative(&values, definitions) {
            definitions.insert(id, representative);
            added = true;
        }
    }
    added
}

fn try_stable_representative(
    values: &[Arc<SemanticExpression>],
    definitions: &Definitions,
) -> Option<Arc<SemanticExpression>> {
    let mut found: Option<Arc<SemanticExpression>> = None;
    for value in values {
        let mut current = value.clone();
        if let Some(field) = try_known_collection_field(value, definitions) {
            current = field;
        } else if try_peel_field_address(value, definitions).is_some() {
            current = value.clone();
        }
        match &found {
            None => found = Some(current),
            Some(existing) => {
                if !SemanticDefinitions::structurally_equal(existing, &current) {
                    return None;
                }
            }
        }
    }
    found
}

/// C# `RebaseAccesses`（internal）：前变址访存留下的基址只是原基址加常数，
/// 经它的读写直接写成原基址的位移。
pub fn rebase_accesses(method: SemanticMethod) -> SemanticMethod {
    let mut assigned: Vec<SemanticStatement> = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if matches!(statement.kind, SemanticStatementKind::Assign { .. }) {
                assigned.push(statement.clone());
            }
        }
    }
    let uncovered = DefinitionCoverage::uncovered(&method);
    let by_ref = SemanticDefinitions::by_ref_arguments(&method, None);
    let mut excluded: HashSet<i32> = uncovered;
    excluded.extend(by_ref.iter().copied());
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            excluded.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Lambda { body, .. } if !body.is_empty() => {
                        for stmt in body.iter() {
                            for loc in SemanticExpressionWalk::all_statement(stmt) {
                                if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                                    excluded.insert(*id);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut counts: IndexMap<i32, i32> = IndexMap::new();
    for statement in &assigned {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            *counts.entry(*id).or_insert(0) += 1;
        }
    }
    let mut rebased: IndexMap<i32, (Arc<SemanticExpression>, i64)> = IndexMap::new();
    for statement in &assigned {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            continue;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            continue;
        };
        if !matches!(name.as_ref(), ADDRESS_WRITEBACK | STORE_WRITEBACK)
            || arguments.len() < 2
            || counts.get(target_id).copied().unwrap_or(0) != 1
            || excluded.contains(target_id)
        {
            continue;
        }
        let Some(distance) = try_constant(&arguments[1]) else {
            continue;
        };
        let written = Arc::new(arguments[0].clone());
        if !matches!(
            written.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
        ) || ManagedArrayType::is_array(&written.ty)
        {
            continue;
        }
        let stable = matches!(written.kind, SemanticExpressionKind::Parameter { .. })
            || matches!(&written.kind, SemanticExpressionKind::Local { id: source, .. }
                if counts.get(source).copied().unwrap_or(0) == 1 && !excluded.contains(source));
        if stable {
            rebased.insert(*target_id, (written, distance));
        }
    }
    if rebased.is_empty() {
        return method;
    }
    let int_ty = |evidence: &EvidenceSet| TypeConstraint::Integer {
        width: 64,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    };
    let mut changed = false;
    let mut blocks: Vec<SemanticBlock> = Vec::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        for statement in block.statements.iter() {
            // store.unknown / store.compound with rebased destination.
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } = &statement.kind
                && matches!(name.as_ref(), "store.unknown" | "store.compound")
                && arguments.len() >= 2
            {
                let has_offset =
                    arguments.len() >= 3 && try_constant(arguments.last().expect("last")).is_some();
                let at = if has_offset {
                    arguments.len() - 2
                } else {
                    arguments.len() - 1
                };
                if let SemanticExpressionKind::Local { id, .. } = &arguments[at].kind
                    && let Some((base, step)) = rebased.get(id)
                {
                    let displacement = if has_offset {
                        try_constant(arguments.last().expect("last")).unwrap_or(0)
                    } else {
                        0
                    };
                    let total = step + displacement;
                    let mut new_args: Vec<SemanticExpression> =
                        arguments[..at].iter().cloned().collect();
                    new_args.push((**base).clone());
                    new_args.push(SemanticExpression::constant(
                        ConstValue::I64(total),
                        int_ty(&statement.evidence),
                        statement.evidence.clone(),
                    ));
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: Arc::from(new_args),
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    continue;
                }
            }
            let next = SemanticExpressionMap::map_statement(statement, &|expression: Arc<
                SemanticExpression,
            >| {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    return expression;
                };
                if !matches!(name.as_ref(), "load.unknown" | "load.compound")
                    || arguments.is_empty()
                    || arguments.len() > 2
                {
                    return expression;
                }
                let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
                    return expression;
                };
                let Some((base, step)) = rebased.get(id) else {
                    return expression;
                };
                let displacement = if arguments.len() == 2 {
                    match try_constant(&arguments[1]) {
                        Some(d) => d,
                        None => return expression,
                    }
                } else {
                    0
                };
                let mut e = (*expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut e.kind
                {
                    *args = Arc::from(vec![
                        (**base).clone(),
                        SemanticExpression::constant(
                            ConstValue::I64(step + displacement),
                            int_ty(&expression.evidence),
                            expression.evidence.clone(),
                        ),
                    ]);
                }
                Arc::new(e)
            });
            if next != *statement {
                changed = true;
            }
            statements.push(next);
        }
        blocks.push(SemanticBlock::with_exception_successors(
            block.id,
            statements,
            block.exception_successors.clone(),
        ));
    }
    if changed {
        AccessPathFolding::with_blocks(&method, blocks)
    } else {
        method
    }
}

// ---- Apply core ----

#[derive(Clone, Debug)]
struct Writeback {
    receiver_id: String,
    offset: i64,
    local_id: Option<i32>,
    is_store: bool,
    conflicting_receiver: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct WritebackKey {
    receiver_id: String,
    offset: i64,
    local_id: Option<i32>,
}

#[derive(Clone)]
struct FieldSite {
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    receiver_id: String,
    position: i32,
    is_store: bool,
    store_value: Option<Arc<SemanticExpression>>,
    offset: Option<i64>,
}

/// 顺着定义链借用查找局部最终指向的表达式（不克隆表达式）。
fn deref_borrowed<'a>(
    expression: &'a SemanticExpression,
    definitions: &'a Definitions,
) -> &'a SemanticExpression {
    let mut current = expression;
    let mut visited: HashSet<i32> = HashSet::new();
    while let SemanticExpressionKind::Local { id, .. } = &current.kind {
        if !visited.insert(*id) {
            break;
        }
        let Some(definition) = definitions.get(id) else {
            break;
        };
        current = definition.as_ref();
    }
    current
}

fn receiver_id(expression: &SemanticExpression, definitions: &Definitions) -> Option<String> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(format!("l{id}")),
        SemanticExpressionKind::Parameter { index, .. } => Some(format!("p{index}")),
        _ => {
            let derefed = deref_borrowed(expression, definitions);
            match &derefed.kind {
                SemanticExpressionKind::Parameter { index, .. } => Some(format!("p{index}")),
                SemanticExpressionKind::Local { id, .. } => Some(format!("l{id}")),
                _ => None,
            }
        }
    }
}

/// C# `TryWritebackDirect`（WritebackFolding.cs 2075–2104 行）。
fn try_writeback_direct(
    expression: &SemanticExpression,
    definitions: &Definitions,
    local_id: Option<i32>,
) -> Option<Writeback> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), ADDRESS_WRITEBACK | STORE_WRITEBACK) || arguments.len() < 2 {
        return None;
    }
    let offset = try_constant(&arguments[1])?;
    let receiver_id =
        receiver_id(&arguments[0], definitions).unwrap_or_else(|| match &arguments[0].kind {
            SemanticExpressionKind::Local { id, .. } => format!("l{id}"),
            _ => "unknown".to_string(),
        });
    Some(Writeback {
        receiver_id,
        offset,
        local_id,
        is_store: name.as_ref() == STORE_WRITEBACK,
        conflicting_receiver: false,
    })
}

/// C# `TryWriteback`（2050–2073 行）。
fn try_writeback(
    expression: &SemanticExpression,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
) -> Option<Writeback> {
    let derefed = deref_borrowed(expression, definitions);
    let local_id = match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    };
    if let Some(direct) = try_writeback_direct(derefed, definitions, local_id) {
        return Some(direct);
    }
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && let Some(wb) = writeback_locals.get(id)
    {
        return Some(wb.clone());
    }
    None
}
fn is_metadata_usage(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
    let derefed = SemanticDefinitions::deref(expression, definitions);
    matches!(&derefed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref().starts_with("metadata.") || name.as_ref().starts_with("got."))
}

fn is_default_intrinsic(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
}

/// C# `IsZeroLike`（1295–1299 行）。
fn is_zero_like(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => name.as_ref() == "Default" && arguments.is_empty(),
        SemanticExpressionKind::Constant { value, .. } => match value {
            ConstValue::Null | ConstValue::Bool(false) => true,
            ConstValue::I8(v) => *v == 0,
            ConstValue::I16(v) => *v == 0,
            ConstValue::I32(v) => *v == 0,
            ConstValue::I64(v) => *v == 0,
            ConstValue::U8(v) => *v == 0,
            ConstValue::U16(v) => *v == 0,
            ConstValue::U32(v) => *v == 0,
            ConstValue::U64(v) => *v == 0,
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            _ => false,
        },
        _ => false,
    }
}

/// C# `WritebackLocals`（1978–2048 行）：Goto 方法里同一个局部先被 Unknown 占位、
/// 再被 writeback 赋值时仍认它是写屏障的目的地址；多分支不同接收者记冲突。
fn writeback_locals(
    method: &SemanticMethod,
    definitions: &Definitions,
) -> IndexMap<i32, Writeback> {
    let mut values: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                values.entry(*id).or_default().push(value.clone());
            }
        }
    }
    let mut result: IndexMap<i32, Writeback> = IndexMap::new();
    for (id, assigned) in values {
        let mut found: Option<Writeback> = None;
        let mut conflict = false;
        let mut conflicting_receiver = false;
        for value in &assigned {
            if matches!(value.kind, SemanticExpressionKind::Unknown { .. })
                || is_default_intrinsic(value)
                || is_zero_like(value)
            {
                continue;
            }
            let derefed = SemanticDefinitions::deref(value, definitions);
            let Some(wb) = try_writeback_direct(&derefed, definitions, Some(id)) else {
                conflict = true;
                break;
            };
            if let Some(existing) = &found {
                if existing.offset != wb.offset || existing.is_store != wb.is_store {
                    conflict = true;
                    break;
                }
                if existing.receiver_id != wb.receiver_id {
                    conflicting_receiver = true;
                }
            }
            found = Some(wb);
        }
        if !conflict && let Some(mut unique) = found {
            if conflicting_receiver {
                unique.conflicting_receiver = true;
            }
            result.insert(id, unique);
        }
    }
    result
}

fn value_field_offset(
    field: &SemanticExpression,
    lookup: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> Option<i64> {
    let (key, receiver) = match &field.kind {
        SemanticExpressionKind::Field { key, receiver, .. } => (key, receiver),
        _ => return None,
    };
    let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.as_ref()?.ty else {
        return None;
    };
    let fields = lookup?.value_type_instance_fields(owner, Some(context))?;
    let mut hits = fields.iter().filter(|c| &c.key.name == &key.name);
    let first = hits.next()?;
    if hits.next().is_some() {
        return None;
    }
    Some(first.offset as i64)
}

fn pair_fields(
    method: &SemanticMethod,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> IndexMap<WritebackKey, FieldSite> {
    // CFG 可达性剪枝与 C# 一致：store_writeback 只配可达的先前字段写，
    // address_writeback 配可达的后一次（或同块异位置）字段写。
    let context = method.method.declaring_type.clone();
    let mut sites: Vec<(FieldSite, i32, usize)> = Vec::new();
    let mut writebacks: Vec<(WritebackKey, i32, bool, i32, usize)> = Vec::new();
    let cfg = SemanticCfg::build(method, None);
    let mut reachable_cache: std::collections::HashMap<i32, std::collections::HashSet<i32>> =
        Default::default();
    let mut position = 0i32;
    for block in &method.blocks {
        for (stmt_index, statement) in block.statements.iter().enumerate() {
            collect_writebacks_stmt(
                statement,
                definitions,
                writeback_locals,
                position,
                block.id,
                stmt_index,
                &mut writebacks,
            );
            SemanticExpressionWalk::for_each_statement(statement, &mut |field| {
                let SemanticExpressionKind::Field {
                    key,
                    receiver,
                    is_static,
                } = &field.kind
                else {
                    return;
                };
                if *is_static {
                    return;
                }
                let Some(recv) = receiver else { return };
                let Some(rid) = receiver_id(recv, definitions) else {
                    return;
                };
                let store_value = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Field { key: tk, .. } if tk == key) =>
                    {
                        Some(value.clone())
                    }
                    _ => None,
                };
                let is_store = store_value.is_some();
                let offset = lookup
                    .and_then(|lk| lk.instance_field_offset(key))
                    .or_else(|| value_field_offset(field, lookup, &context));
                sites.push((
                    FieldSite {
                        key: key.clone(),
                        receiver: receiver.clone(),
                        is_static: *is_static,
                        ty: field.ty.clone(),
                        receiver_id: rid,
                        position,
                        is_store,
                        store_value,
                        offset,
                    },
                    block.id,
                    stmt_index,
                ));
            });
            position += 1;
        }
    }
    // 写回地址就是「接收者 + 位移」：那上面是哪个字段由布局答（接收者的类型取自
    // 同一接收者上已经解出来的字段访问）。
    let field_at = |receiver_id: &str, offset: i64| -> Option<FieldKey> {
        let lookup = lookup?;
        for (site, _, _) in &sites {
            if site.receiver_id != receiver_id {
                continue;
            }
            let owner = match site.receiver.as_ref().map(|receiver| &receiver.ty) {
                Some(TypeConstraint::ManagedReference {
                    ty: Some(reference), ..
                }) => Some(reference.clone()),
                Some(TypeConstraint::ManagedValue { ty, .. }) => Some(ty.clone()),
                Some(TypeConstraint::ManagedByRef {
                    ty: Some(by_ref), ..
                }) => Some(by_ref.clone()),
                _ => None,
            };
            if let Some(known) = owner {
                return lookup
                    .find_instance_field(&known, offset, Some(&context))
                    .map(|binding| binding.key);
            }
        }
        None
    };
    let mut paired: IndexMap<WritebackKey, FieldSite> = IndexMap::new();
    for (key, wb_position, is_store_wb, wb_block, wb_stmt) in &writebacks {
        let mut reachable_sites: Vec<&FieldSite> = Vec::new();
        for (site, site_block, site_stmt) in &sites {
            let reachable = if *is_store_wb {
                if site_block == wb_block {
                    site_stmt < wb_stmt
                } else {
                    can_reach(&cfg, &mut reachable_cache, *site_block, *wb_block)
                }
            } else if site_block == wb_block {
                site_stmt != wb_stmt
            } else {
                can_reach(&cfg, &mut reachable_cache, *wb_block, *site_block)
                    || can_reach(&cfg, &mut reachable_cache, *site_block, *wb_block)
            };
            if reachable {
                reachable_sites.push(site);
            }
        }
        let expected = field_at(&key.receiver_id, key.offset);
        if let Some(site) = pick_field(
            &reachable_sites,
            &key.receiver_id,
            key.offset,
            *wb_position,
            *is_store_wb,
            expected.as_ref(),
        ) {
            paired.entry(key.clone()).or_insert(site);
        }
    }
    paired
}

/// C# `PickField`（WritebackFolding.cs 700–750 行）。
fn pick_field(
    sites: &[&FieldSite],
    receiver_id: &str,
    offset: i64,
    writeback_position: i32,
    is_store_writeback: bool,
    expected: Option<&FieldKey>,
) -> Option<FieldSite> {
    let receiver_sites: Vec<&FieldSite> = sites
        .iter()
        .copied()
        .filter(|site| {
            site.receiver_id == receiver_id
                && !site
                    .receiver
                    .as_ref()
                    .is_some_and(|receiver| ManagedArrayType::is_array(&receiver.ty))
        })
        .collect();
    let exact: Vec<&FieldSite> = receiver_sites
        .iter()
        .copied()
        .filter(|site| {
            site.offset == Some(offset)
                || expected.is_some_and(|key| {
                    site.key.name == key.name && site.key.declaring_type == key.declaring_type
                })
        })
        .collect();
    let same: Vec<&FieldSite> = if expected.is_some() || exact.iter().any(|site| site.is_store) {
        exact
    } else {
        receiver_sites
            .iter()
            .copied()
            .filter(|site| site.offset.is_none())
            .collect()
    };
    if same.is_empty() {
        return None;
    }
    if is_store_writeback {
        return same
            .into_iter()
            .filter(|site| site.is_store && site.position < writeback_position)
            .max_by_key(|site| site.position)
            .cloned();
    }
    if let Some(found) = same
        .iter()
        .copied()
        .filter(|site| site.is_store && site.position > writeback_position)
        .min_by_key(|site| site.position)
    {
        return Some(found.clone());
    }
    same.into_iter()
        .filter(|site| !site.is_store && site.position != writeback_position)
        .min_by_key(|site| (site.position - writeback_position).abs())
        .cloned()
}

fn collect_writebacks_stmt(
    statement: &SemanticStatement,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
    position: i32,
    block_id: i32,
    stmt_index: usize,
    out: &mut Vec<(WritebackKey, i32, bool, i32, usize)>,
) {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
        && let Some(wb) = try_writeback(value, definitions, writeback_locals)
    {
        out.push((
            WritebackKey {
                receiver_id: wb.receiver_id.clone(),
                offset: wb.offset,
                local_id: Some(*id),
            },
            position,
            wb.is_store,
            block_id,
            stmt_index,
        ));
        out.push((
            WritebackKey {
                receiver_id: wb.receiver_id,
                offset: wb.offset,
                local_id: None,
            },
            position,
            wb.is_store,
            block_id,
            stmt_index,
        ));
        return;
    }
    SemanticExpressionWalk::for_each_root(statement, &mut |root| {
        collect_writebacks_expr(
            root,
            definitions,
            writeback_locals,
            position,
            block_id,
            stmt_index,
            out,
        );
    });
}

fn collect_writebacks_expr(
    expression: &SemanticExpression,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
    position: i32,
    block_id: i32,
    stmt_index: usize,
    out: &mut Vec<(WritebackKey, i32, bool, i32, usize)>,
) {
    if let Some(wb) = try_writeback(expression, definitions, writeback_locals) {
        out.push((
            WritebackKey {
                receiver_id: wb.receiver_id,
                offset: wb.offset,
                local_id: None,
            },
            position,
            wb.is_store,
            block_id,
            stmt_index,
        ));
    }
    SemanticExpressionWalk::for_each_child(expression, &mut |child| {
        collect_writebacks_expr(
            child,
            definitions,
            writeback_locals,
            position,
            block_id,
            stmt_index,
            out,
        );
    });
}

fn statement_value(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Expression { value } => Some(value.clone()),
        SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
        _ => None,
    }
}

/// C# `LocalAssignments`（1945–1971 行）：每个局部全部赋值。
fn local_assignments(method: &SemanticMethod) -> IndexMap<i32, Vec<Arc<SemanticExpression>>> {
    let mut values: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                values.entry(*id).or_default().push(value.clone());
            }
        }
    }
    values
}

/// C# `FieldsAssignedAs`（971–987 行）：已经被收成 `field = obj as T` 的字段。
fn fields_assigned_as(method: &SemanticMethod) -> Vec<FieldKey> {
    let mut keys: Vec<FieldKey> = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Field { key, .. } = &target.kind
                && matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as")
            {
                keys.push(key.clone());
            }
        }
    }
    keys
}

/// C# `CountMeaningfulArguments`（1077–1100 行）。
fn count_meaningful_arguments(
    arguments: &[SemanticExpression],
    definitions: &Definitions,
) -> usize {
    let mut unique: Vec<Arc<SemanticExpression>> = Vec::new();
    for argument in arguments {
        let current = SemanticDefinitions::deref(&Arc::new(argument.clone()), definitions);
        if matches!(current.kind, SemanticExpressionKind::Unknown { .. })
            || is_default_intrinsic(&current)
        {
            continue;
        }
        if unique
            .iter()
            .any(|existing| same_barrier_value(existing, &current, definitions))
        {
            continue;
        }
        unique.push(current);
    }
    unique.len()
}

/// C# `SameBarrierValue`（1242–1270 行）。
fn same_barrier_value(
    stored: &Arc<SemanticExpression>,
    argument: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> bool {
    let left = SemanticDefinitions::deref(stored, definitions);
    let right = SemanticDefinitions::deref(argument, definitions);
    if *left == *right || SemanticDefinitions::structurally_equal(&left, &right) {
        return true;
    }
    if ArrayEmptyFolding::is_empty_call(&left) && ArrayEmptyFolding::is_empty_call(&right) {
        return true;
    }
    if let (
        SemanticExpressionKind::Local { id: a, .. },
        SemanticExpressionKind::Local { id: b, .. },
    ) = (&left.kind, &right.kind)
        && a == b
    {
        return true;
    }
    is_zero_like(&left) && is_zero_like(&right)
}

/// C# `RecomputedOrNull`（1277–1293 行）。
fn recomputed_or_null(
    stored: &Arc<SemanticExpression>,
    payload: &Arc<SemanticExpression>,
    definitions: &Definitions,
    local_assignments: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> bool {
    fn conversion(value: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as")
        {
            let mut converted = (*value).clone();
            if let SemanticExpressionKind::Unary { operator, .. } = &mut converted.kind {
                *operator = Arc::from("cast");
            }
            Arc::new(converted)
        } else {
            value
        }
    }
    let stored_value = conversion(SemanticDefinitions::deref(stored, definitions));
    if !matches!(&stored_value.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "cast")
    {
        return false;
    }
    let peeled = peel_conversions(payload);
    let SemanticExpressionKind::Local { id, .. } = &peeled.kind else {
        return false;
    };
    let Some(assigned) = local_assignments.get(id) else {
        return false;
    };
    if !assigned.iter().any(|item| !is_zero_like(item)) {
        return false;
    }
    assigned.iter().all(|item| {
        is_zero_like(item)
            || SemanticDefinitions::structurally_equal(
                &conversion(SemanticDefinitions::deref(item, definitions)),
                &stored_value,
            )
    })
}

/// C# `TryBarrierPayload`（863–903 行）。
fn try_barrier_payload(
    arguments: &[SemanticExpression],
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
) -> Option<(Writeback, Arc<SemanticExpression>)> {
    let mut found_writeback: Option<Writeback> = None;
    let mut payload: Option<Arc<SemanticExpression>> = None;
    for argument in arguments {
        let argument = Arc::new(argument.clone());
        if let Some(dest) = try_writeback(&argument, definitions, writeback_locals) {
            if found_writeback.is_some() {
                return None;
            }
            found_writeback = Some(dest);
            continue;
        }
        let current = SemanticDefinitions::deref(&argument, definitions);
        if matches!(current.kind, SemanticExpressionKind::Unknown { .. })
            || is_default_intrinsic(&current)
        {
            continue;
        }
        if looks_like_pointer(&current) {
            return None;
        }
        payload = Some(argument);
    }
    match (found_writeback, payload) {
        (Some(writeback), Some(payload)) => Some((writeback, payload)),
        _ => None,
    }
}

fn is_numeric_conversion(operator: &str) -> bool {
    matches!(
        operator,
        "float_convert" | "sign_extend" | "zero_extend" | "truncate"
    )
}

/// C# `PeelConversions`（947–961 行）。
fn peel_conversions(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    for _ in 0..4 {
        let next = match &current.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if is_numeric_conversion(operator) =>
            {
                Some(operand.clone())
            }
            _ => None,
        };
        match next {
            Some(operand) => current = operand,
            None => break,
        }
    }
    current
}

/// C# `IsHeaderOrLane`（989–1002 行）。
fn is_header_or_lane(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
    let current = SemanticDefinitions::deref(expression, definitions);
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &current.kind
    else {
        return false;
    };
    if !matches!(
        name.as_ref(),
        "load.unknown" | "load.compound" | "load.compound_part"
    ) || arguments.is_empty()
    {
        return false;
    }
    arguments.len() < 2 || try_constant(&arguments[1]) == Some(0)
}

/// C# `IsHeaderOrLanePayload`（910–945 行）。
fn is_header_or_lane_payload(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
    local_assignments: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> bool {
    let expression = peel_conversions(expression);
    if is_header_or_lane(&expression, definitions) {
        return true;
    }
    let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
        return false;
    };
    let Some(assigned) = local_assignments.get(id) else {
        return false;
    };
    if assigned.is_empty() {
        return false;
    }
    let mut meaningful = 0;
    for value in assigned {
        let current = peel_conversions(value);
        if matches!(current.kind, SemanticExpressionKind::Unknown { .. }) {
            continue;
        }
        meaningful += 1;
        if !is_header_or_lane(&current, definitions) && !is_zero_like(&current) {
            return false;
        }
    }
    meaningful > 0
}

/// C# `LooksLikePointer`（1138–1151 行）。
fn looks_like_pointer(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
            && (try_constant(left).is_some() || try_constant(right).is_some()) =>
        {
            true
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
            name.as_ref(),
            "ptr.add"
                | "arm64.add"
                | "ptr.subtract"
                | "arm64.sub"
                | ADDRESS_WRITEBACK
                | STORE_WRITEBACK
        ),
        _ => false,
    }
}

/// C# `TryLocalId`（1417–1444 行）。
fn try_local_id(
    expression: &SemanticExpression,
    definitions: &Definitions,
) -> Option<i32> {
    let mut current = expression.clone();
    for _ in 0..8 {
        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            return None;
        };
        let id = *id;
        if let Some(next) = definitions.get(&id)
            && matches!(next.kind, SemanticExpressionKind::Local { .. })
        {
            current = (**next).clone();
            continue;
        }
        return Some(id);
    }
    None
}

/// C# `FieldStoreLocalIds`（1392–1415 行）。
fn field_store_local_ids(method: &SemanticMethod, definitions: &Definitions) -> HashSet<i32> {
    let mut ids: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Field { .. })
                && let Some(id) = try_local_id(value, definitions)
            {
                ids.insert(id);
            }
        }
    }
    ids
}

/// C# `FieldStoreSites`（1301–1322 行）。
fn field_store_sites(
    method: &SemanticMethod,
    definitions: &Definitions,
) -> Vec<(String, Arc<SemanticExpression>)> {
    let mut sites: Vec<(String, Arc<SemanticExpression>)> = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } = &target.kind
            else {
                continue;
            };
            let Some(id) = receiver_id(receiver, definitions) else {
                continue;
            };
            sites.push((id, value.clone()));
        }
    }
    sites
}

/// C# `HasSingleWriteback`（1446–1461 行）。
fn has_single_writeback(
    arguments: &[SemanticExpression],
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
) -> bool {
    let mut found = 0;
    for argument in arguments {
        if try_writeback(&Arc::new(argument.clone()), definitions, writeback_locals).is_some() {
            found += 1;
        }
    }
    found == 1
}

/// C# `IsWritebackDestBarrier`（1106–1136 行）。
fn is_writeback_dest_barrier(
    arguments: &[SemanticExpression],
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
) -> bool {
    let mut writebacks = 0;
    for argument in arguments {
        let argument = Arc::new(argument.clone());
        if try_writeback(&argument, definitions, writeback_locals).is_some() {
            writebacks += 1;
            continue;
        }
        let current = SemanticDefinitions::deref(&argument, definitions);
        if matches!(current.kind, SemanticExpressionKind::Unknown { .. })
            || is_default_intrinsic(&current)
            || is_zero_like(&current)
        {
            continue;
        }
        if looks_like_pointer(&current) {
            return false;
        }
    }
    writebacks == 1
}

/// C# `TryFieldAddress`（1189–1240 行）。
fn try_field_address(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Option<(String, i64)> {
    let peeled = peel_address(expression, definitions);
    let mut owner: Option<Arc<SemanticExpression>> = None;
    let mut offset: i64 = 0;
    match &peeled.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add") && try_constant(right).is_some() => {
            offset = try_constant(right)?;
            owner = Some(left.clone());
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add") && try_constant(left).is_some() => {
            offset = try_constant(left)?;
            owner = Some(right.clone());
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "ptr.add" | "arm64.add" | ADDRESS_WRITEBACK | STORE_WRITEBACK
        ) && arguments.len() >= 2
            && try_constant(&arguments[1]).is_some() =>
        {
            offset = try_constant(&arguments[1])?;
            owner = Some(Arc::new(arguments[0].clone()));
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ptr.add" | "arm64.add")
            && arguments.len() >= 2
            && try_constant(&arguments[0]).is_some() =>
        {
            offset = try_constant(&arguments[0])?;
            owner = Some(Arc::new(arguments[1].clone()));
        }
        _ => {}
    }
    let owner = owner?;
    let owner = peel_address(&owner, definitions);
    let id = receiver_id(&owner, definitions)?;
    Some((id, offset))
}

/// C# `IsFieldAddressBarrier`（1159–1187 行）。
fn is_field_address_barrier(
    arguments: &[SemanticExpression],
    definitions: &Definitions,
    field_stores: &[(String, Arc<SemanticExpression>)],
) -> bool {
    if arguments.len() != 2 || field_stores.is_empty() {
        return false;
    }
    let dest = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
    let Some((receiver_id, offset)) = try_field_address(&dest, definitions) else {
        return false;
    };
    if offset < 16 || offset % 8 != 0 {
        return false;
    }
    let stored = Arc::new(arguments[1].clone());
    field_stores.iter().any(|(site_receiver, value)| {
        *site_receiver == receiver_id && same_barrier_value(value, &stored, definitions)
    })
}

/// C# `IsDuplicateValueBarrier`（1328–1359 行）。
fn is_duplicate_value_barrier(
    arguments: &[SemanticExpression],
    definitions: &Definitions,
    field_store_locals: &HashSet<i32>,
) -> bool {
    if arguments.len() < 2 || field_store_locals.is_empty() {
        return false;
    }
    let mut id: Option<i32> = None;
    for argument in arguments {
        let Some(local) = try_local_id(argument, definitions) else {
            return false;
        };
        match id {
            None => id = Some(local),
            Some(existing) if existing != local => return false,
            Some(_) => {}
        }
    }
    id.is_some_and(|matched| field_store_locals.contains(&matched))
}

/// C# `IsNullDestBarrier`（1366–1390 行）。
fn is_null_dest_barrier(
    arguments: &[SemanticExpression],
    definitions: &Definitions,
    field_store_locals: &HashSet<i32>,
) -> bool {
    if arguments.len() < 2 || field_store_locals.is_empty() {
        return false;
    }
    let dest = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
    if !is_zero_like(&dest) {
        return false;
    }
    let Some(id) = try_local_id(&arguments[1], definitions) else {
        return false;
    };
    if !field_store_locals.contains(&id) {
        return false;
    }
    for argument in &arguments[2..] {
        let current = SemanticDefinitions::deref(&Arc::new(argument.clone()), definitions);
        if !matches!(current.kind, SemanticExpressionKind::Unknown { .. }) {
            return false;
        }
    }
    true
}

/// C# `IsWriteBarrier(SsaOperation/Statement)`（1004–1075 行）。
fn is_write_barrier(
    statement: &SemanticStatement,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
    field_store_locals: &HashSet<i32>,
    field_stores: &[(String, Arc<SemanticExpression>)],
) -> bool {
    let Some(value) = statement_value(statement) else {
        return false;
    };
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return false;
    };
    if arguments.len() < 2 {
        return false;
    }
    if name.as_ref() == "il2cpp.write_barrier" {
        return has_single_writeback(arguments, definitions, writeback_locals)
            || is_field_address_barrier(arguments, definitions, field_stores)
            || is_null_dest_barrier(arguments, definitions, field_store_locals);
    }
    if !matches!(name.as_ref(), "call.unknown" | "call.indirect") {
        return false;
    }
    if arguments
        .iter()
        .any(|argument| is_metadata_usage(&Arc::new(argument.clone()), definitions))
    {
        return false;
    }
    if count_meaningful_arguments(arguments, definitions) > 2 {
        return false;
    }
    let writeback_dest = is_writeback_dest_barrier(arguments, definitions, writeback_locals);
    if !writeback_dest
        && arguments.iter().any(|argument| {
            matches!(
                SemanticDefinitions::deref(&Arc::new(argument.clone()), definitions).ty,
                TypeConstraint::Float { .. }
            )
        })
    {
        return false;
    }
    writeback_dest
        || is_duplicate_value_barrier(arguments, definitions, field_store_locals)
        || is_field_address_barrier(arguments, definitions, field_stores)
        || is_null_dest_barrier(arguments, definitions, field_store_locals)
}

/// C# `TryRecoverFieldStore`（809–861 行）：ARM64 上 `str Xt,[Xn,#off]!` 的值半
/// 有时没落成字段写，只留下 writeback 地址和随后的写屏障；已配对到字段且值不同时，
/// 屏障才是真正的那次存储。
fn try_recover_field_store(
    statement: &SemanticStatement,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
    fields: &IndexMap<WritebackKey, FieldSite>,
    local_assignments: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    as_fields: &[FieldKey],
) -> Option<SemanticStatement> {
    let value = statement_value(statement)?;
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &value.kind
    else {
        return None;
    };
    if !matches!(
        name.as_ref(),
        "call.unknown" | "call.indirect" | "il2cpp.write_barrier"
    ) {
        return None;
    }
    if arguments
        .iter()
        .any(|argument| is_metadata_usage(&Arc::new(argument.clone()), definitions))
    {
        return None;
    }
    if count_meaningful_arguments(arguments, definitions) > 2 {
        return None;
    }
    let (writeback, payload) = try_barrier_payload(arguments, definitions, writeback_locals)?;
    if is_header_or_lane_payload(&payload, definitions, local_assignments) {
        return None;
    }
    let site = try_resolve(&writeback, fields)?;
    if matches!(
        site.ty,
        TypeConstraint::Integer { .. } | TypeConstraint::Float { .. } | TypeConstraint::Enum { .. }
    ) {
        return None;
    }
    if let Some(receiver) = &site.receiver
        && ManagedArrayType::is_array(&receiver.ty)
    {
        return None;
    }
    if name.as_ref() != "il2cpp.write_barrier"
        && !matches!(
            site.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::Unknown { .. }
        )
    {
        return None;
    }
    if as_fields
        .iter()
        .any(|key| FieldKey::same_definition(key, &site.key))
    {
        return None;
    }
    if let Some(stored) = &site.store_value {
        if matches!(&stored.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as")
        {
            return None;
        }
        if same_barrier_value(stored, &payload, definitions)
            || recomputed_or_null(stored, &payload, definitions, local_assignments)
        {
            return None;
        }
    }
    let field = Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key: site.key.clone(),
            receiver: site.receiver.clone(),
            is_static: site.is_static,
        },
        site.ty.clone(),
        statement.evidence.union(&payload.evidence),
    ));
    Some(SemanticStatement::new(
        SemanticStatementKind::Assign {
            target: field,
            value: payload,
        },
        statement.evidence.clone(),
    ))
}

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> WritebackFoldingResult {
    let mut definitions = SemanticDefinitions::collect(&method);
    remember_field_addresses(&method, &mut definitions);
    let writeback_locals = writeback_locals(&method, &definitions);
    let barrier_reloads = collect_barrier_reloads(&method);
    let field_store_locals = field_store_local_ids(&method, &definitions);
    let field_stores = field_store_sites(&method, &definitions);
    let fields = pair_fields(&method, &definitions, &writeback_locals, lookup);
    let local_assignments = local_assignments(&method);
    let as_fields = fields_assigned_as(&method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let folded = std::cell::Cell::new(0i32);
    let ctx = RewriteCtx {
        definitions: &definitions,
        writeback_locals: &writeback_locals,
        fields: &fields,
        barrier_reloads: &barrier_reloads,
        folded: &folded,
    };
    for block in &method.blocks {
        let mut statements: Option<Vec<SemanticStatement>> = None;
        for (index, statement) in block.statements.iter().enumerate() {
            if let Some(recovered) = try_recover_field_store(
                statement,
                &definitions,
                &writeback_locals,
                &fields,
                &local_assignments,
                &as_fields,
            ) {
                let out = statements.get_or_insert_with(|| {
                    let mut prefix = Vec::with_capacity(block.statements.len());
                    prefix.extend(block.statements[..index].iter().cloned());
                    prefix
                });
                out.push(recovered);
                folded.set(folded.get() + 1);
                continue;
            }
            if is_write_barrier(
                statement,
                &definitions,
                &writeback_locals,
                &field_store_locals,
                &field_stores,
            ) {
                statements.get_or_insert_with(|| {
                    let mut prefix = Vec::with_capacity(block.statements.len());
                    prefix.extend(block.statements[..index].iter().cloned());
                    prefix
                });
                folded.set(folded.get() + 1);
                continue;
            }
            match rewrite_statement(statement, &ctx) {
                Some(replacement) => {
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    out.push(replacement);
                }
                None => {
                    if let Some(out) = statements.as_mut() {
                        out.push(statement.clone());
                    }
                }
            }
        }
        if let Some(statements) = statements {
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
    let folded_count = folded.get();
    if folded_count == 0 {
        // 没有折掉任何语句时不必先克隆整份方法：`wrap_single_field_struct_return`
        // 没包东西会把传进去的方法原样还回来。
        let (wrapped_method, wraps) = wrap_single_field_struct_return(method, lookup);
        return WritebackFoldingResult {
            method: wrapped_method,
            folded: wraps,
        };
    }
    let current = SemanticReachability::keep_reachable(&method, &rewritten);
    let (wrapped_method, wraps) = wrap_single_field_struct_return(current, lookup);
    WritebackFoldingResult {
        method: wrapped_method,
        folded: folded_count + wraps,
    }
}

fn can_reach(
    cfg: &SemanticCfg,
    cache: &mut std::collections::HashMap<i32, std::collections::HashSet<i32>>,
    from: i32,
    to: i32,
) -> bool {
    if from == to {
        return true;
    }
    let seen = cache.entry(from).or_insert_with(|| {
        let mut seen: std::collections::HashSet<i32> = std::collections::HashSet::new();
        let mut work: Vec<i32> = vec![from];
        while let Some(cur) = work.pop() {
            for next in cfg.successors_of(cur, true).iter() {
                if seen.insert(*next) {
                    work.push(*next);
                }
            }
        }
        seen
    });
    seen.contains(&to)
}

fn field_step(ty: &TypeConstraint) -> Option<i64> {
    match ty {
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => Some(8),
        TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1) as i64),
        TypeConstraint::Float { width, .. } if *width > 0 => Some((*width / 8).max(1) as i64),
        _ => None,
    }
}

fn same_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    match (left, right) {
        (
            TypeConstraint::ManagedReference { ty: Some(a), .. },
            TypeConstraint::ManagedReference { ty: Some(b), .. },
        ) => a == b,
        (TypeConstraint::Integer { width: a, .. }, TypeConstraint::Integer { width: b, .. }) => {
            a == b
        }
        (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => a == b,
        _ => false,
    }
}

/// C# `WrapSingleFieldStructReturn`：单字段值类型返回点包一层 `new T(value)`。
fn wrap_single_field_struct_return(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> (SemanticMethod, i32) {
    let Some(lookup) = lookup else {
        return (method, 0);
    };
    let TypeConstraint::ManagedValue { ty: key, .. } = &method.return_type else {
        return (method, 0);
    };
    let key = key.clone();
    let Some(field) = lookup.find_instance_field(&key, 0, Some(&method.method.declaring_type))
    else {
        return (method, 0);
    };
    let Some(step) = field_step(&field.ty) else {
        return (method, 0);
    };
    if lookup
        .find_instance_field(&key, step, Some(&method.method.declaring_type))
        .is_some()
    {
        return (method, 0);
    }
    let mut wrapped = 0i32;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind
                && same_type(&value.ty, &field.ty)
            {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(Arc::new(SemanticExpression::new(
                            SemanticExpressionKind::NewObject {
                                object_type: key.clone(),
                                arguments: Arc::from(vec![(**value).clone()]),
                                parameter_types: Arc::from(Vec::new()),
                                members: Arc::from(Vec::new()),
                                collection_items: Arc::from(Vec::new()),
                            },
                            method.return_type.clone(),
                            statement.evidence.clone(),
                        ))),
                    },
                    evidence: statement.evidence.clone(),
                });
                wrapped += 1;
                changed = true;
                continue;
            }
            statements.push(statement.clone());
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
    if wrapped == 0 {
        (method, 0)
    } else {
        (
            SemanticReachability::keep_reachable(&method, &rewritten),
            wrapped,
        )
    }
}

/// C# `TryResolve`（1910–1934 行）：writeback 地址配上的字段；多分支不同接收者记冲突。
fn try_resolve(
    writeback: &Writeback,
    fields: &IndexMap<WritebackKey, FieldSite>,
) -> Option<FieldSite> {
    if writeback.conflicting_receiver {
        return None;
    }
    if let Some(local_id) = writeback.local_id
        && let Some(site) = fields.get(&WritebackKey {
            receiver_id: writeback.receiver_id.clone(),
            offset: writeback.offset,
            local_id: Some(local_id),
        })
    {
        return Some(site.clone());
    }
    fields
        .get(&WritebackKey {
            receiver_id: writeback.receiver_id.clone(),
            offset: writeback.offset,
            local_id: None,
        })
        .cloned()
}

/// C# `TryWritebackField`（1885–1908 行）：writeback 地址（局部或 intrinsic 本身）配上的字段。
/// C# `TryWritebackField`（1885–1908 行）：writeback 地址（局部或 intrinsic 本身）配上的字段。
fn try_writeback_field(
    expression: &SemanticExpression,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
    fields: &IndexMap<WritebackKey, FieldSite>,
) -> Option<Arc<SemanticExpression>> {
    let mut current = expression;
    loop {
        let next = match &current.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "int_convert"
                        | "uint_convert"
                        | "truncate"
                        | "sign_extend"
                        | "zero_extend"
                ) =>
            {
                Some(operand.as_ref())
            }
            _ => None,
        };
        match next {
            Some(operand) => current = operand,
            None => break,
        }
    }
    let writeback = try_writeback(current, definitions, writeback_locals)?;
    let site = try_resolve(&writeback, fields)?;
    if !matches!(
        site.ty,
        TypeConstraint::ManagedValue { .. }
            | TypeConstraint::Integer { .. }
            | TypeConstraint::Float { .. }
            | TypeConstraint::Enum { .. }
    ) {
        return None;
    }
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key: site.key.clone(),
            receiver: site.receiver.clone(),
            is_static: site.is_static,
        },
        site.ty.clone(),
        current.evidence.clone(),
    )))
}

/// C# `TryFoldLoad`（1747–1785 行）。
/// C# `TryFoldLoad`（1747–1785 行）。
fn try_fold_load(
    expression: &SemanticExpression,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
    fields: &IndexMap<WritebackKey, FieldSite>,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "load.unknown" || arguments.is_empty() {
        return None;
    }
    let extra = if arguments.len() >= 2 {
        try_constant(&arguments[1])?
    } else {
        0
    };
    if let Some(writeback) = try_writeback(&arguments[0], definitions, writeback_locals)
        && extra == 0
        && let Some(site) = try_resolve(&writeback, fields)
    {
        return Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: site.key.clone(),
                receiver: site.receiver.clone(),
                is_static: site.is_static,
            },
            site.ty.clone(),
            expression.evidence.clone(),
        )));
    }
    let base = Arc::new(arguments[0].clone());
    let (owner, offset) = try_peel_field_address(&base, definitions)?;
    try_known_collection_field_at(&owner, offset + extra, &expression.evidence)
}

/// C# `TryFoldStore`（1557–1602 行）。
/// C# `TryFoldStore`（1557–1602 行）。
fn try_fold_store(
    statement: &SemanticStatement,
    name: &Arc<str>,
    arguments: &Arc<[SemanticExpression]>,
    definitions: &Definitions,
    writeback_locals: &IndexMap<i32, Writeback>,
    fields: &IndexMap<WritebackKey, FieldSite>,
) -> Option<SemanticStatement> {
    if name.as_ref() != "store.unknown" || !(arguments.len() == 2 || arguments.len() == 3) {
        return None;
    }
    let extra = if arguments.len() == 3 {
        try_constant(&arguments[2])?
    } else {
        0
    };
    if let Some(writeback) = try_writeback(&arguments[1], definitions, writeback_locals)
        && extra == 0
        && let Some(site) = try_resolve(&writeback, fields)
    {
        let field = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: site.key.clone(),
                receiver: site.receiver.clone(),
                is_static: site.is_static,
            },
            site.ty.clone(),
            statement.evidence.clone(),
        ));
        return Some(SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: field,
                value: Arc::new(arguments[0].clone()),
            },
            statement.evidence.clone(),
        ));
    }
    let destination = Arc::new(arguments[1].clone());
    let (owner, offset) = try_peel_field_address(&destination, definitions)?;
    let peeled = try_known_collection_field_at(&owner, offset + extra, &statement.evidence)?;
    Some(SemanticStatement::new(
        SemanticStatementKind::Assign {
            target: peeled,
            value: Arc::new(arguments[0].clone()),
        },
        statement.evidence.clone(),
    ))
}

struct RewriteCtx<'a> {
    definitions: &'a Definitions,
    writeback_locals: &'a IndexMap<i32, Writeback>,
    fields: &'a IndexMap<WritebackKey, FieldSite>,
    barrier_reloads: &'a IndexMap<(i32, i64), Arc<SemanticExpression>>,
    folded: &'a std::cell::Cell<i32>,
}

impl RewriteCtx<'_> {
    fn fold(&self) {
        self.folded.set(self.folded.get() + 1);
    }
}

fn into_owned_expression(expression: Arc<SemanticExpression>) -> SemanticExpression {
    Arc::try_unwrap(expression).unwrap_or_else(|shared| (*shared).clone())
}

/// C# `Rewrite`（1463–1526 行）：返回 `None` 表示语句不变。
fn rewrite_statement(
    statement: &SemanticStatement,
    ctx: &RewriteCtx<'_>,
) -> Option<SemanticStatement> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            let new_target = rewrite_arc(target, ctx);
            let new_value = rewrite_arc(value, ctx);
            if new_target.is_none() && new_value.is_none() {
                return None;
            }
            let mut result = statement.clone();
            if let SemanticStatementKind::Assign { target, value } = &mut result.kind {
                if let Some(rewritten) = new_target {
                    *target = rewritten;
                }
                if let Some(rewritten) = new_value {
                    *value = rewritten;
                }
            }
            Some(result)
        }
        SemanticStatementKind::Expression { value } => {
            let new_value = rewrite_arc(value, ctx)?;
            let mut result = statement.clone();
            if let SemanticStatementKind::Expression { value } = &mut result.kind {
                *value = new_value;
            }
            Some(result)
        }
        SemanticStatementKind::Return { value: Some(value) } => {
            let new_value = rewrite_arc(value, ctx)?;
            let mut result = statement.clone();
            if let SemanticStatementKind::Return { value: Some(value) } = &mut result.kind {
                *value = new_value;
            }
            Some(result)
        }
        SemanticStatementKind::Throw { value, .. } => {
            let new_value = rewrite_arc(value, ctx)?;
            let mut result = statement.clone();
            if let SemanticStatementKind::Throw { value, .. } = &mut result.kind {
                *value = new_value;
            }
            Some(result)
        }
        SemanticStatementKind::ConditionalBranch { condition, .. } => {
            let new_condition = rewrite_arc(condition, ctx)?;
            let mut result = statement.clone();
            if let SemanticStatementKind::ConditionalBranch { condition, .. } = &mut result.kind {
                *condition = new_condition;
            }
            Some(result)
        }
        SemanticStatementKind::IndirectBranch { target } => {
            let new_target = rewrite_arc(target, ctx)?;
            let mut result = statement.clone();
            if let SemanticStatementKind::IndirectBranch { target } = &mut result.kind {
                *target = new_target;
            }
            Some(result)
        }
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } => rewrite_store(
            statement,
            name,
            arguments,
            *access_width,
            *value_count,
            *zero_from,
            ctx,
        ),
        _ => None,
    }
}

/// C# `RewriteStore`（1528–1549 行）。
fn rewrite_store(
    statement: &SemanticStatement,
    name: &Arc<str>,
    arguments: &Arc<[SemanticExpression]>,
    _access_width: i32,
    _value_count: i32,
    _zero_from: i32,
    ctx: &RewriteCtx<'_>,
) -> Option<SemanticStatement> {
    if let Some(assign) = try_fold_store(
        statement,
        name,
        arguments,
        ctx.definitions,
        ctx.writeback_locals,
        ctx.fields,
    ) {
        ctx.fold();
        if let SemanticStatementKind::Assign { value, .. } = &assign.kind {
            let rewritten_value = rewrite_arc(value, ctx);
            let mut result = assign.clone();
            if let SemanticStatementKind::Assign { value, .. } = &mut result.kind {
                if let Some(rewritten) = rewritten_value {
                    *value = rewritten;
                }
            }
            return Some(result);
        }
        return Some(assign);
    }
    let new_arguments = rewrite_expressions(arguments, ctx)?;
    let mut result = statement.clone();
    if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &mut result.kind {
        *arguments = new_arguments;
    }
    Some(result)
}

/// C# `Rewrite(ImmutableArray<SemanticExpression>)`（1625–1651 行）：全未变返回 `None`。
fn rewrite_expressions(
    expressions: &Arc<[SemanticExpression]>,
    ctx: &RewriteCtx<'_>,
) -> Option<Arc<[SemanticExpression]>> {
    if expressions.is_empty() {
        return None;
    }
    let mut builder: Option<Vec<SemanticExpression>> = None;
    for (index, expression) in expressions.iter().enumerate() {
        match rewrite_expression_ref(expression, ctx) {
            Some(rewritten) => {
                let out = builder.get_or_insert_with(|| {
                    let mut prefix = Vec::with_capacity(expressions.len());
                    prefix.extend(expressions[..index].iter().cloned());
                    prefix
                });
                out.push(rewritten);
            }
            None => {
                if let Some(out) = builder.as_mut() {
                    out.push(expression.clone());
                }
            }
        }
    }
    builder.map(Arc::from)
}

/// C# `RewriteReceiver`（1867–1882 行）。
fn rewrite_receiver(
    receiver: &Arc<SemanticExpression>,
    ctx: &RewriteCtx<'_>,
) -> Option<Arc<SemanticExpression>> {
    if let Some(field) =
        try_writeback_field(receiver, ctx.definitions, ctx.writeback_locals, ctx.fields)
    {
        ctx.fold();
        return Some(field);
    }
    rewrite_arc(receiver, ctx)
}

/// C# `Rewrite(SemanticExpression)`（1653–1731 行）：返回 `None` 表示原表达式不变。
fn rewrite_expression_ref(
    expression: &SemanticExpression,
    ctx: &RewriteCtx<'_>,
) -> Option<SemanticExpression> {
    if let Some(payload) = try_barrier_reload(expression, ctx.barrier_reloads) {
        ctx.fold();
        return Some(into_owned_expression(payload));
    }
    if let Some(field) = try_fold_load(expression, ctx.definitions, ctx.writeback_locals, ctx.fields)
    {
        ctx.fold();
        return Some(into_owned_expression(field));
    }
    if let Some(data_pointer) = try_array_header_writeback(expression, ctx.definitions) {
        ctx.fold();
        return Some(match rewrite_expression_ref(&data_pointer, ctx) {
            Some(rewritten) => rewritten,
            None => into_owned_expression(data_pointer),
        });
    }
    if let Some(updated) = try_updated_address(expression) {
        ctx.fold();
        return Some(match rewrite_expression_ref(&updated, ctx) {
            Some(rewritten) => rewritten,
            None => into_owned_expression(updated),
        });
    }
    rewrite_children_ref(expression, ctx)
}

/// 同 [`rewrite_expression_ref`]，但输入是 `Arc`：替换时直接复用新 `Arc`，
/// 未变时返回 `None`（调用方保留原 `Arc`，零克隆）。
fn rewrite_arc(
    expression: &Arc<SemanticExpression>,
    ctx: &RewriteCtx<'_>,
) -> Option<Arc<SemanticExpression>> {
    if let Some(payload) = try_barrier_reload(expression, ctx.barrier_reloads) {
        ctx.fold();
        return Some(payload);
    }
    if let Some(field) = try_fold_load(expression, ctx.definitions, ctx.writeback_locals, ctx.fields)
    {
        ctx.fold();
        return Some(field);
    }
    if let Some(data_pointer) = try_array_header_writeback(expression, ctx.definitions) {
        ctx.fold();
        return Some(rewrite_arc(&data_pointer, ctx).unwrap_or(data_pointer));
    }
    if let Some(updated) = try_updated_address(expression) {
        ctx.fold();
        return Some(rewrite_arc(&updated, ctx).unwrap_or(updated));
    }
    rewrite_children_ref(expression, ctx).map(Arc::new)
}

/// 递归改写子表达式；只有子树真的发生变化才克隆当前节点。
fn rewrite_children_ref(
    expression: &SemanticExpression,
    ctx: &RewriteCtx<'_>,
) -> Option<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            let new_left = rewrite_arc(left, ctx);
            let new_right = rewrite_arc(right, ctx);
            if new_left.is_none() && new_right.is_none() {
                return None;
            }
            let mut result = expression.clone();
            if let SemanticExpressionKind::Binary { left, right, .. } = &mut result.kind {
                if let Some(value) = new_left {
                    *left = value;
                }
                if let Some(value) = new_right {
                    *right = value;
                }
            }
            Some(result)
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            let new_operand = rewrite_arc(operand, ctx)?;
            let mut result = expression.clone();
            if let SemanticExpressionKind::Unary { operand, .. } = &mut result.kind {
                *operand = new_operand;
            }
            Some(result)
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let new_receiver = receiver
                .as_ref()
                .and_then(|nested| rewrite_receiver(nested, ctx));
            let new_arguments = rewrite_expressions(arguments, ctx);
            if new_receiver.is_none() && new_arguments.is_none() {
                return None;
            }
            let mut result = expression.clone();
            if let SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } = &mut result.kind
            {
                if let Some(value) = new_receiver {
                    *receiver = Some(value);
                }
                if let Some(value) = new_arguments {
                    *arguments = value;
                }
            }
            Some(result)
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            let new_receiver = rewrite_arc(receiver.as_ref()?, ctx)?;
            let mut result = expression.clone();
            if let SemanticExpressionKind::Field { receiver, .. } = &mut result.kind {
                *receiver = Some(new_receiver);
            }
            Some(result)
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            let new_array = rewrite_arc(array, ctx);
            let new_index = rewrite_arc(index, ctx);
            let new_second = second.as_ref().and_then(|trailing| rewrite_arc(trailing, ctx));
            if new_array.is_none() && new_index.is_none() && new_second.is_none() {
                return None;
            }
            let mut result = expression.clone();
            if let SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } = &mut result.kind
            {
                if let Some(value) = new_array {
                    *array = value;
                }
                if let Some(value) = new_index {
                    *index = value;
                }
                if let Some(value) = new_second {
                    *second = Some(value);
                }
            }
            Some(result)
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            let new_arguments = rewrite_expressions(arguments, ctx)?;
            let mut result = expression.clone();
            if let SemanticExpressionKind::NewObject { arguments, .. } = &mut result.kind {
                *arguments = new_arguments;
            }
            Some(result)
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            let new_length = rewrite_arc(length, ctx);
            let new_extra = rewrite_expressions(extra_lengths, ctx);
            let new_elements = rewrite_expressions(elements, ctx);
            if new_length.is_none() && new_extra.is_none() && new_elements.is_none() {
                return None;
            }
            let mut result = expression.clone();
            if let SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } = &mut result.kind
            {
                if let Some(value) = new_length {
                    *length = value;
                }
                if let Some(value) = new_extra {
                    *extra_lengths = value;
                }
                if let Some(value) = new_elements {
                    *elements = value;
                }
            }
            Some(result)
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            let new_arguments = rewrite_expressions(arguments, ctx)?;
            let mut result = expression.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut result.kind {
                *arguments = new_arguments;
            }
            Some(result)
        }
        _ => None,
    }
}

/// C# `TryArrayHeaderWriteback`（2151–2172 行）：两实参 `store_writeback(arrPtr, 32)`
/// 是 `add x, #kIl2CppSizeOfArray`，改写成 `ptr.add(arrPtr, 32)`。
fn try_array_header_writeback(
    expression: &SemanticExpression,
    definitions: &Definitions,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != STORE_WRITEBACK || arguments.len() != 2 {
        return None;
    }
    let offset = try_constant(&arguments[1])?;
    if offset < ManagedArrayType::VECTOR_OFFSET as i64 {
        return None;
    }
    if !is_array_object_pointer(&arguments[0], definitions) {
        return None;
    }
    let mut converted = expression.clone();
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name: converted_name,
        ..
    } = &mut converted.kind
    {
        *converted_name = Arc::from("ptr.add");
    }
    Some(Arc::new(converted))
}

fn is_array_object_pointer(expression: &SemanticExpression, definitions: &Definitions) -> bool {
    let derefed = deref_borrowed(expression, definitions);
    let current = match peel_managed_pointer_ref(derefed) {
        Some(peeled) => peeled,
        None => derefed,
    };
    if ManagedArrayType::is_single_dimensional(&current.ty)
        || ManagedArrayType::is_single_dimensional(&deref_borrowed(current, definitions).ty)
    {
        return true;
    }
    match &current.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "add") => {
            is_array_object_pointer(left, definitions)
                || is_array_object_pointer(right, definitions)
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "ptr.add" | "arm64.add" | STORE_WRITEBACK | ADDRESS_WRITEBACK
        ) && arguments.len() >= 2 =>
        {
            is_array_object_pointer(&arguments[0], definitions)
                || is_array_object_pointer(&arguments[1], definitions)
        }
        _ => false,
    }
}

/// 借用版 `PeelManagedPointer`：不克隆实参。
fn peel_managed_pointer_ref(expression: &SemanticExpression) -> Option<&SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "ToPointer" | "to.pointer" | "FromPointer" | "from.pointer"
        ) && arguments.len() == 1 =>
        {
            Some(&arguments[0])
        }
        SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } if matches!(display_name.as_ref(), "ToPointer" | "to.pointer")
            && arguments.len() == 1 =>
        {
            Some(&arguments[0])
        }
        _ => None,
    }
}
/// C# `PeelManagedPointer`（2236–2250 行）。
fn peel_managed_pointer(
    expression: &Arc<SemanticExpression>,
) -> Option<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(
            name.as_ref(),
            "ToPointer" | "to.pointer" | "FromPointer" | "from.pointer"
        ) && arguments.len() == 1 =>
        {
            Some(Arc::new(arguments[0].clone()))
        }
        SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } if matches!(display_name.as_ref(), "ToPointer" | "to.pointer")
            && arguments.len() == 1 =>
        {
            Some(Arc::new(arguments[0].clone()))
        }
        _ => None,
    }
}

/// C# `PeelAddress`（2208–2234 行）：屏障地址常被收成 `(long)(ToPointer(this) + off)`。
fn peel_address(
    expression: &Arc<SemanticExpression>,
    definitions: &Definitions,
) -> Arc<SemanticExpression> {
    let mut current = SemanticDefinitions::deref(expression, definitions);
    for _ in 0..6 {
        let next = match &current.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast"
                        | "int_convert"
                        | "uint_convert"
                        | "truncate"
                        | "sign_extend"
                        | "zero_extend"
                ) =>
            {
                Some(SemanticDefinitions::deref(operand, definitions))
            }
            _ => None,
        };
        if let Some(next) = next {
            current = next;
            continue;
        }
        match peel_managed_pointer(&current) {
            Some(peeled) => current = SemanticDefinitions::deref(&peeled, definitions),
            None => return current,
        }
    }
    current
}

/// C# `TryUpdatedAddress`（2256–2282 行）：`address_writeback(p, n)` 的结果是更新后的地址。
fn try_updated_address(
    expression: &SemanticExpression,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != ADDRESS_WRITEBACK || arguments.len() != 2 {
        return None;
    }
    let offset = try_constant(&arguments[1])?;
    let evidence = expression.evidence.clone();
    let integer = TypeConstraint::Integer {
        width: 64,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    };
    let basis = Arc::new(arguments[0].clone());
    let ty = if matches!(
        basis.ty,
        TypeConstraint::Integer { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
    ) {
        basis.ty.clone()
    } else {
        integer.clone()
    };
    let right = Arc::new(SemanticExpression::constant(
        ConstValue::I64(offset),
        integer,
        evidence.clone(),
    ));
    Some(Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from("+"),
            left: basis,
            right,
        },
        ty,
        evidence,
    )))
}

/// C# `CollectBarrierReloads`（2354–2409 行）：`Il2CppCodeGenWriteBarrier(sp+N, value)`
/// 把 value 写进那个地址，随后 `ldr [sp, #N]` 就是 value。
fn collect_barrier_reloads(
    method: &SemanticMethod,
) -> IndexMap<(i32, i64), Arc<SemanticExpression>> {
    let mut map: IndexMap<(i32, i64), Arc<SemanticExpression>> = IndexMap::new();
    let mut ambiguous: HashSet<(i32, i64)> = HashSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let Some(value) = statement_value(statement) else {
                continue;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            else {
                continue;
            };
            if name.as_ref() != "il2cpp.write_barrier" || arguments.len() != 2 {
                continue;
            }
            let (local, offset, payload) =
                if let Some((local, offset)) = try_offset_address(&arguments[0])
                    && offset != 0
                {
                    (local, offset, Arc::new(arguments[1].clone()))
                } else if let Some((local, offset)) = try_offset_address(&arguments[1])
                    && offset != 0
                {
                    (local, offset, Arc::new(arguments[0].clone()))
                } else {
                    continue;
                };
            let key = (local, offset);
            if ambiguous.contains(&key) {
                continue;
            }
            if let Some(existing) = map.get(&key)
                && *existing != payload
            {
                map.shift_remove(&key);
                ambiguous.insert(key);
                continue;
            }
            map.insert(key, payload);
        }
    }
    map
}

/// C# `TryBarrierReload`（2411–2439 行）。
fn try_barrier_reload(
    expression: &SemanticExpression,
    barrier_reloads: &IndexMap<(i32, i64), Arc<SemanticExpression>>,
) -> Option<Arc<SemanticExpression>> {
    if barrier_reloads.is_empty() {
        return None;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "load.unknown" || arguments.is_empty() {
        return None;
    }
    let (local, mut offset) = try_offset_address(&arguments[0])?;
    if arguments.len() >= 2 {
        offset += try_constant(&arguments[1])?;
    }
    if offset == 0 {
        return None;
    }
    barrier_reloads.get(&(local, offset)).cloned()
}

/// C# `TryOffsetAddress`（2441–2464 行）。
fn try_offset_address(expression: &SemanticExpression) -> Option<(i32, i64)> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some((*id, 0)),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                && let Some(offset) = try_constant(right)
            {
                return Some((*id, offset));
            }
            if let SemanticExpressionKind::Local { id, .. } = &right.kind
                && let Some(offset) = try_constant(left)
            {
                return Some((*id, offset));
            }
            None
        }
        _ => None,
    }
}
