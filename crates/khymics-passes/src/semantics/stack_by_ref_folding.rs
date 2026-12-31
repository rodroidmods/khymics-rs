//! Port of `Khymics.Decompiler/Semantics/StackByRefFolding.cs` (2924 lines).
//!
//! 把「栈上值类型槽 + 按地址传递」收成 C# 局部 / `out` 实参。
//!
//! AAPCS64 下大于 16 字节的结构体、以及 metadata 里的 byref，都是一枚指针。il2cpp 的
//! 写法是：在 `sp-N` 清零、把这个地址传给 `Physics.Raycast(..., out hit)`、
//! 再按字段拷回。源码里没有那次指针往返。
//!
//! 判据只靠签名与地址形状：形参是 `TypeConstraint.ManagedByRef`，或是
//! 非 System 值类型而实参看起来仍是裸地址。不钉类型名、也不钉某个脚本。
//!
//! NOTE(port): 全量移植（C# 顺序）。跨文件签名差异只有形状等价改写，没有缺失依赖的
//! 空桩，例外一条见 `is_instance_object_field_address` 尾部（Rust 的
//! `RuntimeIntrinsic` 没有 C# 的 `Operation` 字段，那一子句无法表达，已省略并注明）。
//! 另外：C# 里 `lookup is IMethodReturnTypeLookup` 的降级检查，在 Rust 里由
//! `IInstanceFieldLookup` trait 自带的 `method_parameter_types{,_in_scope}` 方法承担；
//! C# 的引用相等（`ReferenceEqualityComparer` / `ReferenceEquals`）在 Rust 里以结构
//! 相等承担（`SemanticStatement` 值集合、`next != statement`），重复语句可能多合并。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::address_form::AddressForm;
use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::frame_addresses::FrameAddresses;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::frame_variable_recovery::FrameVariableRecovery;
use super::fully_shared_value_folding::FullySharedValueFolding;
use super::instance_offset_fields::InstanceOffsetFields;
use super::load_unknown_trace::LoadUnknownTrace;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::proposal_verifier::ProposalVerifier;
use super::semantic_constants::SemanticConstants;
use super::semantic_def_use::SemanticDefUse;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;

/// 单赋值局部定义表（C# `IReadOnlyDictionary<int, SemanticExpression>` 的 Rust 形状）。
type Defs = IndexMap<i32, Arc<SemanticExpression>>;

/// C# `record StackByRefFoldingResult(SemanticMethod Method, int Folded)`。
#[derive(Debug)]
pub struct StackByRefFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct StackByRefFolding;

fn trace_def_use() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_DEFUSE") == Some("1"))
}

fn trace_dropped_writes() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_BYREFZERO") == Some("1"))
}

impl StackByRefFolding {
    /// 槽换成新局部时，槽上的每一次读写都必须一起换掉。槽的写入若已被前面的趟提升成对另一个变量的赋值
    /// （帧变量恢复），这里只换得到使用、换不到定义——新局部被读却从未被赋值，随后的死局部消除会把真正的
    /// 定义当成没人读删掉（async 恢复路径的 awaiter 就是这样丢的）。所以改写之后核对定义-使用：
    /// 哪个槽的新局部「被读却无定义」，就把那个槽排除后重做；归不到具体槽的破坏，整趟作废。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StackByRefFoldingResult {
        let mut field_arguments = 0;
        let method = Self::field_address_arguments(&method, lookup, &mut field_arguments);
        let settled = Self::apply_slots(method, lookup);
        if field_arguments == 0 {
            settled
        } else {
            StackByRefFoldingResult {
                folded: settled.folded + field_arguments,
                method: settled.method,
            }
        }
    }

    fn apply_slots(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StackByRefFoldingResult {
        let before = SemanticDefUse::undefined_reads(&method);
        let wholly_defined = SemanticDefUse::wholly_defined(&method);
        let mut excluded: HashSet<AddressKey> = HashSet::new();
        let mut reinitializations: HashSet<SemanticStatement> = HashSet::new();
        for attempt in 0..6 {
            let (result, slot_locals, stale, observed) =
                Self::apply_once(&method, lookup, &excluded, &reinitializations);
            if result.folded == 0 {
                return result;
            }

            // 槽此前用过、这次写又被当成「初值」丢掉：它是这格的又一段生命期，写成对槽局部的赋值重做（见 ObservedDroppedWrites）。
            if !observed.is_empty() {
                reinitializations.extend(observed);
                continue;
            }

            // 槽上有一次写没收到槽局部上、又到得了槽局部的读：那一处读的是这次写，不是槽局部（见 StaleSlots）。排除这些槽重做。
            if !stale.is_empty() {
                if trace_def_use() {
                    eprintln!(
                        "[byref-stale] {} attempt={} slots={}",
                        method.method,
                        attempt,
                        stale.len()
                    );
                }

                excluded.extend(stale);
                continue;
            }

            // 只追究两类：这一趟新铸的槽位局部，和原本有整值定义、改写后却丢了定义的局部。原本只靠「可能定义」
            // （比如交给 call.unknown 的地址）沾上定义的局部，在那条内建被折掉后变成未定义，不是这一趟弄丢了值。
            let mut introduced = SemanticDefUse::undefined_reads(&result.method);
            introduced.retain(|id| !before.contains(id));
            introduced.retain(|id| {
                slot_locals.values().any(|value| value == id) || wholly_defined.contains(id)
            });
            if introduced.is_empty() {
                return result;
            }

            let broken: Vec<AddressKey> = slot_locals
                .iter()
                .filter(|(_, value)| introduced.contains(*value))
                .map(|(key, _)| *key)
                .collect();
            if trace_def_use() {
                let mut ordered: Vec<i32> = introduced.iter().copied().collect();
                ordered.sort_unstable();
                let joined = ordered
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                eprintln!(
                    "[byref-defuse] {} attempt={} introduced=[{}] excludedSlots={}",
                    method.method,
                    attempt,
                    joined,
                    broken.len()
                );
            }

            if broken.is_empty() {
                break;
            }

            excluded.extend(broken);
        }

        StackByRefFoldingResult { method, folded: 0 }
    }

    /// 按引用交出去的是值类型局部里某个字段的地址（`ptr.add(result, 48)`，result 是帧变量恢复出来的 SplinePoint）：
    /// 实参就是那个字段 `out result.tangent`，不是一块新的栈槽。铸成新局部的话，之前对 result 的整颗赋值（`result = a`）
    /// 写不到它，出调用之前读到的是 default（g3 SplinePoint.Lerp 的 `tangent2 = position + (position - tangent)` 曾读成
    /// `(default(Vector3)).x`，错码）。位移按 metadata 的值类型布局逐层找类型正好是形参类型的字段；找不到的照旧当槽。
    fn field_address_arguments(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        folded: &mut i32,
    ) -> SemanticMethod {
        *folded = 0;
        let Some(lookup) = lookup else {
            return method.clone();
        };

        let definitions = SemanticDefinitions::collect(method);
        let count = Cell::new(0i32);
        let context = method.method.declaring_type.clone();
        let rewritten = SemanticExpressionMap::map_method(method, &|expression| {
            let SemanticExpressionKind::Call {
                method: call_method,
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
            } = &expression.kind
            else {
                return expression;
            };
            if parameter_types.is_empty() {
                return expression;
            }

            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
            let mut changed = false;
            let limit = new_arguments.len().min(parameter_types.len());
            for index in 0..limit {
                let TypeConstraint::ManagedByRef {
                    ty: Some(wanted), ..
                } = &parameter_types[index]
                else {
                    continue;
                };
                let (root, offset) =
                    FrameAddresses::try_flatten(&new_arguments[index], &definitions, None, false);
                if let Some(field) =
                    Self::field_address_target(&root, offset, wanted, lookup, &context)
                {
                    new_arguments[index] = field;
                    count.set(count.get() + 1);
                    changed = true;
                }
            }

            if !changed {
                return expression;
            }
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: call_method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.clone(),
                    arguments: Arc::from(new_arguments),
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
        });
        *folded = count.get();
        if count.get() == 0 {
            method.clone()
        } else {
            rewritten
        }
    }

    fn field_address_target(
        root: &SemanticExpression,
        offset: i64,
        wanted: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        if !matches!(
            root.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }

        match &root.ty {
            TypeConstraint::ManagedValue { ty: holder, .. }
                if !(offset == 0 && TypeKey::same_definition(holder, wanted)) =>
            {
                Self::field_at(root, holder.clone(), offset, wanted, lookup, context, 0)
            }
            TypeConstraint::ManagedByRef {
                ty: Some(holder), ..
            } if !(offset == 0 && TypeKey::same_definition(holder, wanted))
                && lookup.is_value_type(holder, Some(context)) == Some(true) =>
            {
                let value_root = if matches!(root.kind, SemanticExpressionKind::Parameter { .. }) {
                    SemanticExpression {
                        kind: root.kind.clone(),
                        ty: TypeConstraint::ManagedValue {
                            ty: holder.clone(),
                            evidence: root.evidence.clone(),
                        },
                        evidence: root.evidence.clone(),
                    }
                } else {
                    root.clone()
                };
                Self::field_at(
                    &value_root,
                    holder.clone(),
                    offset,
                    wanted,
                    lookup,
                    context,
                    0,
                )
            }
            TypeConstraint::ManagedReference {
                ty: Some(holder), ..
            } if offset >= InstanceOffsetFields::OBJECT_HEADER => {
                Self::class_field_at(root, holder.clone(), offset, wanted, lookup, context)
            }
            _ => None,
        }
    }

    fn class_field_at(
        owner: &SemanticExpression,
        ty: TypeKey,
        offset: i64,
        wanted: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<SemanticExpression> {
        for field in lookup.instance_fields_at(&ty, offset, Some(context)) {
            if Self::field_matches_wanted(&field.ty, wanted) {
                return Some(field_expr(
                    field.key.clone(),
                    Some(owner.clone()),
                    false,
                    field.ty.clone(),
                    owner.evidence.clone(),
                ));
            }
        }

        if let Some(exact) = lookup.find_instance_field(&ty, offset, Some(context)) {
            if Self::field_matches_wanted(&exact.ty, wanted) {
                return Some(field_expr(
                    exact.key.clone(),
                    Some(owner.clone()),
                    false,
                    exact.ty.clone(),
                    owner.evidence.clone(),
                ));
            }

            if let TypeConstraint::ManagedValue { ty: inner, .. } = &exact.ty {
                let read = field_expr(
                    exact.key.clone(),
                    Some(owner.clone()),
                    false,
                    exact.ty.clone(),
                    owner.evidence.clone(),
                );
                return Self::field_at(&read, inner.clone(), 0, wanted, lookup, context, 1);
            }
        }

        if let Some((enclosing_field, field_start)) =
            lookup.find_enclosing_value_field(&ty, offset, Some(context))
            && let TypeConstraint::ManagedValue { ty: enclosing, .. } = &enclosing_field.ty
        {
            let read = field_expr(
                enclosing_field.key.clone(),
                Some(owner.clone()),
                false,
                enclosing_field.ty.clone(),
                owner.evidence.clone(),
            );
            return Self::field_at(
                &read,
                enclosing.clone(),
                offset - field_start,
                wanted,
                lookup,
                context,
                1,
            );
        }

        None
    }

    fn field_at(
        owner: &SemanticExpression,
        ty: TypeKey,
        offset: i64,
        wanted: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        depth: i32,
    ) -> Option<SemanticExpression> {
        if depth > 4 {
            return None;
        }
        let fields = lookup.value_type_instance_fields(&ty, Some(context))?;
        for field in fields.iter() {
            let field_offset = field.offset as i64;
            if offset < field_offset {
                continue;
            }

            if offset == field_offset && Self::field_matches_wanted(&field.ty, wanted) {
                return Some(field_expr(
                    field.key.clone(),
                    Some(owner.clone()),
                    false,
                    field.ty.clone(),
                    owner.evidence.clone(),
                ));
            }

            if let TypeConstraint::ManagedValue { ty: field_type, .. } = &field.ty
                && let Some(size) = lookup.unboxed_instance_size(field_type, Some(context))
                && offset < field_offset + size as i64
            {
                let read = field_expr(
                    field.key.clone(),
                    Some(owner.clone()),
                    false,
                    field.ty.clone(),
                    owner.evidence.clone(),
                );
                if let Some(nested) = Self::field_at(
                    &read,
                    field_type.clone(),
                    offset - field_offset,
                    wanted,
                    lookup,
                    context,
                    depth + 1,
                ) {
                    return Some(nested);
                }
            }
        }

        None
    }

    fn field_matches_wanted(field_type: &TypeConstraint, wanted: &TypeKey) -> bool {
        let system_name =
            |name: &str| wanted.namespace.as_ref() == "System" && wanted.name.as_ref() == name;
        match field_type {
            TypeConstraint::ManagedValue { ty: value, .. } => {
                TypeKey::same_definition(value, wanted)
            }
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => TypeKey::same_definition(reference, wanted),
            TypeConstraint::Enum { ty: enum_type, .. } => {
                TypeKey::same_definition(enum_type, wanted)
            }
            TypeConstraint::Integer { width: 1, .. } => system_name("Boolean"),
            TypeConstraint::Integer {
                width: 8,
                signedness: Signedness::Signed,
                ..
            } => system_name("SByte"),
            TypeConstraint::Integer {
                width: 8,
                signedness: Signedness::Unsigned,
                ..
            } => system_name("Byte"),
            TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Signed,
                ..
            } => system_name("Int16"),
            TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Unsigned,
                ..
            } => system_name("UInt16") || system_name("Char"),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                ..
            } => system_name("Int32"),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Unsigned,
                ..
            } => system_name("UInt32"),
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                ..
            } => system_name("Int64") || system_name("IntPtr"),
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unsigned,
                ..
            } => system_name("UInt64") || system_name("UIntPtr"),
            TypeConstraint::Float { width: 32, .. } => system_name("Single"),
            TypeConstraint::Float { width: 64, .. } => system_name("Double"),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_once(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        excluded: &HashSet<AddressKey>,
        reinitializations: &HashSet<SemanticStatement>,
    ) -> (
        StackByRefFoldingResult,
        IndexMap<AddressKey, i32>,
        HashSet<AddressKey>,
        HashSet<SemanticStatement>,
    ) {
        let mut slot_locals: IndexMap<AddressKey, i32> = IndexMap::new();
        let mut stale: HashSet<AddressKey> = HashSet::new();
        let mut observed: HashSet<SemanticStatement> = HashSet::new();
        let mut clock = Instant::now();
        let definitions = SemanticDefinitions::collect(method);
        Self::trace_by_ref("defs", &mut clock, method.blocks.len() as i32);
        let context = method.method.declaring_type.clone();
        let discovered: Vec<SlotSite> = Self::discover_slots(method, &definitions, lookup)
            .into_iter()
            .filter(|slot| !excluded.contains(&slot.start))
            .collect();
        let slots = Self::stored_types(method, &definitions, lookup, discovered);
        Self::trace_by_ref("discover", &mut clock, slots.len() as i32);
        // 没有栈槽时绝不能再 Rewrite：虚调用折完后表达式已经很大，
        // Field/Binary 的 with 会整树复制。就地 memcpy 仍要扫一遍 store。
        if slots.is_empty() {
            // 没有槽就没有 byref 改写。就地 memcpy 只在已认出的槽上有意义；
            // 晚趟再扫一遍 store 会顺着已内联的实参走进整棵调用树。
            Self::trace_by_ref("empty", &mut clock, 0);
            return (
                StackByRefFoldingResult {
                    method: method.clone(),
                    folded: 0,
                },
                slot_locals,
                stale,
                observed,
            );
        }

        let bound = Self::bind_replacements(method, &slots, &definitions, lookup);
        for (start, replacement) in &bound {
            if let SemanticExpressionKind::Local { id, .. } = &replacement.kind {
                slot_locals.insert(*start, *id);
            }
        }

        let replacements = SlotTable::new(bound, lookup, &context);
        Self::trace_by_ref("bind", &mut clock, replacements.len() as i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        let mut dropped_writes: Vec<(i32, i32, bool, SemanticStatement)> = Vec::new();
        let mut dropped_slots: IndexMap<SemanticStatement, (AddressKey, i64)> = IndexMap::new();
        let mut unfolded: Vec<(i32, usize, AddressKey, i32)> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            let mut copied: HashSet<(AddressKey, AddressKey)> = HashSet::new();
            let mut block_defs: Defs = IndexMap::new();
            let (cleared_emitted, cleared_dropped) =
                Self::cleared_parameters(block, &replacements, &definitions, lookup, &context);
            for (position, statement) in block.statements.iter().enumerate() {
                if let Some(whole) = cleared_emitted.get(&(position as i32)) {
                    folded += 1;
                    changed = true;
                    statements.push(whole.clone());
                    Self::remember_assign(statement, &mut block_defs);
                    continue;
                }

                if cleared_dropped.contains(&(position as i32)) {
                    folded += 1;
                    changed = true;
                    Self::remember_assign(statement, &mut block_defs);
                    continue;
                }

                if let Some((stored, dropped)) = Self::try_fold_store(
                    statement,
                    &replacements,
                    &definitions,
                    &block_defs,
                    &mut copied,
                    lookup,
                    &context,
                ) {
                    folded += 1;
                    changed = true;
                    // 被丢掉的那次写若在 reinitializations 里且写在槽起点：这一格换了主人，写成对槽局部的赋值。
                    let reinitialized: Option<(SemanticExpression, SemanticExpression)> = if dropped
                        && reinitializations.contains(statement)
                    {
                        Self::try_store_address(statement, &definitions, &block_defs).and_then(
                            |(address, value)| {
                                Self::try_slot(address, &replacements)
                                    .and_then(|(_, slot, at)| (at == 0).then_some((slot, value)))
                            },
                        )
                    } else {
                        None
                    };
                    if !dropped {
                        statements.push(stored);
                    } else if let Some((reinitialized_slot, reinitialized_value)) = reinitialized {
                        statements.push(SemanticStatement::new(
                            SemanticStatementKind::Assign {
                                target: Arc::new(reinitialized_slot),
                                value: Arc::new(reinitialized_value),
                            },
                            statement.evidence.clone(),
                        ));
                    } else if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind
                        && let Some((dropped_address, dropped_value)) =
                            Self::try_store_address(statement, &definitions, &block_defs)
                        && !Self::is_in_place_copy(
                            dropped_address,
                            &dropped_value,
                            &definitions,
                            &block_defs,
                        )
                        && let Some((dropped_key, dropped_slot, dropped_at)) =
                            Self::try_slot(dropped_address, &replacements)
                        && matches!(dropped_slot.kind, SemanticExpressionKind::Local { .. })
                    {
                        let slot_local = match &dropped_slot.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        let earlier = statements
                            .iter()
                            .any(|earlier_stmt| Self::mentions(earlier_stmt, slot_local));
                        dropped_writes.push((block.id, slot_local, earlier, statement.clone()));
                        dropped_slots.insert(statement.clone(), (dropped_key, dropped_at));
                    }

                    Self::remember_assign(statement, &mut block_defs);
                    continue;
                }

                if Self::is_write_barrier_to_slot(statement, &replacements, &definitions) {
                    folded += 1;
                    changed = true;
                    Self::remember_assign(statement, &mut block_defs);
                    continue;
                }

                // slots 非空时下面的 `slots.Count == 0` 分支不可达，照 C# 原样保留在跳过路径之后。
                let next =
                    Self::rewrite_statement(statement, &replacements, &definitions, &mut folded);
                changed |= next != *statement;
                // 落在槽上、却没收到槽局部上的写（写的不是槽里那种值）原样留在帧上：记下来，改写完看它到不到得了槽局部的读。
                if let SemanticStatementKind::StoreIntrinsic { name, .. } = &next.kind
                    && matches!(name.as_ref(), "store.compound" | "store.unknown")
                    && let Some((raw_address, _)) =
                        Self::try_store_address(&next, &definitions, &block_defs)
                    && let Some((raw_slot, raw_replacement, _)) =
                        Self::try_slot(raw_address, &replacements)
                    && let SemanticExpressionKind::Local { id: raw_local, .. } =
                        &raw_replacement.kind
                {
                    unfolded.push((block.id, statements.len(), raw_slot, *raw_local));
                }

                statements.push(next);
                Self::remember_assign(statement, &mut block_defs);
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

        Self::trace_by_ref("rewrite", &mut clock, folded);
        if folded > 0 && !unfolded.is_empty() {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            stale = Self::stale_slots(&blocks, &unfolded);
        }

        // 丢掉一次写（清零、整数）的前提是这格此刻还是初值：C# 局部本来就是 default。槽此前被访问过（同块在前，或从碰过它的块经控制流到得了）时，
        // 这格可能已经装着别的值——同一格帧先后借给两颗临时量，或者循环里重新初始化——丢掉它，后面读到的就成了先前那颗值。
        // game_10 UniTask WhenAnyPromise`6 续体：fp-32 先是 invoker 实参数组的一格（写结果缓冲的指针），后来装按引用交给元组构造的 int 0，
        // 那次写被当清零丢掉，`(0, result, …)` 成了 `(result, result, …)`（静默错码）。这样的槽和没收上去的写一样处理：排除后重做，留给按网拆帧格的趟。
        if folded > 0 && !dropped_writes.is_empty() {
            for (local, store) in Self::observed_dropped_writes(method, &rewritten, &dropped_writes)
            {
                let Some((dropped_key, dropped_relative)) = dropped_slots.get(&store) else {
                    continue;
                };
                // 从槽起点写的一颗值：这一格换了主人，写成对槽局部的赋值。写在槽中间的（只盖住一段）说不清是哪颗值的哪一段，槽作废。
                let is_unknown_store = matches!(
                    &store.kind,
                    SemanticStatementKind::StoreIntrinsic { name, arguments, .. }
                        if name.as_ref() == "store.unknown" && arguments.len() <= 3
                );
                if is_unknown_store && *dropped_relative == 0 {
                    observed.insert(store.clone());
                } else {
                    stale.insert(*dropped_key);
                }

                if trace_dropped_writes() {
                    eprintln!(
                        "[byref-zero] {}\t{}\t不是初值，槽作废\t{}",
                        method.method,
                        local,
                        SemanticDump::statement(&store)
                    );
                }
            }
        }

        (
            if folded == 0 {
                StackByRefFoldingResult {
                    method: method.clone(),
                    folded: 0,
                }
            } else {
                StackByRefFoldingResult {
                    method: SemanticReachability::keep_reachable(method, &rewritten),
                    folded,
                }
            },
            slot_locals,
            stale,
            observed,
        )
    }

    /// 槽的地址换成槽局部的前提是：这格帧上的每一次写都成了对槽局部的赋值。有一次写没收上去（写的不是槽里那种值，原样留在帧上），
    /// 它之后、槽局部被整颗另赋之前读槽局部的地方，二进制里读到的是这次写——同一段栈先后借给两颗值（编译器按生存期合并栈槽），
    /// 槽局部只是其中一颗。UniTask WeakDictionary.ToList：`[sp+224]` 先放 32 字节的 `entry.Value` 按地址交给
    /// `new KeyValuePair(key, value)`，后面两路又放 40 字节的 KeyValuePair 交给 `set_Item` / `Add`；槽按后一种定型，
    /// 前一次写留在帧上（随后当成没人读的写删掉），构造的实参成了那颗 KeyValuePair 局部自己（静默错码）。
    /// 这样的写到不了任何读（中间槽局部先被整颗另赋：那一格换了主人）时不碍事，照旧。
    fn stale_slots(
        blocks: &[SemanticBlock],
        unfolded: &[(i32, usize, AddressKey, i32)],
    ) -> HashSet<AddressKey> {
        let mut stale: HashSet<AddressKey> = HashSet::new();
        let by_id: IndexMap<i32, &SemanticBlock> =
            blocks.iter().map(|block| (block.id, block)).collect();
        for &(at, index, slot, local) in unfolded {
            if stale.contains(&slot) || !by_id.contains_key(&at) {
                continue;
            }

            let mut seen: HashSet<i32> = HashSet::new();
            let mut pending: Vec<(&SemanticBlock, usize)> = Vec::new();
            pending.push((by_id[&at], index + 1));
            while let Some((block, from)) = pending.pop() {
                let mut killed = false;
                for position in from..block.statements.len() {
                    if killed {
                        break;
                    }
                    let statement = &block.statements[position];
                    let assigned = matches!(
                        &statement.kind,
                        SemanticStatementKind::Assign { target, .. }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    );
                    let read = if assigned {
                        match &statement.kind {
                            SemanticStatementKind::Assign { value, .. } => {
                                SemanticExpressionWalk::all(Some(value)).iter().any(|expression| {
                                    matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                                })
                            }
                            _ => false,
                        }
                    } else {
                        Self::mentions(statement, local)
                    };
                    if read {
                        stale.insert(slot);
                        pending.clear();
                        killed = true;
                    } else if assigned {
                        killed = true;
                    }
                }

                if killed {
                    continue;
                }

                // 跳转表的目标不写在语句里：有间接分支的块按到得了每一块算。
                let successors: Vec<i32> = if block.statements.iter().any(|statement| {
                    matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
                }) {
                    by_id.keys().copied().collect()
                } else {
                    let mut next = SemanticReachability::statement_successors(block);
                    next.extend(block.exception_successors.iter().copied());
                    next
                };
                for successor in successors {
                    if seen.insert(successor)
                        && let Some(next_block) = by_id.get(&successor)
                    {
                        pending.push((*next_block, 0));
                    }
                }
            }
        }

        stale
    }

    /// IL2CPP_TRACE_BYREFZERO=1：槽上被丢掉的写（清零、整数、就地拷贝）之前有没有别的访问到得了它。丢写的前提是「这格此刻还是初值」；
    /// 同一块里前面、或者别的块经控制流（含回边）到得了这里的访问碰过这格时，丢掉的就可能是一次真的重新初始化
    /// （循环里的 `s = default`、同一格帧先后借给两颗临时量）。只报告，不改行为。
    fn mentions(statement: &SemanticStatement, local: i32) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
            })
    }

    /// 被丢掉的写里，之前有对同一槽的访问到得了它的那些（槽局部、原来那句写）。
    fn observed_dropped_writes(
        method: &SemanticMethod,
        rewritten: &IndexMap<i32, SemanticBlock>,
        dropped_writes: &[(i32, i32, bool, SemanticStatement)],
    ) -> Vec<(i32, SemanticStatement)> {
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone())
            })
            .collect();
        let mut successors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &blocks {
            let next = if block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            }) {
                blocks.iter().map(|other| other.id).collect()
            } else {
                let mut targets = SemanticReachability::statement_successors(block);
                targets.extend(block.exception_successors.iter().copied());
                targets
            };
            successors.insert(block.id, next);
        }

        fn reach(
            blocks: &[SemanticBlock],
            successors: &IndexMap<i32, Vec<i32>>,
            reached_from: &mut IndexMap<i32, HashSet<i32>>,
            local: i32,
        ) -> HashSet<i32> {
            if let Some(known) = reached_from.get(&local) {
                return known.clone();
            }

            // 从碰过这格的块出发、至少走一条边到得了的块。
            let mut seen: HashSet<i32> = HashSet::new();
            let mut pending: Vec<i32> = Vec::new();
            for source in blocks.iter().filter(|block| {
                block
                    .statements
                    .iter()
                    .any(|stmt| StackByRefFolding::mentions(stmt, local))
            }) {
                for next in &successors[&source.id] {
                    pending.push(*next);
                }
            }

            while let Some(id) = pending.pop() {
                if seen.insert(id)
                    && let Some(next) = successors.get(&id)
                {
                    for target in next {
                        pending.push(*target);
                    }
                }
            }

            reached_from.insert(local, seen.clone());
            seen
        }

        let mut reached_from: IndexMap<i32, HashSet<i32>> = IndexMap::new();
        let mut result = Vec::new();
        for (at, local, earlier_in_block, store) in dropped_writes {
            if *earlier_in_block
                || reach(&blocks, &successors, &mut reached_from, *local).contains(at)
            {
                result.push((*local, store.clone()));
            }
        }
        result
    }
}

// C# `private readonly record struct AddressKey(AddressKind Kind, int Id, long Offset)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AddressKey {
    kind: AddressKind,
    id: i32,
    offset: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AddressKind {
    Local,
    Parameter,
}

/// <summary>
/// 槽起点 → 替换成的局部，外加每个槽的体积（metadata 量得出时）。
/// 按地址找槽只能落在 `[起点, 起点 + 体积)` 之内：sret 结果槽后面紧挨着的
/// 临时拷贝不是「结果 + 24」，而是另一个槽。
/// </summary>
/// NOTE(port): C# 的 `WithoutByRefParameterSlots` 返回的普通字典没有 `SlotTable` 的
/// 体积表（`TrySlot` 的 `is SlotTable` 检查落空），Rust 里以 `plain` 构造（空体积表）等价。
#[derive(Clone, Debug)]
struct SlotTable {
    replacements: IndexMap<AddressKey, SemanticExpression>,
    sizes: IndexMap<AddressKey, i32>,
}

impl SlotTable {
    fn new(
        replacements: IndexMap<AddressKey, SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Self {
        let mut sizes: IndexMap<AddressKey, i32> = IndexMap::new();
        for (key, value) in &replacements {
            if let TypeConstraint::ManagedValue { ty: type_key, .. } = &value.ty
                && let Some(lookup) = lookup
                && let Some(size) = lookup.unboxed_instance_size(type_key, Some(context))
            {
                sizes.insert(*key, size);
            }
        }
        Self {
            replacements,
            sizes,
        }
    }

    fn plain(replacements: IndexMap<AddressKey, SemanticExpression>) -> Self {
        Self {
            replacements,
            sizes: IndexMap::new(),
        }
    }

    fn covers(&self, start: &AddressKey, offset: i64) -> bool {
        match self.sizes.get(start) {
            None => true,
            Some(size) => offset - start.offset < *size as i64,
        }
    }

    fn size_at(&self, start: &AddressKey) -> Option<i32> {
        self.sizes.get(start).copied()
    }

    fn get(&self, key: &AddressKey) -> Option<&SemanticExpression> {
        self.replacements.get(key)
    }

    fn keys(&self) -> impl Iterator<Item = &AddressKey> {
        self.replacements.keys()
    }

    fn iter(&self) -> impl Iterator<Item = (&AddressKey, &SemanticExpression)> {
        self.replacements.iter()
    }

    fn len(&self) -> usize {
        self.replacements.len()
    }
}

/// C# `new SemanticExpression.Field(key, owner, false, ty, owner.Evidence)` 的所有权形状。
fn field_expr(
    key: FieldKey,
    receiver: Option<SemanticExpression>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Field {
            key,
            receiver: receiver.map(Arc::new),
            is_static,
        },
        ty,
        evidence,
    )
}

// C# `private sealed record SlotSite(AddressKey Start, TypeKey Type, ByRefDirection Direction)`。
#[derive(Clone, Debug)]
struct SlotSite {
    start: AddressKey,
    ty: TypeKey,
    direction: ByRefDirection,
}

impl StackByRefFolding {
    /// 槽的类型取自被调方的形参或接收者；当该类型仍是开着的类型形参（完全共享的被调方按指针收它的 `T`），
    /// 或是未带类型实参的泛型定义（例如 `UniTask`1.Awaiter::get_IsCompleted` 先登记了开放定义 `UniTask`1.Awaiter`，
    /// 而槽上真正写入的是带实参的 `UniTask`1.Awaiter<ValueTuple<IUIScreen<T>, bool>>`）时，
    /// 按槽起点写入的同定义构造值类型把槽精确化——否则后续字段展开会落到开放定义布局（导致 `result.Item2@16` 被错解成 `token@16`）。
    fn stored_types(
        method: &SemanticMethod,
        definitions: &Defs,
        lookup: Option<&dyn IInstanceFieldLookup>,
        slots: Vec<SlotSite>,
    ) -> Vec<SlotSite> {
        let declaring = &method.method.declaring_type;
        let is_open_key = |key: &TypeKey| {
            FactDbSemanticAdapters::is_bare_type_parameter(key)
                && lookup.is_none_or(|l| l.is_value_type(key, Some(declaring)).is_none())
        };
        let is_open =
            |slot: &SlotSite| slot.start.kind == AddressKind::Local && is_open_key(&slot.ty);
        let can_refine_from_store = |slot: &SlotSite| {
            slot.start.kind == AddressKind::Local
                && !is_open_key(&slot.ty)
                && !Self::is_primitive_system_type(&slot.ty)
        };

        if !slots
            .iter()
            .any(|slot| is_open(slot) || can_refine_from_store(slot))
        {
            return slots;
        }

        let none: Defs = IndexMap::new();
        let mut open_stored: IndexMap<AddressKey, Vec<TypeKey>> = IndexMap::new();
        let mut constructed_stored: IndexMap<AddressKey, Vec<TypeKey>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let is_store = matches!(
                &statement.kind,
                SemanticStatementKind::StoreIntrinsic { name, .. }
                    if matches!(name.as_ref(), "store.unknown" | "store.compound")
            );
            if !is_store {
                continue;
            }
            let Some((address, value)) = Self::try_store_address(statement, definitions, &none)
            else {
                continue;
            };
            let Some(slot_index) = slots.iter().position(|item| item.start == address) else {
                continue;
            };
            let slot = &slots[slot_index];
            let store_name_is_unknown = matches!(
                &statement.kind,
                SemanticStatementKind::StoreIntrinsic { name, .. } if name.as_ref() == "store.unknown"
            );
            if is_open(slot) && store_name_is_unknown {
                let types = open_stored.entry(address).or_default();
                // 写进来的不是一颗定了型的值（清零、标量、还开着的 T）：记一个空键，这格就不按写进去的值定型。
                let written = match &value.ty {
                    TypeConstraint::ManagedValue { ty: written, .. } if !is_open_key(written) => {
                        written.clone()
                    }
                    _ => TypeKey::default(),
                };
                types.push(written);
            } else if can_refine_from_store(slot)
                && let TypeConstraint::ManagedValue { ty: written, .. } = &value.ty
                && Self::is_more_specific_slot_type(written, &slot.ty)
            {
                constructed_stored
                    .entry(address)
                    .or_default()
                    .push(written.clone());
            }
        }

        slots
            .into_iter()
            .map(|slot| {
                if is_open(&slot)
                    && let Some(types) = open_stored.get(&slot.start)
                    && !types.is_empty()
                    && types.iter().all(|ty| ty == &types[0])
                    && !types[0].name.is_empty()
                {
                    return SlotSite {
                        start: slot.start,
                        ty: types[0].clone(),
                        direction: slot.direction,
                    };
                }

                if can_refine_from_store(&slot)
                    && let Some(refined) = constructed_stored.get(&slot.start)
                    && !refined.is_empty()
                {
                    let mut best = refined[0].clone();
                    for candidate in refined.iter().skip(1) {
                        if Self::is_more_specific_slot_type(candidate, &best) {
                            best = candidate.clone();
                        }
                    }
                    return SlotSite {
                        start: slot.start,
                        ty: best,
                        direction: slot.direction,
                    };
                }

                slot
            })
            .collect()
    }

    fn add_or_upgrade_slot(found: &mut IndexMap<AddressKey, SlotSite>, candidate: SlotSite) {
        match found.get_mut(&candidate.start) {
            None => {
                found.insert(candidate.start, candidate);
            }
            Some(existing) => {
                if Self::is_more_specific_slot_type(&candidate.ty, &existing.ty) {
                    existing.ty = candidate.ty;
                }
            }
        }
    }

    /// 同一栈槽在不同调用点 / 写入处出现多种类型标注时，优先采用更精确的类型：
    /// 1. 裸类型形参（`T`）升级为具体或构造类型；
    /// 2. 未构造泛型定义（`UniTask`1.Awaiter`）升级为同一定义的构造实例（`UniTask`1.Awaiter<ValueTuple<...>>`）；
    /// 3. 同定义的两个构造实例之间，优先采用未把实参擦除成 `System.Object` 的那一份（例如 `IUIScreen<T>` 优于 `object`）。
    fn is_more_specific_slot_type(candidate: &TypeKey, existing: &TypeKey) -> bool {
        if candidate.name.is_empty() || candidate == existing {
            return false;
        }

        if FactDbSemanticAdapters::is_bare_type_parameter(existing)
            && !FactDbSemanticAdapters::is_bare_type_parameter(candidate)
        {
            return true;
        }

        let cand_norm = PrintedGenericTypeKeys::normalize(candidate.clone());
        let exist_norm = PrintedGenericTypeKeys::normalize(existing.clone());
        if !Self::same_slot_generic_definition(&cand_norm, &exist_norm) {
            return false;
        }

        if cand_norm.is_constructed() && !exist_norm.is_constructed() {
            return true;
        }

        if cand_norm.is_constructed() && exist_norm.is_constructed() {
            return Self::erased_object_count(&cand_norm, 0)
                < Self::erased_object_count(&exist_norm, 0);
        }

        false
    }

    fn same_slot_generic_definition(a: &TypeKey, b: &TypeKey) -> bool {
        if TypeKey::same_definition(a, b) {
            return true;
        }

        // 处理 script.json 嵌套写法 `UniTask.Awaiter<...>` 与 metadata 定义 `UniTask`1.Awaiter` 的对齐。
        fn strip_outer_arities(name: &str) -> String {
            name.split('.')
                .map(|part| PrintedGenericTypeKeys::strip_arity(part))
                .collect::<Vec<_>>()
                .join(".")
        }
        let a_name = strip_outer_arities(&a.definition().name);
        let b_name = strip_outer_arities(&b.definition().name);
        a.namespace == b.namespace && a_name == b_name
    }

    fn erased_object_count(key: &TypeKey, depth: i32) -> i32 {
        if depth > 8 {
            return 0;
        }

        if !key.is_constructed() {
            return if key.name.as_ref() == "Object"
                && (key.namespace.is_empty() || key.namespace.as_ref() == "System")
            {
                1
            } else {
                0
            };
        }

        key.arguments()
            .iter()
            .map(|arg| Self::erased_object_count(arg, depth + 1))
            .sum()
    }

    fn discover_slots(
        method: &SemanticMethod,
        definitions: &Defs,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Vec<SlotSite> {
        let mut found: IndexMap<AddressKey, SlotSite> = IndexMap::new();
        for parameter in method.parameters.iter() {
            let Some(index) = Self::parameter_index(parameter) else {
                continue;
            };
            if let TypeConstraint::ManagedByRef {
                ty: Some(by_ref_type),
                direction,
                ..
            } = &parameter.ty
            {
                if !Self::is_excluded_system_type(by_ref_type) {
                    let start = AddressKey {
                        kind: AddressKind::Parameter,
                        id: index,
                        offset: 0,
                    };
                    found.insert(
                        start,
                        SlotSite {
                            start,
                            ty: by_ref_type.clone(),
                            direction: *direction,
                        },
                    );
                }
            } else if let TypeConstraint::ManagedValue { ty, .. } = &parameter.ty
                && !Self::is_excluded_system_type(ty)
            {
                let start = AddressKey {
                    kind: AddressKind::Parameter,
                    id: index,
                    offset: 0,
                };
                found.insert(
                    start,
                    SlotSite {
                        start,
                        ty: ty.clone(),
                        direction: ByRefDirection::Out,
                    },
                );
            }
        }

        let host_type_parameters = PrintedGenericTypeKeys::type_parameters_in_scope(&method.method);
        for call in Self::for_each_call(method) {
            let SemanticExpressionKind::Call {
                method: call_method,
                display_name: _,
                receiver: _,
                arguments,
                parameter_types,
                usage_instance,
                ..
            } = &call.kind
            else {
                unreachable!()
            };
            if !parameter_types.is_empty() {
                // 形参还开着（被调方自己的 `ref T`）、调用带着 usage 说的实例：这一格的类型就是实例上的那个形参
                // （`AwaitUnsafeOnCompleted<UniTask<bool>.Awaiter, …>(ref awaiter, …)`）。签名定型那一趟还没轮到，这里先按实例问一次，
                // 这格一上来就按它的类型、体积铸成一颗局部——晚了的话帧变量恢复先按写进去的值给它另定一颗（`UniTask<bool>`），一格两个变量。
                let mut declared: Vec<TypeConstraint> = parameter_types.to_vec();
                // 实例有两处记法：usage 的 MethodSpec（UsageInstance），或者方法键上已经带着的方法类型实参（RGCTX 里取的 MethodInfo：
                // `builder.Start<<M>d__N<T>>(ref stateMachine)`）。
                // NOTE(port): C# 的 `lookup is IMethodReturnTypeLookup` 降级——Rust 的
                // `IInstanceFieldLookup` trait 本就带这两个方法（默认实现为空），直接调用等价。
                let instance = usage_instance.clone().or_else(|| {
                    call_method
                        .as_ref()
                        .filter(|candidate| candidate.is_constructed())
                        .cloned()
                });
                if let (Some(instance), Some(lookup)) = (&instance, lookup)
                    && declared
                        .iter()
                        .any(|parameter| Self::open_parameter(parameter).is_some())
                    && let Some(closed) = lookup
                        .method_parameter_types(instance)
                        .or_else(|| lookup.method_parameter_types_in_scope(instance))
                    && closed.len() == declared.len()
                {
                    let closed: Vec<TypeConstraint> = closed.to_vec();
                    // 开着的形参不只有 `ref T` 一种写法：完全共享的被调方按指针收它的 T，规范签名里那一格是对 T 的引用。实例说那一格是个具体类型时
                    // 照实例的来（`new ValueTuple<T[], int>(array, count)` 的第二格是一颗 int 临时量：标量不是这里的槽，留给后面按到达的写取值；
                    // 具体的结构体就按它铸）——T1 是被调方的形参名，在宿主里没有意义，照它铸的局部量不出体积、声明也写不出来
                    // （UniTask ArrayUtil.Materialize：元组的第二格成了从没赋过值的 `T1 t1`）。实例上仍是类型形参的那几格照旧。
                    let any_bare_by_ref = declared.iter().any(|parameter| {
                        matches!(
                            parameter,
                            TypeConstraint::ManagedByRef { ty: Some(open), .. }
                                if FactDbSemanticAdapters::is_bare_type_parameter(open)
                        )
                    });
                    declared = if any_bare_by_ref {
                        closed
                    } else {
                        declared
                            .into_iter()
                            .zip(closed)
                            .map(|(parameter, closed_item)| {
                                if Self::open_parameter(&parameter).is_some()
                                    && Self::open_parameter(&closed_item).is_none()
                                    && !matches!(
                                        closed_item,
                                        TypeConstraint::Unknown { .. }
                                            | TypeConstraint::Conflict { .. }
                                    )
                                {
                                    closed_item
                                } else {
                                    parameter
                                }
                            })
                            .collect()
                    };
                }

                Self::collect_parameter_slots(
                    arguments,
                    &declared,
                    definitions,
                    host_type_parameters,
                    &mut found,
                    false,
                );
            }

            // AAPCS64 / il2cpp：值类型实例方法的 this 就是槽地址本身
            // （`add x0, sp, #off`），类方法会先 `ldr` 出对象指针。任意游戏的
            // foreach 枚举器、栈上 RaycastHit.GetXxx、自定义 struct 方法都是
            // 这个形状，不看类型名。
            if let Some((address, ty)) = Self::try_instance_this_slot(&call, definitions) {
                Self::add_or_upgrade_slot(
                    &mut found,
                    SlotSite {
                        start: address,
                        ty,
                        direction: ByRefDirection::Ref,
                    },
                );
            }

            // List<T>.Add / AddWithResize：T 是宽值类型时实参是栈槽地址（或对槽
            // 的 load.compound）。源码是 `list.Add(new T { ... })`，字段写在槽上。
            if let Some((address, ty)) = Self::try_list_value_type_add_slot(&call, definitions) {
                Self::add_or_upgrade_slot(
                    &mut found,
                    SlotSite {
                        start: address,
                        ty,
                        direction: ByRefDirection::Ref,
                    },
                );
            }

            // List<T>.get_Item：T 大于 16 字节时走 sret，结果写在调用方栈槽。
            // 源码是 `T c = list[i]`，随后的 load(slot, off) 才是字段。
            if let Some((address, ty)) = Self::try_list_get_item_slot(&call, definitions) {
                Self::add_or_upgrade_slot(
                    &mut found,
                    SlotSite {
                        start: address,
                        ty,
                        direction: ByRefDirection::Out,
                    },
                );
            }
        }

        // 构造函数 `new T(in/ref/out ...)` 与普通调用遵循相同的 byref 传参协议（仅限 ManagedByRef，避免误捕值类型构造实参）。
        for created in Self::for_each_new_object(method) {
            let SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } = &created.kind
            else {
                unreachable!()
            };
            if !parameter_types.is_empty() {
                Self::collect_parameter_slots(
                    arguments,
                    parameter_types,
                    definitions,
                    host_type_parameters,
                    &mut found,
                    true,
                );
            }
        }

        found.into_values().collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_parameter_slots(
        arguments: &[SemanticExpression],
        declared: &[TypeConstraint],
        definitions: &Defs,
        host_type_parameters: bool,
        found: &mut IndexMap<AddressKey, SlotSite>,
        by_ref_only: bool,
    ) {
        let count = arguments.len().min(declared.len());
        for index in 0..count {
            if by_ref_only && !matches!(declared[index], TypeConstraint::ManagedByRef { .. }) {
                continue;
            }

            let Some((ty, direction)) =
                Self::try_slot_type(&declared[index], &arguments[index], definitions)
            else {
                continue;
            };
            if !host_type_parameters && FactDbSemanticAdapters::is_bare_type_parameter(&ty) {
                continue;
            }
            if Self::is_instance_object_field_address(&arguments[index], definitions) {
                continue;
            }
            let Some(address) = Self::try_canonical_address(&arguments[index], definitions, None)
            else {
                continue;
            };
            if address.kind == AddressKind::Parameter && address.offset != 0 {
                continue;
            }
            if Self::is_dynamic_stack_slot(address, definitions) {
                continue;
            }

            Self::add_or_upgrade_slot(
                found,
                SlotSite {
                    start: address,
                    ty,
                    direction,
                },
            );
        }
    }

    fn for_each_new_object(method: &SemanticMethod) -> Vec<SemanticExpression> {
        Self::collect_expressions(method, |expression| {
            matches!(expression.kind, SemanticExpressionKind::NewObject { .. })
        })
    }

    fn for_each_call(method: &SemanticMethod) -> Vec<SemanticExpression> {
        Self::collect_expressions(method, |expression| {
            matches!(expression.kind, SemanticExpressionKind::Call { .. })
        })
    }

    /// C# `ForEachCall` / `ForEachNewObject`：每条语句先 `PushRoots`，再用同一栈
    /// 深度优先弹出（`PushChildren` 入栈），命中节点按弹出序收集（同一遍历序）。
    fn collect_expressions(
        method: &SemanticMethod,
        matches_kind: impl Fn(&SemanticExpression) -> bool,
    ) -> Vec<SemanticExpression> {
        let mut result = Vec::new();
        let mut pending: Vec<SemanticExpression> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            Self::push_roots(statement, &mut pending);
            while let Some(expression) = pending.pop() {
                if matches_kind(&expression) {
                    result.push(expression.clone());
                }
                Self::push_children(&expression, &mut pending);
            }
        }
        result
    }

    fn push_roots(statement: &SemanticStatement, pending: &mut Vec<SemanticExpression>) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                pending.push((**target).clone());
                pending.push((**value).clone());
            }
            SemanticStatementKind::Expression { value } => {
                pending.push((**value).clone());
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                pending.push((**value).clone());
            }
            SemanticStatementKind::Throw { value, .. } => {
                pending.push((**value).clone());
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    pending.push(argument.clone());
                }
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                pending.push((**condition).clone());
            }
            SemanticStatementKind::IndirectBranch { target } => {
                pending.push((**target).clone());
            }
            _ => {}
        }
    }

    fn push_children(expression: &SemanticExpression, pending: &mut Vec<SemanticExpression>) {
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                pending.push((**receiver).clone());
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                pending.push((**left).clone());
                pending.push((**right).clone());
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                pending.push((**operand).clone());
            }
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    pending.push((**receiver).clone());
                }
                if let Some(structure_return) = structure_return {
                    pending.push((**structure_return).clone());
                }
                for argument in arguments.iter() {
                    pending.push(argument.clone());
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    pending.push(argument.clone());
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    pending.push(argument.clone());
                }
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                pending.push((**length).clone());
                for operand in extra_lengths.iter() {
                    pending.push(operand.clone());
                }
                for operand in elements.iter() {
                    pending.push(operand.clone());
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                for body in expression.body_statements() {
                    Self::push_roots(body, pending);
                }
            }
            SemanticExpressionKind::Await { expression } => {
                pending.push((**expression).clone());
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                pending.push((**array).clone());
                pending.push((**index).clone());
                if let Some(trailing) = second {
                    pending.push((**trailing).clone());
                }
            }
            _ => {}
        }
    }

    fn trace_by_ref(name: &str, clock: &mut Instant, extra: i32) {
        if crate::cached_env!("IL2CPP_TRACE_PHASES") != Some("1") {
            return;
        }

        eprintln!(
            "[semantic byref.{}] {}ms extra={}",
            name,
            clock.elapsed().as_millis(),
            extra
        );
        *clock = Instant::now();
    }

    fn try_instance_this_slot(
        call: &SemanticExpression,
        definitions: &Defs,
    ) -> Option<(AddressKey, TypeKey)> {
        let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: Some(call_method),
            ..
        } = &call.kind
        else {
            return None;
        };
        let declaring = &call_method.declaring_type;
        if declaring.name.is_empty()
            || Self::is_primitive_system_type(declaring)
            || Self::is_interface_dispatch_name(declaring)
            || !Self::is_value_type_this_address(receiver, definitions)
            // `&display.hit` 上调 RaycastHit.get_point：那是堆对象里的字段，字段地址折叠会收成 display.hit，不是栈槽。
            || Self::is_instance_object_field_address(receiver, definitions)
        {
            return None;
        }
        let address = Self::try_canonical_address(receiver, definitions, None)?;
        if Self::is_dynamic_stack_slot(address, definitions) {
            return None;
        }

        let ty = SharedGenericUseFolding::concrete_witness(Some(declaring))
            .unwrap_or_else(|| declaring.clone());
        if ty.name.is_empty() {
            return None;
        }
        Some((address, ty))
    }

    /// il2cpp 对大于寄存器的 T 是 `memcpy(_items[i], &slot, sizeof(T))`
    /// 或 `AddWithResize(&slot)`。折成 `Add` 之后实参仍是帧上的槽。
    /// 只认已经收成的 `Add`，避免抢在菱形折叠前面把 `AddWithResize`
    /// 的栈地址收成局部。也不把 `List<Material>.Add(mat)` 当成槽。
    fn try_list_value_type_add_slot(
        call: &SemanticExpression,
        definitions: &Defs,
    ) -> Option<(AddressKey, TypeKey)> {
        let SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        if display_name.as_ref() != "Add"
            || arguments.is_empty()
            || matches!(arguments[0].ty, TypeConstraint::ManagedReference { .. })
        {
            return None;
        }
        let ty = Self::try_list_element_type(call)?;
        if Self::is_primitive_system_type(&ty) {
            return None;
        }

        // 不要走 TryCanonicalAddress 的 Deref：帧分配会变成 live-in - N，
        // 槽就被绑到整帧指针上。绑分配出来的那个局部，装箱头由字段折叠 -16。
        let id = Self::try_frame_allocated_argument(&arguments[0], definitions)?;
        let address = AddressKey {
            kind: AddressKind::Local,
            id,
            offset: 0,
        };
        if Self::is_dynamic_stack_slot(address, definitions) {
            return None;
        }
        Some((address, ty))
    }

    /// 完全共享体里按运行期大小 `alloca` 开出的动态栈块（`sp' = sp - ((size + 15) & ~15)`）归 `FullySharedValueFolding` 统一处理；
    /// 提前收成局部会把下游 `alloca` 链折断成「局部 - 大小」，导致整个共享值模型放弃。
    fn is_dynamic_stack_slot(address: AddressKey, definitions: &Defs) -> bool {
        address.kind == AddressKind::Local
            && definitions.get(&address.id).is_some_and(|definition| {
                FullySharedValueFolding::is_dynamic_stack_allocation_with(definition, definitions)
            })
    }

    /// 大于 16 字节的 T，`get_Item` 走 sret：x8 是调用方栈上的结果槽。
    /// 绑定那个位移，不要抹成整帧 0，否则和同帧别的槽叠在一起。
    /// 不能凭「方法里只有一块帧槽」去猜——同一帧上还有 Clear / 溢出副本。
    fn try_list_get_item_slot(
        call: &SemanticExpression,
        definitions: &Defs,
    ) -> Option<(AddressKey, TypeKey)> {
        let SemanticExpressionKind::Call {
            display_name,
            structure_return: Some(slot),
            ..
        } = &call.kind
        else {
            return None;
        };
        if display_name.as_ref() != "get_Item"
            || matches!(call.ty, TypeConstraint::ManagedReference { .. })
        {
            return None;
        }
        let ty = Self::try_list_element_type(call)?;
        if Self::is_primitive_system_type(&ty) {
            return None;
        }
        let address = Self::try_canonical_address(slot, definitions, None)?;
        if address.kind != AddressKind::Local {
            return None;
        }

        // 按运行期类型大小 alloca 出来的块（完全共享体里 sizeof 随 T 变的 Change<T>、UniTask<T>）归完全共享的值模型：
        // 在这里收成局部，alloca 链上它后面几块的地址就成了「局部 - 大小」，值模型认不出链（Mirror SyncList.OnSerializeDelta）。
        let definition = definitions.get(&address.id)?;
        let is_frame_binary = matches!(
            &definition.kind,
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
        );
        if !FullySharedValueFolding::is_dynamic_stack_allocation_with(definition, definitions)
            && (FramePointerAddressFolding::is_lost_stack_allocation(definition)
                || FramePointerAddressFolding::is_frame_address(definition)
                || is_frame_binary)
        {
            Some((address, ty))
        } else {
            None
        }
    }

    fn try_frame_allocated_argument(
        expression: &SemanticExpression,
        definitions: &Defs,
    ) -> Option<i32> {
        let mut current = expression.clone();
        for _depth in 0..6 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                let id = *id;
                let definition_arc = definitions.get(&id)?;
                let definition = (**definition_arc).clone();
                if FramePointerAddressFolding::is_lost_stack_allocation(&definition) {
                    return Some(id);
                }
                if matches!(definition.kind, SemanticExpressionKind::Local { .. }) {
                    current = definition;
                    continue;
                }
                if matches!(
                    &definition.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "load.compound" | "load.unknown" | "ptr.add" | "arm64.add")
                ) {
                    current = definition;
                    continue;
                }
                if matches!(
                    &definition.kind,
                    SemanticExpressionKind::Binary { operator, .. }
                        if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                ) && let SemanticExpressionKind::Binary { left, right, .. } = &definition.kind
                    && (SemanticConstants::try_int64(left).is_some()
                        || SemanticConstants::try_int64(right).is_some())
                    && !FramePointerAddressFolding::is_lost_stack_allocation(&definition)
                {
                    current = definition;
                    continue;
                }
                return None;
            }

            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                && (SemanticConstants::try_int64(right).is_some()
                    || SemanticConstants::try_int64(left).is_some())
            {
                current = if SemanticConstants::try_int64(right).is_some() {
                    (**left).clone()
                } else {
                    (**right).clone()
                };
                continue;
            }

            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(
                    name.as_ref(),
                    "load.compound" | "load.unknown" | "ptr.add" | "arm64.add"
                )
                && !arguments.is_empty()
            {
                current = arguments[0].clone();
                continue;
            }

            return None;
        }

        None
    }

    fn try_list_element_type(call: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method, receiver, ..
        } = &call.kind
        else {
            return None;
        };
        if let Some(call_method) = method {
            let declaring = &call_method.declaring_type;
            if Self::is_generic_list(declaring) && declaring.arguments().len() == 1 {
                let element = declaring.arguments()[0].clone();
                if !element.name.is_empty() {
                    return Some(element);
                }
            }
        }

        if let Some(receiver) = receiver
            && let Some(receiver_type) = Self::type_key_of(&receiver.ty)
            && Self::is_generic_list(&receiver_type)
            && receiver_type.arguments().len() == 1
        {
            let element = receiver_type.arguments()[0].clone();
            if !element.name.is_empty() {
                return Some(element);
            }
        }

        None
    }

    fn is_generic_list(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System.Collections.Generic" && ty.name.starts_with("List`")
    }

    fn type_key_of(constraint: &TypeConstraint) -> Option<TypeKey> {
        match constraint {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// 形参的类型是被调方自己的类型形参（按引用、按值、或规范签名里对它的引用）时给出那个形参名。
    fn open_parameter(parameter: &TypeConstraint) -> Option<TypeKey> {
        let key = match parameter {
            TypeConstraint::ManagedByRef {
                ty: Some(referent), ..
            } => Some(referent.clone()),
            _ => Self::type_key_of(parameter),
        }?;
        FactDbSemanticAdapters::is_bare_type_parameter(&key).then_some(key)
    }

    /// 值类型 this：接收者是栈槽或 `sp+off`。类方法 this 在 IR 里是
    /// 对象指针（未定型整数局部、或 `load.*(obj)`），不能收成槽——
    /// 虚调用折完后几乎每个实例调用都长这样，2020–6000 都是。
    fn is_value_type_this_address(expression: &SemanticExpression, definitions: &Defs) -> bool {
        Self::is_stack_or_frame_address(expression, definitions)
    }

    fn is_primitive_system_type(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && matches!(
                ty.name.as_ref(),
                "Boolean"
                    | "Byte"
                    | "SByte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
                    | "Char"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Void"
                    | "Object"
                    | "String"
                    | "ValueType"
                    | "Enum"
                    | "TypedReference"
            )
    }

    fn is_interface_dispatch_name(ty: &TypeKey) -> bool {
        matches!(
            ty.name.as_ref(),
            "IEnumerator" | "IEnumerator`1" | "IDisposable" | "IEnumerable" | "IEnumerable`1"
        )
    }

    fn try_slot_type(
        declared: &TypeConstraint,
        argument: &SemanticExpression,
        definitions: &Defs,
    ) -> Option<(TypeKey, ByRefDirection)> {
        // 已经收成值的局部/形参不是地址。后一趟再看见 `out Hit` 形参配上 Hit 实参，
        // 会把那个值又当成新槽，多出一份 default 和半截拷贝。
        if matches!(argument.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }

        // 引用类型的 ref / out（`out List<T> items`）：帧变量恢复已经把栈槽换成了那个引用变量本身，实参就是它，不是槽地址；
        // 当成值类型槽会另铸一颗 `val List` 局部。未定型的 ManagedReference（如 `load.compound` 读回的 `ReadOnlySpan<T>`
        // 首字段指针）或经 `load.unknown` / `load.compound` / `load.compound_part` 读出的指针只要不是栈/帧地址同样不是栈槽，
        // 不能为 `ref`/`out` 另铸一颗未定义的局部（否则会截断内联本地函数里从参数结构体读出的 `out` 槽地址）。
        if matches!(declared, TypeConstraint::ManagedByRef { .. }) {
            let reference_not_slot = match &argument.ty {
                TypeConstraint::ManagedReference { ty: Some(_), .. } => true,
                TypeConstraint::ManagedReference { ty: None, .. } => {
                    !Self::is_stack_or_frame_address(argument, definitions)
                }
                _ => false,
            };
            let deref_is_load = matches!(
                Self::sem_deref(argument, definitions).kind,
                SemanticExpressionKind::RuntimeIntrinsic { ref name, .. }
                    if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part")
            );
            if reference_not_slot || deref_is_load {
                return None;
            }
        }

        // 帧变量恢复已把 `ref minX` 的槽换成了那个变量本身（float / 窄整数 / bool 局部）：AAPCS64 的地址是 64 位，
        // 更窄的标量装不下地址，不是槽。当成槽会另铸一个局部，只换到读、换不到前面的初始化（`minX = float.PositiveInfinity`）。
        if matches!(&argument.ty, TypeConstraint::Float { .. })
            || matches!(&argument.ty, TypeConstraint::Integer { width, .. } if *width > 0 && *width < 64)
        {
            return None;
        }

        if let TypeConstraint::ManagedByRef {
            ty: Some(by_ref_type),
            direction,
            ..
        } = declared
        {
            return Some((by_ref_type.clone(), *direction));
        }

        // metadata 没标 byref 时，大结构体仍按指针传。实参必须是帧/栈地址，
        // 不能只凭「整数/未知」——虚调用折完后普通对象实参也是未定型整数。
        if let TypeConstraint::ManagedValue { ty: value_type, .. } = declared
            && !Self::is_excluded_system_type(value_type)
            && Self::is_stack_or_frame_address(argument, definitions)
        {
            return Some((value_type.clone(), ByRefDirection::Ref));
        }

        // script 的 C++ 签名把 `out Hit` 写成 `Hit_o*`，会落成 ManagedReference。
        // 只在实参是栈槽地址时才收，免得把普通对象指针当成结构体槽。
        if let TypeConstraint::ManagedReference {
            ty: Some(reference_type),
            ..
        } = declared
            && !Self::is_excluded_system_type(reference_type)
            && Self::is_stack_address(argument, definitions)
        {
            return Some((reference_type.clone(), ByRefDirection::Out));
        }

        None
    }

    /// 只排除 `System` 下的标量基元与核心引用根类（`Int32`/`Object`/`String` 等），
    /// 允许 `Decimal`、`Guid`、`DateTime`、`TimeSpan`、`ValueTuple`、`Span`、`Nullable` 等标准结构体正常按栈槽折叠。
    fn is_excluded_system_type(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && matches!(
                ty.name.as_ref(),
                "Void"
                    | "Object"
                    | "String"
                    | "ValueType"
                    | "Enum"
                    | "Boolean"
                    | "Char"
                    | "SByte"
                    | "Byte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Array"
                    | "Delegate"
                    | "MulticastDelegate"
                    | "Exception"
                    | "Type"
                    | "RuntimeTypeHandle"
                    | "RuntimeFieldHandle"
                    | "RuntimeMethodHandle"
            )
    }

    /// 类方法的 `this+field` 是实例字段地址（`out this.pressLocalPos`），
    /// 不是栈上的值类型槽。AAPCS64 的 out 结构体才走 `sp+off`。
    /// 若把对象位移收成新局部，后面的字段写回就丢了。
    /// NOTE(port): C# 尾句还有 `definition is RuntimeIntrinsic { Operation: ObjectNew }` 一支；
    /// Rust 的 `RuntimeIntrinsic` 没有 `Operation` 字段（见 core 的 TODO(port)），该子句无法表达，省略。
    fn is_instance_object_field_address(
        expression: &SemanticExpression,
        definitions: &Defs,
    ) -> bool {
        let mut current = Self::sem_deref(expression, definitions);
        let mut offset = 0i64;
        for _depth in 0..6 {
            current = Self::sem_deref(&current, definitions);
            match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                    && Self::try_constant(right).is_some() =>
                {
                    let extra = Self::try_constant(right).unwrap();
                    offset += if matches!(operator.as_ref(), "-" | "sub") {
                        -extra
                    } else {
                        extra
                    };
                    current = (**left).clone();
                    continue;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add")
                    && Self::try_constant(left).is_some() =>
                {
                    offset += Self::try_constant(left).unwrap();
                    current = (**right).clone();
                    continue;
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
                ) && arguments.len() >= 2 =>
                {
                    if let Some(extra) = Self::try_constant(&arguments[1]) {
                        offset += extra;
                        current = arguments[0].clone();
                        continue;
                    }
                    if let Some(extra) = Self::try_constant(&arguments[0]) {
                        offset += extra;
                        current = arguments[1].clone();
                        continue;
                    }
                }
                _ => {}
            }
            break;
        }

        if offset < InstanceOffsetFields::OBJECT_HEADER {
            return false;
        }

        current = Self::sem_deref(&current, definitions);
        if matches!(current.kind, SemanticExpressionKind::Parameter { .. })
            && matches!(current.ty, TypeConstraint::ManagedReference { .. })
            || matches!(current.ty, TypeConstraint::ManagedReference { .. })
        {
            return true;
        }

        // 分配出来的对象（显示类、状态机）：局部本身常还定成寄存器宽整数，定义已是 new T()。
        // `&display.hit` 传给 out 形参是堆对象的字段地址，不是栈槽。
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(definition) = definitions.get(id)
        {
            return matches!(definition.kind, SemanticExpressionKind::NewObject { .. })
                || matches!(definition.ty, TypeConstraint::ManagedReference { .. });
        }
        false
    }

    fn is_stack_address(expression: &SemanticExpression, definitions: &Defs) -> bool {
        let current = Self::sem_deref(expression, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
            && (Self::try_constant(left).is_some() || Self::try_constant(right).is_some())
        {
            // 丢失的栈分配 `0 - frameSize`（序言 `sp = Default - N` 常量折成 `0 - N`）。
            if matches!(operator.as_ref(), "-" | "sub")
                && Self::try_constant(left) == Some(0)
                && Self::try_constant(right).is_some_and(|frame_size| frame_size > 0)
            {
                return true;
            }

            // 基址需要具备栈/帧指针证据（或是未定义的 live-in 栈基址局部），不能放行已被定义成非帧值的任意整数/指针局部。
            let basis = if Self::try_constant(right).is_some() {
                (**left).clone()
            } else {
                (**right).clone()
            };
            return Self::is_stack_pointer_basis(&basis, definitions, 0);
        }

        false
    }

    fn is_stack_pointer_basis(
        expression: &SemanticExpression,
        definitions: &Defs,
        depth: i32,
    ) -> bool {
        if depth > 6 {
            return false;
        }

        if FramePointerAddressFolding::is_frame_address(expression)
            || FramePointerAddressFolding::is_lost_stack_allocation(expression)
            || matches!(
                &expression.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"
            )
        {
            return true;
        }

        if let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind {
            let lowered = reason.to_lowercase();
            if lowered.contains("sp") || lowered.contains("fp") || lowered.contains("x29") {
                return true;
            }
        }

        if let SemanticExpressionKind::Local {
            id, preferred_name, ..
        } = &expression.kind
        {
            let preferred_is_frame = preferred_name
                .as_ref()
                .is_some_and(|name| matches!(name.as_ref(), "sp" | "wsp" | "fp" | "x29"));
            if preferred_is_frame
                || AddressForm::of(&Arc::new(expression.clone()), definitions)
                    .terms
                    .contains_key(AddressForm::FRAME_ATOM)
            {
                return true;
            }

            if let Some(def_arc) = definitions.get(id) {
                let def = (**def_arc).clone();
                if let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &def.kind
                {
                    let via_right = Self::try_constant(right).is_some()
                        && Self::is_stack_pointer_basis(left, definitions, depth + 1);
                    let via_left = matches!(operator.as_ref(), "+" | "add")
                        && Self::try_constant(left).is_some()
                        && Self::is_stack_pointer_basis(right, definitions, depth + 1);
                    let via_zero = matches!(operator.as_ref(), "-" | "sub")
                        && Self::try_constant(left) == Some(0)
                        && Self::try_constant(right).is_some_and(|n| n > 0);
                    if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                        && (via_right || via_left || via_zero)
                    {
                        return true;
                    }
                }
                return Self::is_stack_pointer_basis(&def, definitions, depth + 1);
            }

            // 无定义（live-in）的整数/指针/未知局部（如剥离序言后的栈指针基址）。
            return matches!(
                expression.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::NativePointer { .. }
                    | TypeConstraint::Unknown { .. }
            );
        }

        false
    }

    fn is_stack_or_frame_address(expression: &SemanticExpression, definitions: &Defs) -> bool {
        if Self::is_stack_address(expression, definitions)
            || FramePointerAddressFolding::is_lost_stack_allocation(expression)
            || FramePointerAddressFolding::is_frame_address(expression)
        {
            return true;
        }

        let current = Self::sem_deref(expression, definitions);
        // C# `!ReferenceEquals(current, expression)`：Rust 无引用同一性时以结构不等承担。
        current != *expression
            && (Self::is_stack_address(&current, definitions)
                || FramePointerAddressFolding::is_lost_stack_allocation(&current)
                || FramePointerAddressFolding::is_frame_address(&current))
    }

    fn bind_replacements(
        method: &SemanticMethod,
        slots: &[SlotSite],
        definitions: &Defs,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> IndexMap<AddressKey, SemanticExpression> {
        let mut next_local = Self::next_local_id(method);
        let mut map: IndexMap<AddressKey, SemanticExpression> = IndexMap::new();
        for slot in slots {
            let evidence = match method.parameters.first() {
                Some(first) => first.evidence.clone(),
                None => {
                    if !method.blocks.is_empty() && !method.blocks[0].statements.is_empty() {
                        method.blocks[0].statements[0].evidence.clone()
                    } else {
                        Self::evidence_set_empty(method)
                    }
                }
            };
            // 指向引用类型的 byref（闭合签名 `TryGetValue(key, out object value)`、`ref Vector4[] knot`）：槽里放的是一枚引用，
            // 变量（新局部或形参的值视图）就是那个引用。铸成 `val Object` 会按值类型量体积（槽起点的 8 字节读成了"前一段"），
            // 再被当成两个寄存器的聚合去取 lane；形参的值视图以前不问就一律当值：`ref Vector4[] knot` 成了 `val Vector4[]`，
            // 认数组基址的层全都认不出它（Cinemachine SplineHelpers 的元素地址、游标都散成 `Binary<Vector4[]>("+", …)`）。
            // 与降层的 CSharpView 同一条规则：数组、或 metadata 说不是值类型的，是引用。
            let value_type = if ManagedArrayType::is_array_key(&slot.ty)
                || lookup.is_some_and(|l| {
                    l.is_value_type(&slot.ty, Some(&method.method.declaring_type)) == Some(false)
                }) {
                TypeConstraint::ManagedReference {
                    ty: Some(slot.ty.clone()),
                    evidence: evidence.clone(),
                }
            } else {
                TypeConstraint::ManagedValue {
                    ty: slot.ty.clone(),
                    evidence: evidence.clone(),
                }
            };
            if slot.start.kind == AddressKind::Parameter
                && slot.start.offset == 0
                && let Some(parameter) = method
                    .parameters
                    .iter()
                    .find(|parameter| Self::parameter_index(parameter) == Some(slot.start.id))
            {
                let mut parameter = parameter.clone();
                parameter.ty = value_type;
                map.insert(slot.start, parameter);
                continue;
            }

            // callee-saved 寄存器拷贝了值类型/byref 形参（如 `struct MoveNext` 中 `x21 = this`）：
            // 若该局部唯一指向某形参，直接绑定回原形参而非捏造未初始化的新局部（杜绝 `move>d__3#8364` 脱离 `this`）。
            if slot.start.kind == AddressKind::Local
                && slot.start.offset == 0
                && let Some(local_def) = definitions.get(&slot.start.id)
                && let SemanticExpressionKind::Parameter {
                    index: aliased_index,
                    ..
                } = &Self::sem_deref(local_def, definitions).kind
                && let Some(aliased_declared) = method
                    .parameters
                    .iter()
                    .find(|parameter| Self::parameter_index(parameter) == Some(*aliased_index))
                && (*aliased_index == -1
                    || matches!(
                        aliased_declared.ty,
                        TypeConstraint::ManagedByRef { .. } | TypeConstraint::ManagedValue { .. }
                    ))
            {
                let mut declared = aliased_declared.clone();
                declared.ty = value_type;
                map.insert(slot.start, declared);
                continue;
            }

            let local = SemanticExpression::local(
                next_local,
                Some(Arc::from(Self::suggest_name(&slot.ty))),
                value_type,
                evidence,
            );
            next_local += 1;
            map.insert(slot.start, local);
        }

        map
    }

    fn evidence_set_empty(method: &SemanticMethod) -> EvidenceSet {
        method.return_type.evidence().clone()
    }

    fn suggest_name(ty: &TypeKey) -> String {
        let name = ty.name.as_ref();
        if name.is_empty() {
            return "slot".to_string();
        }

        let trimmed = name.trim_start_matches(['<', '_']);
        if trimmed.is_empty() {
            return "slot".to_string();
        }

        let first = trimmed.chars().next().unwrap();
        let lowered: String = first.to_lowercase().collect();
        let rest = &trimmed[first.len_utf8()..];
        format!("{lowered}{rest}")
    }

    /// 含托管引用的值类型在栈槽上写字段之后会跟
    /// `Il2CppCodeGenWriteBarrier(slot+16, ref)`。源码里没有这句。
    fn is_write_barrier_to_slot(
        statement: &SemanticStatement,
        replacements: &SlotTable,
        definitions: &Defs,
    ) -> bool {
        // 只认认出来的写屏障。目标不明的调用拿槽地址当第一个实参不说明它是屏障：对值类型局部的方法调用、
        // 往它的字段里写的运行时帮手（`write_instance_field_data(&sm, field, -1)`）都是这个样子，删了就少一句。
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };
        if name.as_ref() != "il2cpp.write_barrier" || arguments.is_empty() || arguments.len() > 3 {
            return false;
        }

        Self::try_canonical_address(&arguments[0], definitions, None)
            .is_some_and(|address| Self::try_slot(address, replacements).is_some())
    }

    /// 值类型形参槽从起点起被一句或连着的几句零写铺满：DigHandler.CanDig 开头的 `rayHit = default;`（44 字节的 RaycastHit）是
    /// `stp q, q` 写 [0, 32) 再一句 `str q` 写 [28, 44)。每一句单看都只盖住一段，连起来就是整颗清零：
    /// 第一句写成对形参的赋值（零值），后面几句照旧丢。写的是调用方的存储，丢了提前返回的路上 out 形参没赋值（CS0177）。
    fn cleared_parameters(
        block: &SemanticBlock,
        replacements: &SlotTable,
        definitions: &Defs,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> (IndexMap<i32, SemanticStatement>, HashSet<i32>) {
        let mut emitted: IndexMap<i32, SemanticStatement> = IndexMap::new();
        let mut dropped: HashSet<i32> = HashSet::new();
        let mut index = 0usize;
        while index < block.statements.len() {
            let Some((slot, replacement, first_start, first_end)) = Self::zero_span(
                &block.statements[index],
                replacements,
                definitions,
                lookup,
                context,
            ) else {
                index += 1;
                continue;
            };
            let value_type = match &replacement.ty {
                TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                _ => {
                    index += 1;
                    continue;
                }
            };
            if slot.kind != AddressKind::Parameter
                || lookup.is_none_or(|l| l.is_value_type(&value_type, Some(context)) != Some(true))
                || replacements.size_at(&slot).is_none()
            {
                index += 1;
                continue;
            }
            let size = replacements.size_at(&slot).unwrap();

            // 连着的几句清零，先后不限（`str wzr, [x, #0x40]; stp q0, q0, [x, #0x20]; stp q0, q0, [x]`，其中单字段清零在降层可能已折成 `x.f = 0f`）：
            // 拼起来盖住整颗就是整颗清零；首句换成 `param = default(T)`，其余语句（含已折出的字段写）一并吃掉。
            let mut spans: Vec<(i64, i64)> = vec![(first_start, first_end)];
            let mut cursor = index + 1;
            while cursor < block.statements.len()
                && let Some((next_slot, _, start, end)) = Self::zero_span(
                    &block.statements[cursor],
                    replacements,
                    definitions,
                    lookup,
                    context,
                )
                && next_slot == slot
            {
                spans.push((start, end));
                cursor += 1;
            }

            spans.sort_by_key(|span| span.0);
            let mut covered = 0i64;
            for (start, end) in &spans {
                if *start > covered {
                    break;
                }
                covered = covered.max(*end);
            }

            if covered >= size as i64 {
                emitted.insert(
                    index as i32,
                    SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(replacement.clone()),
                            value: Arc::new(SemanticExpression::constant(
                                ConstValue::I64(0),
                                replacement.ty.clone(),
                                block.statements[index].evidence.clone(),
                            )),
                        },
                        block.statements[index].evidence.clone(),
                    ),
                );
                for other in index + 1..cursor {
                    dropped.insert(other as i32);
                }
            }

            index = cursor;
        }

        (emitted, dropped)
    }

    /// C# `ZeroWrite(AddressKey Slot, SemanticExpression Replacement, long Start, long End)`，
    /// Rust 以元组 `(slot, replacement, start, end)` 承担（字段序不变）。
    /// 一句全是零常量的写落在某个槽里：槽、替换成的值、在槽里的 [起, 止)。支持尚未折叠的 store 内建以及降层已折出的值类型字段清零。
    fn zero_span(
        statement: &SemanticStatement,
        replacements: &SlotTable,
        definitions: &Defs,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<(AddressKey, SemanticExpression, i64, i64)> {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Field {
                receiver: _,
                is_static: false,
                ..
            } = &target.kind
            && matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && Self::is_zero(value)
            && let Some(lookup) = lookup
            && let Some(field_width) = Self::zero_field_width(&target.ty, lookup, context)
            && field_width > 0
        {
            let field_width = field_width as i64;
            let mut total_offset = 0i64;
            let mut current = (**target).clone();
            for _depth in 0..6 {
                let SemanticExpressionKind::Field {
                    key: step_key,
                    receiver: Some(recv),
                    is_static: false,
                } = &current.kind
                else {
                    break;
                };
                let recv = (**recv).clone();
                let step_key = step_key.clone();
                let step_owner = match &recv.ty {
                    TypeConstraint::ManagedValue { ty: v, .. }
                        if lookup.is_value_type(v, Some(context)) == Some(true) =>
                    {
                        Some(v.clone())
                    }
                    TypeConstraint::ManagedByRef { ty: Some(b), .. }
                        if lookup.is_value_type(b, Some(context)) == Some(true) =>
                    {
                        Some(b.clone())
                    }
                    _ => None,
                };
                let owner = step_owner?;
                let fields = lookup.value_type_instance_fields(&owner, Some(context))?;
                if fields.is_empty() {
                    return None;
                }
                let mut step_offset: Option<i64> = None;
                for item in fields.iter() {
                    if FieldKey::same_definition(&item.key, &step_key) {
                        step_offset = Some(item.offset as i64);
                        break;
                    }
                }
                let found_offset = step_offset?;
                total_offset += found_offset;
                if matches!(recv.kind, SemanticExpressionKind::Parameter { .. }) {
                    if let Some(param_addr) = Self::try_canonical_address(&recv, definitions, None)
                        && let Some((param_slot, param_replacement, param_relative)) =
                            Self::try_slot(param_addr, replacements)
                    {
                        return Some((
                            param_slot,
                            param_replacement,
                            param_relative + total_offset,
                            param_relative + total_offset + field_width,
                        ));
                    }
                    return None;
                }

                if matches!(recv.kind, SemanticExpressionKind::Field { .. })
                    && matches!(recv.ty, TypeConstraint::ManagedValue { .. })
                {
                    current = recv;
                    continue;
                }

                return None;
            }

            return None;
        }

        let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.compound" | "store.unknown") {
            return None;
        }
        let empty: Defs = IndexMap::new();
        let (address, value) = Self::try_store_address(statement, definitions, &empty)?;
        if !matches!(value.kind, SemanticExpressionKind::Constant { .. }) || !Self::is_zero(&value)
        {
            return None;
        }
        let leftover = Self::store_leftover(statement);
        if let Some(leftover) = &leftover
            && !(matches!(leftover.kind, SemanticExpressionKind::Constant { .. })
                && Self::is_zero(leftover))
        {
            return None;
        }
        let (slot, replacement, relative) = Self::try_slot(address, replacements)?;
        let width = if *access_width > 0 {
            *access_width as i64
        } else {
            Self::value_bytes(&value.ty) as i64
                + leftover
                    .as_ref()
                    .map(|second| Self::value_bytes(&second.ty) as i64)
                    .unwrap_or(0)
        };
        if width > 0 {
            Some((slot, replacement, relative, relative + width))
        } else {
            None
        }
    }

    fn zero_field_width(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        if let Some(bytes) = Self::scalar_bytes(ty) {
            return Some(bytes);
        }
        match ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::ManagedValue { ty: value_type, .. } => {
                lookup.unboxed_instance_size(value_type, Some(context))
            }
            _ => None,
        }
    }

    /// 标量（整数 / bool / 浮点 / 枚举）的字节宽；不是标量时为空。
    fn scalar_bytes(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer {
                width: bits @ (8 | 16 | 32 | 64),
                ..
            } => Some(bits / 8),
            TypeConstraint::Float {
                width: bits @ (32 | 64),
                ..
            } => Some(bits / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer {
                    width: bits @ (8 | 16 | 32 | 64),
                    ..
                } => Some(bits / 8),
                _ => None,
            },
            _ => None,
        }
    }

    fn value_bytes(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width, .. } if *width >= 8 => width / 8,
            TypeConstraint::Float { width, .. } => width / 8,
            _ => 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_fold_store(
        statement: &SemanticStatement,
        replacements: &SlotTable,
        definitions: &Defs,
        block_defs: &Defs,
        copied: &mut HashSet<(AddressKey, AddressKey)>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<(SemanticStatement, bool)> {
        let SemanticStatementKind::StoreIntrinsic {
            name: store_name,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(store_name.as_ref(), "store.compound" | "store.unknown") {
            return None;
        }
        let (address, value) = Self::try_store_address(statement, definitions, block_defs)?;
        let evidence = statement.evidence.clone();

        let assign = |target: SemanticExpression, value: SemanticExpression| {
            SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: Arc::new(target),
                    value: Arc::new(value),
                },
                evidence.clone(),
            )
        };

        let Some((slot, replacement, relative)) = Self::try_slot(address, replacements) else {
            if Self::is_in_place_copy(address, &value, definitions, block_defs) {
                return Some((statement.clone(), true));
            }
            return None;
        };

        if Self::is_in_place_copy(address, &value, definitions, block_defs) {
            return Some((statement.clone(), true));
        }

        // 序言把值类型槽清零。C# 局部本身就是 default(T)，写成 `local = 0`
        // 会把整数 0 送进后续 load / Add，foreach 的 Current、自定义 struct
        // 的字段读都会变成常量 0。整槽和字段清零一律丢掉。
        // 形参槽（out / ref 形参，或按引用传进来的大结构体）不是：写的是调用方的存储，是源码里的 `car = null;`
        // （CarTriggerListener：丢了它，提前返回的路上 out 形参没赋值，CS0177）。槽里是引用时这一写就是那个指针，写成
        // 形参 = null；值类型形参的整颗清零由 ClearedParameters 按铺满来认，只盖住一段的照旧丢。
        if Self::is_zero(&value) {
            // 槽的值视图已按 metadata 定成引用（数组、类，见 BindReplacements）也是这一类。
            let nulled: Option<TypeKey> = match &replacement.ty {
                // 共享泛型体里 `out T`：这个实例里 T 是引用（值类型实参各有自己的方法体）。按「判不出是不是值类型」丢掉的话，失败那条路的 `viewport = default(T)` 就没了。
                TypeConstraint::ManagedValue { ty: value_view, .. }
                    if lookup.is_some_and(|l| {
                        l.is_value_type(value_view, Some(context)) == Some(false)
                    }) || FrameVariableRecovery::is_type_parameter_key(value_view) =>
                {
                    Some(value_view.clone())
                }
                TypeConstraint::ManagedReference {
                    ty: Some(reference_view),
                    ..
                } if !reference_view.name.is_empty() => Some(reference_view.clone()),
                _ => None,
            };
            if slot.kind == AddressKind::Parameter
                && relative == 0
                && matches!(value.kind, SemanticExpressionKind::Constant { .. })
                && let Some(referenced) = nulled
            {
                let null_constant = SemanticExpression::constant(
                    ConstValue::Null,
                    TypeConstraint::ManagedReference {
                        ty: Some(referenced),
                        evidence: value.evidence.clone(),
                    },
                    value.evidence.clone(),
                );
                return Some((assign(replacement, null_constant), false));
            }

            return Some((statement.clone(), true));
        }

        if let Some((source, copied_value)) =
            Self::try_origin_slot(&value, replacements, definitions, block_defs)
        {
            if source == slot || (relative != 0 && copied.contains(&(slot, source))) {
                return Some((statement.clone(), true));
            }

            if relative == 0 {
                if !copied.insert((slot, source)) {
                    return Some((statement.clone(), true));
                }

                return Some((assign(replacement, copied_value), false));
            }
        }

        if relative == 0 {
            if Self::is_whole_slot_value(&value, &replacement, lookup, context, *access_width) {
                return Some((assign(replacement, value), false));
            }

            // 槽起点上写的整数是槽里那颗值的首个标量成员（AnimatorStateInfo 的 m_Name：`ldur q1, [src]; stp q1, q0, [out]` 之外那一路
            // 被拆成逐字段写之后，偏移 0 上那一句是 int），或者槽是 out / ref 形参（写的是调用方的存储）：都不能当溢出的垃圾丢掉
            // （spine SkeletonMecanim.GetAnimatorStateInfos 的三颗 out AnimatorStateInfo 都少了 m_Name，静默错码）。留成带位移的写，交给字段折叠。
            // C# `store with { Arguments = [value, replacement, Constant(0, …)] }`：
            // 其余字段（AccessWidth / ValueCount / ZeroFrom）原样保留。
            let store_with_replacement = |statement: &SemanticStatement,
                                          value: SemanticExpression,
                                          replacement: SemanticExpression|
             -> SemanticStatement {
                let SemanticStatementKind::StoreIntrinsic {
                    name,
                    access_width,
                    value_count,
                    zero_from,
                    ..
                } = &statement.kind
                else {
                    return statement.clone();
                };
                SemanticStatement::new(
                    SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: Arc::from(vec![
                            value,
                            replacement,
                            Self::constant_expr(0, &evidence),
                        ]),
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence.clone(),
                )
            };
            if !Self::is_zero(&value)
                && store_name.as_ref() == "store.unknown"
                && Self::store_leftover(statement).is_none()
                && (Self::is_leading_member_value(&value, &replacement, lookup, context)
                    || (slot.kind == AddressKind::Parameter
                        && matches!(
                            value.ty,
                            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                        )))
            {
                return Some((
                    store_with_replacement(statement, value.clone(), replacement.clone()),
                    false,
                ));
            }

            if Self::is_zero(&value) || matches!(value.ty, TypeConstraint::Integer { .. }) {
                return Some((statement.clone(), true));
            }

            // 槽起点上写的是槽里那颗值的首成员（`UniTask<T>.Awaiter` 的槽上整颗写进它的 `task`）：照样改到槽局部上、留着写宽，
            // 落在哪个字段由后面的字段折叠按位移和宽度认。原样留成对 sp 的写的话，这格的读都已经改到局部上，这一写随后被当成没人读的溢出删掉，
            // 局部就没了初值——bdg BrickModel.Load 第二个 await 的 awaiter 槽：`GetAwaiter()` 内联成的那一写丢了之后，
            // 状态机的完成测试区往上多收了两块，整个 async 方法折不回去。
            // 要布局作证：同一格帧在别的时段还装着别的变量（编译器按生存期合并栈槽），起点上的写不一定是这颗值的。
            // UniTask 完全共享的 WhenAny 续体里 fp-32 先是 invoker 实参数组的一格（写进去的是结果缓冲的指针），后来才是按引用交给
            // 元组构造的 `int` 临时量（槽按形参定成 `T`，量不出布局）：那次指针写落到槽局部上之后，`(0, result, …)` 成了 `(result, result, …)`。
            if store_name.as_ref() == "store.unknown"
                && Self::store_leftover(statement).is_none()
                && Self::is_leading_member_value(&value, &replacement, lookup, context)
            {
                return Some((
                    store_with_replacement(statement, value.clone(), replacement.clone()),
                    false,
                ));
            }
        }

        if relative != 0 {
            // AAPCS64 的 stp 是一次写两个相邻值。只留第一路的话，
            // `point.z` 后面的 `velocity` 就没了。
            // 第二路是 0 也是一次写（`stp x8, xzr`：后一个字清零）：以前只留第一路，后面那个字的清零就没了。宽度照原来那条写的。
            if let Some(leftover) = Self::store_leftover(statement) {
                return Some((
                    SemanticStatement::new(
                        SemanticStatementKind::StoreIntrinsic {
                            name: Arc::from("store.compound"),
                            arguments: Arc::from(vec![
                                value,
                                leftover,
                                replacement,
                                Self::constant_expr(relative, &evidence),
                            ]),
                            access_width: *access_width,
                            value_count: 0,
                            zero_from: 0,
                        },
                        evidence,
                    ),
                    false,
                ));
            }

            return Some((
                SemanticStatement::new(
                    SemanticStatementKind::StoreIntrinsic {
                        name: Arc::from("store.unknown"),
                        arguments: Arc::from(vec![
                            value,
                            replacement,
                            Self::constant_expr(relative, &evidence),
                        ]),
                        access_width: if store_name.as_ref() == "store.unknown" {
                            *access_width
                        } else {
                            0
                        },
                        value_count: 0,
                        zero_from: 0,
                    },
                    evidence,
                ),
                false,
            ));
        }

        None
    }

    /// 写进来的值正是槽里那颗值的首成员：逐层看偏移 0 上的字段，是同一种值类型，或者字段是引用、写的也是引用。
    /// 槽的类型量不出布局（类型形参）、写的值没有类型（裸指针、溢出的寄存器）时没有凭据。
    fn is_leading_member_value(
        value: &SemanticExpression,
        slot: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> bool {
        let TypeConstraint::ManagedValue { ty: owner_ref, .. } = &slot.ty else {
            return false;
        };
        let mut owner = owner_ref.clone();

        for _depth in 0..4 {
            let Some(lookup) = lookup else {
                return false;
            };
            let Some(member_binding) = lookup.find_instance_field(&owner, 0, Some(context)) else {
                break;
            };
            let member = member_binding.ty.clone();
            if matches!(member, TypeConstraint::ManagedReference { .. }) {
                return matches!(value.ty, TypeConstraint::ManagedReference { .. });
            }

            // 首个叶子是标量（int / float / 枚举）：写的是同宽的标量就是它。
            if let Some(member_bytes) = Self::scalar_bytes(&member) {
                return Self::scalar_bytes(&value.ty) == Some(member_bytes);
            }

            let TypeConstraint::ManagedValue { ty: inner, .. } = &member else {
                return false;
            };

            if let TypeConstraint::ManagedValue { ty: written, .. } = &value.ty
                && TypeKey::same_definition(written, inner)
            {
                return true;
            }

            owner = inner.clone();
        }

        false
    }

    fn is_whole_slot_value(
        value: &SemanticExpression,
        slot: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
        access_width: i32,
    ) -> bool {
        // 槽里装的是一枚引用（数组、类：值视图按 metadata 定成引用，见 BindReplacements）：起点上整格写进去的引用、
        // 还没定型的 64 位寄存器都是给这个变量赋值（`out Terrain terrain` 的 `str x0, [x1]`）。视图改成引用之后只认值类型视图的话，这些写全留成 store。
        if let TypeConstraint::ManagedReference { ty: Some(key), .. } = &slot.ty
            && !key.name.is_empty()
            && matches!(access_width, 0 | 8)
        {
            // 零（null）由上面的清零那条按形参 / 局部分别处理（形参写成 `= null`）。
            return matches!(value.ty, TypeConstraint::ManagedReference { .. })
                || (matches!(&value.ty, TypeConstraint::Integer { width: 64, .. })
                    && !matches!(value.kind, SemanticExpressionKind::Constant { .. }));
        }

        let TypeConstraint::ManagedValue { ty: expected, .. } = &slot.ty else {
            return false;
        };
        if expected.name.is_empty() {
            return false;
        }

        if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind {
            return TypeKey::same_definition(object_type, expected);
        }
        if let TypeConstraint::ManagedValue { ty: actual, .. } = &value.ty {
            return TypeKey::same_definition(actual, expected);
        }
        // out 类参数在签名里常被收成值类型槽，写入的却是对象指针
        // （`str x0, [x1]`）。类不是值类型时，这次写就是 `param = obj`。
        // 值类型槽的偏移 0 可能是它自己的引用字段，不能这么收。
        if let TypeConstraint::ManagedReference {
            ty: Some(reference),
            ..
        } = &value.ty
            && TypeKey::same_definition(reference, expected)
            && lookup.is_some_and(|l| l.is_value_type(expected, Some(context)) == Some(false))
        {
            return true;
        }
        // 槽里装的是引用（数组、类）：一个还没定型的 64 位寄存器整格写进去就是那个引用（`str x24, [x19]` 把 `new T[n]` 写回 `ref T[] array`，
        // 分配的结果这时还是 i64）。当成「值类型槽里的整数」丢掉的话，ref 形参的写回就没了（g3 Dreamteck ArrayUtility.Add<T>）。
        matches!(&value.ty, TypeConstraint::Integer { width: 64, .. })
            && !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && (expected.name.ends_with("[]")
                || lookup.is_some_and(|l| l.is_value_type(expected, Some(context)) == Some(false)))
    }

    /// 写回的正是从同一处读出来的那几个字节（`store(load(p, o), p, o)`；读的是第 k 条 lane 时在 `o + k × lane 宽`）。
    /// 位移要对上：同一个基址上别的位移是另一处存储（数组里 `arr[j] = arr[j + 1]` 经内部指针 `p = arr + 44j` 写成
    /// `store(load(p, 76), p, 32)`，以前只比基址，当成原地写回删了，actor-controller RaycastExt 的 RaycastHit 拷贝只剩后三个字段）。
    fn is_in_place_copy(
        destination: AddressKey,
        value: &SemanticExpression,
        definitions: &Defs,
        block_defs: &Defs,
    ) -> bool {
        let mut current = Self::deref_local(value, definitions, Some(block_defs));
        let mut lane = 0i64;
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && !arguments.is_empty()
        {
            if arguments.len() >= 2
                && let Some(index) = Self::try_constant(&arguments[1])
                && index != 0
            {
                // lane 宽不知道就说不出它在哪：不当原地写回。
                if *access_width <= 0 {
                    return false;
                }
                lane += index * *access_width as i64;
            }
            let first = arguments[0].clone();
            current = Self::deref_local(&first, definitions, Some(block_defs));
        }

        let source = match Self::try_load_address(&current, definitions, Some(block_defs)) {
            Some(source) => source,
            None => match Self::try_canonical_address(&current, definitions, Some(block_defs)) {
                Some(source) => source,
                None => return false,
            },
        };

        destination.kind == source.kind
            && destination.id == source.id
            && destination.offset == source.offset + lane
    }

    fn try_origin_slot(
        value: &SemanticExpression,
        replacements: &SlotTable,
        definitions: &Defs,
        block_defs: &Defs,
    ) -> Option<(AddressKey, SemanticExpression)> {
        let mut current = Self::deref_local(value, definitions, Some(block_defs));
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && !arguments.is_empty()
        {
            let first = arguments[0].clone();
            current = Self::deref_local(&first, definitions, Some(block_defs));
        }

        if let Some(loaded) = Self::try_load_address(&current, definitions, Some(block_defs))
            && let Some((source, copied, _)) = Self::try_slot(loaded, replacements)
        {
            return Some((source, copied));
        }

        if let Some(found) = Self::try_replacement_value(&current, replacements) {
            return Some(found);
        }

        let address = Self::try_canonical_address(&current, definitions, Some(block_defs))?;
        let (source, copied, _) = Self::try_slot(address, replacements)?;
        Some((source, copied))
    }

    fn try_replacement_value(
        value: &SemanticExpression,
        replacements: &SlotTable,
    ) -> Option<(AddressKey, SemanticExpression)> {
        for (key, replacement) in replacements.iter() {
            if !Self::same_slot_value(value, replacement) {
                continue;
            }
            return Some((*key, replacement.clone()));
        }
        None
    }

    fn same_slot_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    fn remember_assign(statement: &SemanticStatement, block_defs: &mut Defs) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            block_defs.insert(*id, value.clone());
        }
    }

    /// C# 私有 `Deref`：块内定义优先，其次全局定义，顺局部链解（带环保护）。
    fn deref_local(
        expression: &SemanticExpression,
        global: &Defs,
        block: Option<&Defs>,
    ) -> SemanticExpression {
        let mut current = expression.clone();
        let mut visited: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            let id = *id;
            if !visited.insert(id) {
                break;
            }
            if let Some(block) = block
                && let Some(from_block) = block.get(&id)
            {
                current = (**from_block).clone();
                continue;
            }
            if let Some(from_global) = global.get(&id) {
                current = (**from_global).clone();
                continue;
            }
            break;
        }
        current
    }

    /// C# `SemanticDefinitions.Deref`（只顺全局定义）的所有权形状。
    fn sem_deref(expression: &SemanticExpression, definitions: &Defs) -> SemanticExpression {
        let arc = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        (*arc).clone()
    }

    fn parameter_index(expression: &SemanticExpression) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index, .. } => Some(*index),
            _ => None,
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        replacements: &SlotTable,
        definitions: &Defs,
        folded: &mut i32,
    ) -> SemanticStatement {
        let evidence = statement.evidence.clone();
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: Arc::new(Self::rewrite_expr(
                        target,
                        replacements,
                        definitions,
                        true,
                        folded,
                    )),
                    value: Arc::new(Self::rewrite_expr(
                        value,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                },
                evidence,
            ),
            SemanticStatementKind::Expression { value } => SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: Arc::new(Self::rewrite_expr(
                        value,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                },
                evidence,
            ),
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement::new(
                SemanticStatementKind::Return {
                    value: Some(Arc::new(Self::rewrite_expr(
                        value,
                        replacements,
                        definitions,
                        false,
                        folded,
                    ))),
                },
                evidence,
            ),
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement::new(
                SemanticStatementKind::Throw {
                    value: Arc::new(Self::rewrite_expr(
                        value,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence,
            ),
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement::new(
                SemanticStatementKind::ConditionalBranch {
                    condition: Arc::new(Self::rewrite_expr(
                        condition,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence,
            ),
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement::new(
                SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(Self::rewrite_all(
                        arguments,
                        replacements,
                        definitions,
                        true,
                        folded,
                    )),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence,
            ),
            _ => statement.clone(),
        }
    }

    fn rewrite_statements(
        statements: &[SemanticStatement],
        replacements: &SlotTable,
        definitions: &Defs,
        folded: &mut i32,
    ) -> Vec<SemanticStatement> {
        if statements.is_empty() {
            return Vec::new();
        }
        statements
            .iter()
            .map(|statement| Self::rewrite_statement(statement, replacements, definitions, folded))
            .collect()
    }

    fn rewrite_all(
        expressions: &[SemanticExpression],
        replacements: &SlotTable,
        definitions: &Defs,
        address: bool,
        folded: &mut i32,
    ) -> Vec<SemanticExpression> {
        if expressions.is_empty() {
            return Vec::new();
        }
        expressions
            .iter()
            .map(|expression| {
                Self::rewrite_expr(expression, replacements, definitions, address, folded)
            })
            .collect()
    }

    fn rewrite_expr(
        expression: &SemanticExpression,
        replacements: &SlotTable,
        definitions: &Defs,
        address: bool,
        folded: &mut i32,
    ) -> SemanticExpression {
        if !address
            && let Some(replaced) = Self::try_replace_value(expression, replacements, definitions)
        {
            *folded += 1;
            return replaced;
        }

        match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
                Self::rewrite_call(expression, replacements, definitions, folded)
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver.as_ref().map(|receiver| {
                        Arc::new(Self::rewrite_expr(
                            receiver,
                            replacements,
                            definitions,
                            false,
                            folded,
                        ))
                    }),
                    is_static: *is_static,
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            // `sp + 544` 整个不是槽（上面没换）时，它说的是别处的帧地址：不能因为 sp+0 正好有颗槽，就把里面的 sp 换成那颗值。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-")
                && ((matches!(left.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(
                        &right.kind,
                        SemanticExpressionKind::Local { preferred_name: Some(name), .. }
                            if matches!(name.as_ref(), "sp" | "x29")
                    ))
                    || (matches!(right.kind, SemanticExpressionKind::Constant { .. })
                        && matches!(
                            &left.kind,
                            SemanticExpressionKind::Local { preferred_name: Some(name), .. }
                                if matches!(name.as_ref(), "sp" | "x29")
                        ))) =>
            {
                expression.clone()
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(Self::rewrite_expr(
                        left,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                    right: Arc::new(Self::rewrite_expr(
                        right,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Unary { operator, operand } => SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(Self::rewrite_expr(
                        operand,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::NewObject { .. } => {
                Self::rewrite_new_object(expression, replacements, definitions, folded)
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                Self::rewrite_intrinsic(expression, replacements, definitions, folded)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: Arc::new(Self::rewrite_expr(
                        array,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                    index: Arc::new(Self::rewrite_expr(
                        index,
                        replacements,
                        definitions,
                        false,
                        folded,
                    )),
                    second: second.as_ref().map(|trailing| {
                        Arc::new(Self::rewrite_expr(
                            trailing,
                            replacements,
                            definitions,
                            false,
                            folded,
                        ))
                    }),
                    extra_indices: extra_indices.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => SemanticExpression::new(
                SemanticExpressionKind::Lambda {
                    delegate_type: delegate_type.clone(),
                    parameters: parameters.clone(),
                    // ECMA-334 §12.21.5.1 (CS1628)：ref / out / in 形参不能直接被 lambda / 局部函数捕获，
                    // 闭包体里的快照局部绝对不能被替换回 byref 形参本身。
                    body: Arc::from(Self::rewrite_statements(
                        body,
                        &Self::without_by_ref_parameter_slots(replacements),
                        definitions,
                        folded,
                    )),
                    graph: graph.clone(),
                    type_parameters: type_parameters.clone(),
                    structured_body: structured_body.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            _ => expression.clone(),
        }
    }

    fn rewrite_call(
        call: &SemanticExpression,
        replacements: &SlotTable,
        definitions: &Defs,
        folded: &mut i32,
    ) -> SemanticExpression {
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
        } = &call.kind
        else {
            return call.clone();
        };

        let new_receiver: Option<SemanticExpression> = receiver
            .as_ref()
            .map(|nested| Self::replace_if_slot(nested, replacements, definitions, folded));
        let mut changed = match (&new_receiver, receiver) {
            (Some(next), Some(original)) => next != &**original,
            (None, None) => false,
            _ => true,
        };
        let mut new_arguments: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for (index, argument) in arguments.iter().enumerate() {
            let by_ref = !parameter_types.is_empty()
                && index < parameter_types.len()
                && (matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                    || matches!(
                        &parameter_types[index],
                        TypeConstraint::ManagedValue { ty: call_val_type, .. }
                            if !Self::is_excluded_system_type(call_val_type)
                    ));
            let next = if by_ref {
                Self::replace_if_slot(argument, replacements, definitions, folded)
            } else {
                Self::rewrite_expr(argument, replacements, definitions, false, folded)
            };
            if next != *argument {
                changed = true;
            }
            new_arguments.push(next);
        }

        if !changed {
            return call.clone();
        }
        SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: new_receiver.map(Arc::new),
                arguments: Arc::from(new_arguments),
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
            call.ty.clone(),
            call.evidence.clone(),
        )
    }

    fn rewrite_new_object(
        created: &SemanticExpression,
        replacements: &SlotTable,
        definitions: &Defs,
        folded: &mut i32,
    ) -> SemanticExpression {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &created.kind
        else {
            return created.clone();
        };
        if arguments.is_empty() {
            return created.clone();
        }

        let mut changed = false;
        let mut new_arguments: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for (index, argument) in arguments.iter().enumerate() {
            let by_ref = !parameter_types.is_empty()
                && index < parameter_types.len()
                && (matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                    || matches!(
                        &parameter_types[index],
                        TypeConstraint::ManagedValue { ty: ctor_val_type, .. }
                            if !Self::is_excluded_system_type(ctor_val_type)
                    ));
            let next = if by_ref {
                Self::replace_if_slot(argument, replacements, definitions, folded)
            } else {
                Self::rewrite_expr(argument, replacements, definitions, false, folded)
            };
            if next != *argument {
                changed = true;
            }
            new_arguments.push(next);
        }

        if !changed {
            return created.clone();
        }
        SemanticExpression::new(
            SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: Arc::from(new_arguments),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            created.ty.clone(),
            created.evidence.clone(),
        )
    }

    fn rewrite_intrinsic(
        intrinsic: &SemanticExpression,
        replacements: &SlotTable,
        definitions: &Defs,
        folded: &mut i32,
    ) -> SemanticExpression {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return intrinsic.clone();
        };
        if Self::is_load(name)
            && !arguments.is_empty()
            && let Some(loaded) = Self::try_replace_value(intrinsic, replacements, definitions)
        {
            *folded += 1;
            return loaded;
        }

        let address = Self::is_load(name) || name.starts_with("ptr.");
        let mut next = intrinsic.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: next_arguments,
            ..
        } = &mut next.kind
        {
            *next_arguments = Arc::from(Self::rewrite_all(
                arguments,
                replacements,
                definitions,
                address,
                folded,
            ));
        }
        next
    }

    fn replace_if_slot(
        expression: &SemanticExpression,
        replacements: &SlotTable,
        definitions: &Defs,
        folded: &mut i32,
    ) -> SemanticExpression {
        if let Some(replaced) = Self::try_replace_value(expression, replacements, definitions) {
            *folded += 1;
            return replaced;
        }

        Self::rewrite_expr(expression, replacements, definitions, false, folded)
    }

    fn try_replace_value(
        expression: &SemanticExpression,
        replacements: &SlotTable,
        definitions: &Defs,
    ) -> Option<SemanticExpression> {
        // load.compound(sp, N) / load.unknown(sp, N) 的 N 是位移，不是「先对上
        // sp+0 再另算」。out 槽经常在 sp+8，调用实参是 add(sp, 8)，读回却是
        // 基址 + 立即数两个操作数。位移必须先并进地址，才能对上那个槽。
        if let Some(loaded) = Self::try_load_address(expression, definitions, None)
            && let Some((load_slot, from_load, load_relative)) =
                Self::try_slot(loaded, replacements)
        {
            // 从槽起点读、却比槽里的值窄（`ldp q0, q1, [entry]` 一路 16 字节，Entry 有 48）：读的是值的前一段，
            // 不是整颗值。照「值 + 位移」的读法留着，后面的整段拷贝折叠才能把几段拼回一次整体赋值。
            // `ldp` 的令牌仍是 load.compound：各路按 lane 宽解（TrackSection.GetBoundsCorners 的 `ldp s0, s1, [b]`），
            // 改名成 load.unknown 之后第一路被当成整段 8 字节的读，绑成整颗 b.center。
            let partial = load_relative == 0
                && matches!(
                    &expression.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } if *access_width > 0
                )
                && replacements.size_at(&load_slot).is_some_and(|size| {
                    matches!(
                        &expression.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { access_width, .. }
                            if *access_width < size
                    )
                });
            if load_relative == 0 && !partial {
                return Some(from_load);
            }
            let intrinsic_name = match &expression.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "load.compound" =>
                {
                    Arc::from("load.compound")
                }
                _ => Arc::from(LoadUnknownTrace::name("StackByRefFolding")),
            };
            let access_width = match &expression.kind {
                SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
                _ => 0,
            };
            return Some(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: intrinsic_name,
                    arguments: Arc::from(vec![
                        from_load,
                        Self::constant_expr(load_relative, &expression.evidence),
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ));
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let Some(inner) = Self::try_replace_value(&arguments[0], replacements, definitions)
            && Self::is_zero_offset(&arguments[1])
            && !Self::narrower_than(expression, &inner)
        {
            return Some(inner);
        }

        // 值视图的局部拷贝（`defCopyRef = def`，其中 def 已不是 ManagedByRef 地址而是解引用后的值）
        // 是某一时刻的值快照，不是 byref 参数槽的地址别名。
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && definitions.get(id).is_some_and(|copied_def| {
                matches!(copied_def.kind, SemanticExpressionKind::Parameter { .. })
                    && !matches!(copied_def.ty, TypeConstraint::ManagedByRef { .. })
            })
        {
            return None;
        }

        let address = Self::try_canonical_address(expression, definitions, None)?;
        let (_, replacement, relative) = Self::try_slot(address, replacements)?;
        if relative != 0 {
            return None;
        }
        Some(replacement)
    }

    fn without_by_ref_parameter_slots(replacements: &SlotTable) -> SlotTable {
        let has_parameter_slot = replacements
            .keys()
            .any(|key| key.kind == AddressKind::Parameter);
        if !has_parameter_slot {
            return replacements.clone();
        }

        let filtered: IndexMap<AddressKey, SemanticExpression> = replacements
            .iter()
            .filter(|(key, _)| key.kind != AddressKind::Parameter)
            .map(|(key, value)| (*key, value.clone()))
            .collect();
        SlotTable::plain(filtered)
    }

    /// 宽 w 的 lane 从更宽的值里取是位切片（`fmov s0, w1` 读的是低 4 字节），不是整颗值。
    fn narrower_than(lane: &SemanticExpression, value: &SemanticExpression) -> bool {
        let width = ProposalVerifier::width_of(&lane.ty);
        width > 0
            && (matches!(value.ty, TypeConstraint::ManagedValue { .. })
                || ProposalVerifier::width_of(&value.ty) > width)
    }

    fn try_slot(
        address: AddressKey,
        replacements: &SlotTable,
    ) -> Option<(AddressKey, SemanticExpression, i64)> {
        let mut best: Option<AddressKey> = None;
        for start in replacements.keys() {
            if start.kind != address.kind
                || start.id != address.id
                || start.offset > address.offset
                || !replacements.covers(start, address.offset)
            {
                continue;
            }
            if best.is_none_or(|best| start.offset > best.offset) {
                best = Some(*start);
            }
        }

        let chosen = best?;
        let replacement = replacements.get(&chosen)?.clone();
        Some((chosen, replacement, address.offset - chosen.offset))
    }

    fn try_store_address(
        statement: &SemanticStatement,
        definitions: &Defs,
        block_defs: &Defs,
    ) -> Option<(AddressKey, SemanticExpression)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let value = arguments[0].clone();
        let address = match arguments.len() {
            2 => Self::try_canonical_address(&arguments[1], definitions, Some(block_defs))?,
            3 => {
                if let Some(offset) = Self::try_constant(&arguments[2])
                    && let Some(basis) =
                        Self::try_canonical_address(&arguments[1], definitions, Some(block_defs))
                {
                    AddressKey {
                        offset: basis.offset + offset,
                        ..basis
                    }
                } else {
                    Self::try_canonical_address(&arguments[2], definitions, Some(block_defs))?
                }
            }
            4 => {
                let offset = Self::try_constant(&arguments[3])?;
                let basis =
                    Self::try_canonical_address(&arguments[2], definitions, Some(block_defs))?;
                AddressKey {
                    offset: basis.offset + offset,
                    ..basis
                }
            }
            _ => return None,
        };
        Some((address, value))
    }

    /// `store.compound(v0, v1, dest, off)` 的第二路。三实参且第三不是
    /// 立即数位移时，第二实参也是 leftover。
    fn store_leftover(statement: &SemanticStatement) -> Option<SemanticExpression> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound" {
            return None;
        }
        match arguments.len() {
            4 => Some(arguments[1].clone()),
            3 if Self::try_constant(&arguments[2]).is_none() => Some(arguments[1].clone()),
            _ => None,
        }
    }

    fn try_load_address(
        expression: &SemanticExpression,
        definitions: &Defs,
        block_defs: Option<&Defs>,
    ) -> Option<AddressKey> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.compound" | "load.unknown") || arguments.is_empty() {
            return None;
        }
        let basis = Self::try_canonical_address(&arguments[0], definitions, block_defs)?;
        let displacement = if arguments.len() >= 2 {
            Self::try_constant(&arguments[1])?
        } else {
            0
        };
        Some(AddressKey {
            offset: basis.offset + displacement,
            ..basis
        })
    }

    /// 槽地址统一剥到同一个根再记键。`x8 = sp + 3152`（sret）与
    /// `load.compound(sp, 3152)` 在大帧序言下会分别停在帧减法的前后两侧，
    /// 只 Deref 顶层局部会把同一块槽记成两个键。
    fn try_canonical_address(
        expression: &SemanticExpression,
        definitions: &Defs,
        block_defs: Option<&Defs>,
    ) -> Option<AddressKey> {
        let (root, offset) =
            FrameAddresses::try_flatten(expression, definitions, block_defs, false);
        match &root.kind {
            SemanticExpressionKind::Local { id, .. } => Some(AddressKey {
                kind: AddressKind::Local,
                id: *id,
                offset,
            }),
            SemanticExpressionKind::Parameter { index, .. } => Some(AddressKey {
                kind: AddressKind::Parameter,
                id: *index,
                offset,
            }),
            _ => Self::try_address(expression),
        }
    }

    fn try_address(expression: &SemanticExpression) -> Option<AddressKey> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(AddressKey {
                kind: AddressKind::Local,
                id: *id,
                offset: 0,
            }),
            SemanticExpressionKind::Parameter { index, .. } => Some(AddressKey {
                kind: AddressKind::Parameter,
                id: *index,
                offset: 0,
            }),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add")
                && Self::try_constant(right).is_some() =>
            {
                let basis = Self::try_address(left)?;
                Some(AddressKey {
                    offset: basis.offset + Self::try_constant(right).unwrap(),
                    ..basis
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") && Self::try_constant(left).is_some() => {
                let basis = Self::try_address(right)?;
                Some(AddressKey {
                    offset: basis.offset + Self::try_constant(left).unwrap(),
                    ..basis
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub")
                && Self::try_constant(right).is_some() =>
            {
                let basis = Self::try_address(left)?;
                Some(AddressKey {
                    offset: basis.offset - Self::try_constant(right).unwrap(),
                    ..basis
                })
            }
            _ => None,
        }
    }

    fn is_load(name: &str) -> bool {
        matches!(
            name,
            "load.unknown" | "load.compound" | "load.compound_part"
        )
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::Constant { value, .. } => {
                matches!(value, ConstValue::Null) || value.is_zero()
            }
            _ => false,
        }
    }

    fn is_zero_offset(expression: &SemanticExpression) -> bool {
        Self::try_constant(expression) == Some(0)
    }

    fn try_constant(expression: &SemanticExpression) -> Option<i64> {
        SemanticConstants::try_int64(expression)
    }

    fn constant_expr(value: i64, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression::constant(
            ConstValue::I64(value),
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        )
    }

    // 新号要越过方法里出现过的每一个局部，不只是被整体赋值的那些：只按字段写入的值类型局部
    // （`v.x = …`）、只作 out 实参的局部同样占着号，撞号会把两个变量并成一个。
    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = -1i32;
        for expression in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                max = max.max(*id);
            }
        }
        max + 1
    }
}
