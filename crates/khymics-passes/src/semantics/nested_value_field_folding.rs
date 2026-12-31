//! Port of `Khymics.Decompiler/Semantics/NestedValueFieldFolding.cs` (1460 lines).
//!
//! 偏移落在值类型字段内部的读写：`ldr x8, [this, #120]`，而 `this` 上 112 处是
//! 24 字节的结构体字段 `price`——源码是 `this.price.hiddenValue`。
//!
//! 按字段起点查表只认字段开头，这类访问留成 `load.unknown(this, 120)` /
//! `store.unknown(v, this, 120)`。这里先问「哪个值类型字段包住了这个偏移」，再在那个
//! 字段的类型里按相对偏移找子字段，可以递归几层。只有子字段起点正好对上、宿主类型已知
//! 时才折；对不上就原样留下。宽 SIMD 从同构尾巴中间起读时绑到起点字段，
//! `load.compound_part` 再按相邻关系拆。与 Unity / metadata 版本无关。
//!
//! NOTE(port): C# `Apply` 里 `IL2CPP_TRACE_LANEDROP=1` 的诊断分支用
//! `AccessPathFolding.ComputedStoreSlicer`（Rust `access_path_folding_slice::ComputedStoreSlicer::new`
//! 只收 `Arc<dyn IInstanceFieldLookup>`，本文件的 `apply` 签名只有 `&dyn IInstanceFieldLookup`，
//! 无法升格为 `'static` 的 `Arc`），故该 trace-only 分支在此跳过（不打印 `[store-drop]`，
//! 语义结果不受影响）；其余逻辑逐行对应 C#。

use std::cell::Cell;
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::compiler_generated_names::CompilerGeneratedNames;
use super::runtime_structure_queries::RuntimeStructureQueries;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};
use super::semantic_value_stability::SemanticValueStability;
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::wide_access_evidence::WideAccessEvidence;

/// C# `record NestedValueFieldFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct NestedValueFieldFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct NestedValueFieldFolding;

struct WideHeadCopy {
    target: Arc<SemanticExpression>,
    source: Arc<SemanticExpression>,
    width: i32,
    whole: SemanticStatement,
    pieces: Vec<SemanticStatement>,
}

#[derive(Clone, Copy)]
struct FieldSite {
    offset: i64,
    size: i32,
}

const MAXIMUM_DEPTH: i32 = 4;

impl NestedValueFieldFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> NestedValueFieldFoldingResult {
        let Some(lookup) = lookup else {
            return NestedValueFieldFoldingResult { method, folded: 0 };
        };

        // C# `IL2CPP_TRACE_LANEDROP=1`：一次写收成了字段赋值，按指令宽度盖住的叶子里却有没写到的（`[store-drop]`，只打印）。
        let trace_lane_drop = crate::cached_env!("IL2CPP_TRACE_LANEDROP") == Some("1");

        let context = method.method.declaring_type.clone();
        let definitions = SemanticDefinitions::collect(&method);
        let stability = SemanticValueStability::new(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded: i32 = 0;
        // NOTE(port): C# 的 `AccessPathFolding.ComputedStoreSlicer? slicer` 懒构造只服务于
        // 上面的 trace-only 分支；Rust 签名收 `&dyn` 无法升格为其构造所需的
        // `Arc<dyn IInstanceFieldLookup>`，故不构造（见文件头 NOTE）。
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            let mut index: usize = 0;
            while index < block.statements.len() {
                let statement = &block.statements[index];
                let statement_index = index as i32;
                if Self::is_empty_struct_zero(statement, lookup, &context)
                    || Self::is_redundant_padding_zero(
                        statement,
                        &method,
                        block,
                        statement_index,
                        lookup,
                        &context,
                        &definitions,
                    )
                {
                    folded += 1;
                    changed = true;
                    index += 1;
                    continue;
                }

                if let Some((first, second)) = Self::try_nested_pair_store(
                    statement,
                    lookup,
                    &context,
                    &definitions,
                    &stability,
                    block.id,
                    statement_index,
                ) {
                    folded += 2;
                    changed = true;
                    statements.push(first);
                    statements.push(second);
                    index += 1;
                    continue;
                }

                if let Some(wide) = Self::try_wide_head_copy(statement, lookup, &context) {
                    folded += 1;
                    changed = true;
                    // x0:x1 的另一半（偏移 8 起的字段）紧挨着从同一颗值拷过来：两句合起来就是整颗赋值。
                    if !statements.is_empty()
                        && Self::is_tail_copy(
                            statements.last().expect("non-empty"),
                            &wide.target,
                            &wide.source,
                            wide.width,
                            lookup,
                            &context,
                        )
                    {
                        let last = statements.len() - 1;
                        statements[last] = wide.whole;
                        index += 1;
                        continue;
                    }

                    if index + 1 < block.statements.len()
                        && Self::is_tail_copy(
                            &block.statements[index + 1],
                            &wide.target,
                            &wide.source,
                            wide.width,
                            lookup,
                            &context,
                        )
                    {
                        statements.push(wide.whole);
                        index += 2;
                        continue;
                    }

                    statements.extend(wide.pieces);
                    index += 1;
                    continue;
                }

                let folded_cell = Cell::new(folded);
                let next = Self::rewrite_statement(
                    statement,
                    lookup,
                    &context,
                    &definitions,
                    &stability,
                    block.id,
                    statement_index,
                    &folded_cell,
                );
                let new_folded = folded_cell.get();
                changed |= next != *statement || new_folded != folded;
                folded = new_folded;
                if trace_lane_drop
                    && matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && matches!(next.kind, SemanticStatementKind::Assign { .. })
                {
                    // NOTE(port): C# 此处 `(slicer ??= new AccessPathFolding.ComputedStoreSlicer(method, lookup, null)).Unwritten(...)`
                    // 构造 `ComputedStoreSlicer` 需要 `Arc<dyn IInstanceFieldLookup>`，本签名只有
                    // `&dyn IInstanceFieldLookup` 无法升格，故 `[store-drop]` 诊断跳过（trace-only，无语义效果）。
                }
                statements.push(next);
                index += 1;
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
            NestedValueFieldFoldingResult { method, folded: 0 }
        } else {
            NestedValueFieldFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn stable_deref(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
    ) -> Arc<SemanticExpression> {
        let mut current = Arc::new(expression.clone());
        let mut visited: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            let Some(defined) = definitions.get(id) else {
                break;
            };
            if !visited.insert(*id)
                || !stability.is_stable_at(*id, defined, block_id, statement_index)
            {
                break;
            }
            current = defined.clone();
        }
        current
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        if let Some((target, value, evidence)) =
            Self::try_nested_store(statement, lookup, context, definitions)
        {
            folded.set(folded.get() + 1);
            let rewritten_value = Self::rewrite_expression(
                &value,
                lookup,
                context,
                definitions,
                stability,
                block_id,
                statement_index,
                folded,
            );
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target,
                    value: rewritten_value,
                },
                evidence,
            };
        }

        if let Some(drilled) =
            Self::try_drill_struct_assign(statement, lookup, context, definitions)
        {
            folded.set(folded.get() + 1);
            return drilled;
        }

        SemanticExpressionRewrite::statement(
            statement,
            &|expression: Arc<SemanticExpression>| {
                Self::rewrite_load(
                    expression,
                    lookup,
                    context,
                    definitions,
                    stability,
                    block_id,
                    statement_index,
                    folded,
                )
            },
            false,
        )
    }

    fn rewrite_load(
        current: Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some(lane) = Self::try_packed_lane_field(
            &current,
            lookup,
            context,
            definitions,
            stability,
            block_id,
            statement_index,
        ) {
            folded.set(folded.get() + 1);
            return lane;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 2
            && let Some(offset) = SemanticConstants::try_int64(&arguments[1])
            && let Some(field) = Self::try_nested_field(
                &arguments[0],
                offset,
                Self::observed_width(&current),
                lookup,
                context,
                definitions,
                &current.evidence,
                true,
            )
        {
            folded.set(folded.get() + 1);
            return field;
        }

        // 单实参零位移读（`load.unknown(val)`，如 FrameVariableRecovery.WideCopies 对偏移 0 省略了位移参数）：
        // 仅当读宽明确且不是整颗同型值解引用时，按偏移 0 解出子字段（如 Nullable<Vector3>.hasValue）。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 1
        {
            let zero_address = &arguments[0];
            if let Some(zero_width) = Self::observed_width(&current).filter(|width| *width > 0) {
                // C# 的否定模式：地址与读结果同为同一定义的值类型整颗解引用时不折。
                let whole_same_type = match (&zero_address.ty, &current.ty) {
                    (
                        TypeConstraint::ManagedValue { ty: addr_val, .. },
                        TypeConstraint::ManagedValue { ty: load_val, .. },
                    ) => TypeKey::same_definition(addr_val, load_val),
                    _ => false,
                };
                if !whole_same_type
                    && let Some(zero_field) = Self::try_nested_field(
                        zero_address,
                        0,
                        Some(zero_width),
                        lookup,
                        context,
                        definitions,
                        &current.evidence,
                        true,
                    )
                {
                    folded.set(folded.get() + 1);
                    return zero_field;
                }
            }
        }

        current
    }

    /// SIMD 寄存器上的 `load.compound_part(v, i)`：底座已经是字段时，
    /// lane i 就是紧挨着的同构字段；底座还是宽 `load.compound` 时，
    /// 先按同构尾巴绑到起点字段再偏 i 个。
    /// 局部必须在本句处定义仍稳定（按需经 `SemanticValueStability` 校验），避免在源值类型或内存被改写后重读字段。
    fn try_packed_lane_field(
        current: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return None;
        }
        let aggregate = &arguments[0];
        let lane = &arguments[1];
        let index = SemanticConstants::try_int64(lane)?;
        if !(0..=7).contains(&index) {
            return None;
        }

        let host = Self::stable_deref(aggregate, definitions, stability, block_id, statement_index);
        if matches!(host.kind, SemanticExpressionKind::Field { .. }) {
            return Self::adjacent_field(&host, index as i32, lookup, context, &current.evidence);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: host_name,
            arguments: host_arguments,
            ..
        } = &host.kind
            && matches!(host_name.as_ref(), "load.unknown" | "load.compound")
            && host_arguments.len() == 2
            && let Some(offset) = SemanticConstants::try_int64(&host_arguments[1])
            && let Some(start) = Self::try_nested_field(
                &host_arguments[0],
                offset,
                Self::observed_width(&host),
                lookup,
                context,
                definitions,
                &current.evidence,
                false,
            )
            && matches!(start.kind, SemanticExpressionKind::Field { .. })
        {
            return Self::adjacent_field(&start, index as i32, lookup, context, &current.evidence);
        }

        None
    }

    fn adjacent_field(
        field: &SemanticExpression,
        index: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return None;
        };
        if index == 0 && Self::homogeneous_lane_size(&field.ty).is_some() {
            return Some(Arc::new(field.clone()));
        }

        if index <= 0 || Self::homogeneous_lane_size(&field.ty).is_none() {
            return None;
        }

        let adjacent = if *is_static {
            None
        } else {
            lookup.find_adjacent_instance_field(
                &key.declaring_type,
                &key.name,
                index,
                Some(context),
            )
        };
        let adjacent = adjacent?;
        if !Self::same_homogeneous_kind(&field.ty, &adjacent.ty) {
            return None;
        }

        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: adjacent.key.clone(),
                receiver: receiver.clone(),
                is_static: *is_static,
            },
            adjacent.ty.clone(),
            evidence.clone(),
        )))
    }

    /// 成对写 `stp q1, q0, [this, #192]`：两个寄存器都写进内存，第二路落在 `[addr + 一路宽]`。两路各自正好落在一个同宽字段上时
    /// 两路都写（ProFlareElement 的构造：ElementTint 取常量池的 (1, 1, 1, 0.33)，紧挨着的 SubElementColor_Start 取广播的 Color.white）。
    /// 以前第二路是一颗结构体就被当成「旁边无关的寄存器」丢掉，SubElementColor_Start 的初值整个没了。
    fn try_nested_pair_store(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
    ) -> Option<(SemanticStatement, SemanticStatement)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound" || arguments.len() != 4 || *access_width <= 0 {
            return None;
        }
        let width = *access_width;
        if width % 2 != 0 {
            return None;
        }
        let value = &arguments[0];
        let leftover = &arguments[1];
        let address = &arguments[2];
        let displacement = &arguments[3];
        let offset = SemanticConstants::try_int64(displacement)?;

        let lane = width / 2;
        let low = Self::try_nested_field(
            address,
            offset,
            Some(lane),
            lookup,
            context,
            definitions,
            &statement.evidence,
            false,
        )?;
        if !matches!(low.kind, SemanticExpressionKind::Field { .. }) {
            return None;
        }
        let first = Self::whole(&low, value);
        if Self::pair_stored_bytes(lookup, &first.ty, context) != Some(lane) {
            return None;
        }
        let high = Self::try_nested_field(
            address,
            offset + lane as i64,
            Some(lane),
            lookup,
            context,
            definitions,
            &statement.evidence,
            false,
        )?;
        if !matches!(high.kind, SemanticExpressionKind::Field { .. }) {
            return None;
        }
        let second = Self::whole(&high, leftover);
        if Self::pair_stored_bytes(lookup, &second.ty, context) != Some(lane) {
            return None;
        }

        let folded = Cell::new(0);
        let first_value = Self::rewrite_expression(
            value,
            lookup,
            context,
            definitions,
            stability,
            block_id,
            statement_index,
            &folded,
        );
        let second_value = Self::rewrite_expression(
            leftover,
            lookup,
            context,
            definitions,
            stability,
            block_id,
            statement_index,
            &folded,
        );
        Some((
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: first,
                    value: first_value,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: second,
                    value: second_value,
                },
                evidence: statement.evidence.clone(),
            },
        ))
    }

    fn pair_stored_bytes(
        lookup: &dyn IInstanceFieldLookup,
        ty: &TypeConstraint,
        context: &TypeKey,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => {
                lookup.unboxed_instance_size(key, Some(context))
            }
            _ => Self::width_of(ty),
        }
    }

    /// 写进去的值本身就是外层那颗值类型（DebugAnalyticsLog 的 `stp x0, x8, [this, #Timestamp]`，x0 是 get_Now() 返回的整颗 DateTime）：
    /// 目标是整颗字段。单字段结构体的首字段与它同宽，按宽度钻进去会写成 `Timestamp._dateData = now`。
    fn whole(
        field: &Arc<SemanticExpression>,
        stored: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Field {
            receiver: Some(parent),
            ..
        } = &field.kind
            && let TypeConstraint::ManagedValue {
                ty: parent_type, ..
            } = &parent.ty
            && let TypeConstraint::ManagedValue {
                ty: stored_type, ..
            } = &stored.ty
            && TypeKey::same_definition(parent_type, stored_type)
        {
            return Self::whole(parent, stored);
        }
        field.clone()
    }

    fn try_nested_store(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        EvidenceSet,
    )> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };

        let (value, address, displacement): (
            &SemanticExpression,
            &SemanticExpression,
            &SemanticExpression,
        ) = match (name.as_ref(), arguments.len()) {
            ("store.unknown", 3) => (&arguments[0], &arguments[1], &arguments[2]),
            // 一对 q 寄存器（总宽超过 16 字节，每路 16 字节）：一路装不下另一路的值，第二路是一次真写。只写第一路会把它静默丢掉
            // （JSONNode.ValueEnumerator：`stp q1, q0, [x0, #0x20]` 的 q0 是 m_Array 的前 16 字节，以前只剩 `m_Object._current.value = null`）。
            ("store.compound", 4)
                if *access_width <= 16
                    && Self::is_unrelated_compound_leftover(&arguments[1], definitions) =>
            {
                (&arguments[0], &arguments[2], &arguments[3])
            }
            ("store.compound", 3) => (&arguments[0], &arguments[1], &arguments[2]),
            _ => return None,
        };

        let evidence = statement.evidence.clone();
        let offset = SemanticConstants::try_int64(displacement)?;
        let field = Self::try_nested_field(
            address,
            offset,
            if *access_width > 0 {
                Some(*access_width)
            } else {
                Self::width_of(&value.ty)
            },
            lookup,
            context,
            definitions,
            &evidence,
            false,
        )?;
        if Self::spills_past(
            &field,
            value,
            address,
            offset,
            *access_width,
            lookup,
            context,
            definitions,
        ) {
            return None;
        }
        if name.as_ref() == "store.compound" && *access_width > 0 {
            if let TypeConstraint::ManagedValue {
                ty: field_val_type, ..
            } = &field.ty
                && !matches!(value.ty, TypeConstraint::ManagedValue { .. })
                && !matches!(value.kind, SemanticExpressionKind::Constant { .. })
                && let Some(field_val_size) =
                    lookup.unboxed_instance_size(field_val_type, Some(context))
                && field_val_size > *access_width
            {
                return None;
            }
        }
        Some((field, Arc::new(value.clone()), evidence))
    }

    /// 这次写比落到的字段宽，寄存器里多出来的字节又是值的一部分、落在宿主里紧跟着的字段上：不是这个字段的赋值。
    /// `stur q1, [x19, #0x18]` 把四条 lane 写进相邻的两颗 Vector2（g2 TerrainGLBExporter.BuildExportArea 的 UvMin、UvMax），收成 `UvMin = …`
    /// 就把后两条静默丢了。整条留着，语义阶段末尾按叶子切的那一趟（`AccessPathFolding.SliceLeftoverStores`）接着认。
    /// 值类型的值只到它自己的体积为止（`str q0` 写一颗 12 字节的 Vector3，第 4 条 lane 不是它的）；多出来的字节全落在填充上的照旧。
    fn spills_past(
        field: &SemanticExpression,
        value: &SemanticExpression,
        address: &SemanticExpression,
        offset: i64,
        written: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let landed = match &field.ty {
            TypeConstraint::ManagedValue { ty: nested, .. } => {
                lookup.unboxed_instance_size(nested, Some(context))
            }
            _ => Self::width_of(&field.ty),
        };
        let carried = match &value.ty {
            TypeConstraint::ManagedValue { ty: whole, .. } => std::cmp::min(
                lookup
                    .unboxed_instance_size(whole, Some(context))
                    .unwrap_or(written),
                written,
            ),
            _ => written,
        };
        let Some(bytes) = landed.filter(|bytes| *bytes > 0) else {
            return false;
        };
        if carried <= bytes {
            return false;
        }
        let derefed_address = SemanticDefinitions::deref(&Arc::new(address.clone()), definitions);
        let Some(owner) = Self::owner_of(&derefed_address, lookup, context) else {
            return false;
        };

        for at in offset + bytes as i64..offset + written as i64 {
            if lookup
                .find_instance_field(&owner, at, Some(context))
                .is_some()
                || lookup
                    .find_enclosing_value_field(&owner, at, Some(context))
                    .is_some()
            {
                return true;
            }
        }

        false
    }

    fn rewrite_expression(
        expression: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            Arc::new(expression.clone()),
            &|current: Arc<SemanticExpression>| {
                Self::rewrite_load(
                    current,
                    lookup,
                    context,
                    definitions,
                    stability,
                    block_id,
                    statement_index,
                    folded,
                )
            },
            false,
        )
    }

    /// 宿主类型已知、偏移不是任何字段起点、却落在某个值类型字段之内：
    /// 递归进那个字段，直到相对偏移正好是某个子字段的起点。
    fn try_nested_field(
        receiver: &SemanticExpression,
        mut offset: i64,
        access_width: Option<i32>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        evidence: &EvidenceSet,
        is_load: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let mut original: SemanticExpression = receiver.clone();
        let mut resolved = SemanticDefinitions::deref(&Arc::new(receiver.clone()), definitions);
        // 指针常位移加法（如 `x21 = ptr.add(324, this)` 之上再 `load.unknown(x21, 56)`）绝不能忽略常位移而直接把
        // `ptr.add(324, this)` 当成 offset=0 的宿主接收者（否则会静默错解成 `this+56` 字段并产生 `this.f324.f56` 错码）。
        // 剥开全部常位移并累加到 offset；若是动态指针加法（偏移非常量），则不猜测宿主字段。
        for _peel in 0..8 {
            if let Some((inner_base, delta, is_dynamic)) = Self::try_peel_pointer_add(&resolved) {
                if is_dynamic {
                    return None;
                }
                offset += delta;
                original = (*inner_base).clone();
                resolved = SemanticDefinitions::deref(&inner_base, definitions);
                continue;
            }
            break;
        }

        // klass 指针（TypeInfo 槽的值）上的位移是 Il2CppClass 的字段（vtable、static_fields、rgctx……），不是这个类型的 C# 实例字段。
        // IR 把 `metadata.type:T` 定成 ref T，按实例字段表一查，static_fields（0xb8）就解成了恰好在那个位移上的实例字段
        // （LTDescr.callback 里写 newVect 的静态存储基址成了 `LTDescr.spriteRen`）。UnknownLoadFolding 早就按这条不变量拦着。
        if RuntimeStructureQueries::is_type_info_operand(&resolved, definitions) {
            return None;
        }

        let owner = Self::owner_of(&resolved, lookup, context)?;

        // 局部的到达定义经常是 new T() 或一次调用。类型从那次定义上取，
        // 字段仍挂在局部 / 参数上。把接收者换成分配或调用会把同一次求值再做一遍，
        // 源码里只有一个对象。与 Unity / metadata 版本无关。
        let resolved_is_alloc_or_call = matches!(
            resolved.kind,
            SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::Call { .. }
        ) || matches!(
            &resolved.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref().starts_with("call.")
        );
        let original_is_local_or_parameter = matches!(
            original.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        );
        let receiver_expr: SemanticExpression =
            if resolved_is_alloc_or_call && original_is_local_or_parameter {
                original.clone()
            } else {
                (*resolved).clone()
            };

        if let Some(exact) = lookup.find_instance_field(&owner, offset, Some(context)) {
            return Self::bind_exact_field(
                exact,
                &receiver_expr,
                access_width,
                lookup,
                context,
                evidence,
                &owner,
                offset,
                0,
                is_load,
            );
        }

        let mut current: SemanticExpression = receiver_expr;
        let mut current_owner: TypeKey = owner;
        let mut remaining = offset;
        for _depth in 0..MAXIMUM_DEPTH {
            let Some((enclosing, start)) =
                lookup.find_enclosing_value_field(&current_owner, remaining, Some(context))
            else {
                return None;
            };
            let inner_type = match &enclosing.ty {
                TypeConstraint::ManagedValue { ty: inner, .. } => inner.clone(),
                _ => return None,
            };

            current = SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: enclosing.key.clone(),
                    receiver: Some(Arc::new(current.clone())),
                    is_static: false,
                },
                enclosing.ty.clone(),
                evidence.clone(),
            );
            current_owner = inner_type;
            remaining -= start;
            if let Some(leaf) = lookup.find_instance_field(&current_owner, remaining, Some(context))
            {
                // 读写宽度若比叶子字段宽（一次搬两个字段），这不是单个字段的访问。
                // 但 remaining==0 且宽度仍罩得住这颗值类型时，源码是整颗嵌套结构体
                // （ldp 读 Settings / TaaSettings），留给 compound_part 拆分量。
                // 从结构体中间的同构标量起读一整颗 SIMD（TaaSettings.sharpen
                // 起的 16 字节、两条相邻引用的 ldp），或 8 字节寄存器宽读跨过枚举/标量与紧邻字段时，
                // 绑到起点字段并保留 WideAccessEvidence 供 RegisterWordFieldFolding 拆出后续字段。
                let mut wide_access_rejected = false;
                if let (Some(width), Some(leaf_width)) =
                    (access_width, Self::stored_bytes(lookup, &leaf.ty, context))
                    && width > leaf_width
                {
                    if Self::promoted_without_overlap(
                        lookup,
                        &current_owner,
                        remaining,
                        width,
                        &leaf.ty,
                        leaf_width,
                        context,
                    ) {
                        return Some(Self::make_field(
                            leaf.key.clone(),
                            Arc::new(current.clone()),
                            leaf.ty.clone(),
                            evidence.clone(),
                        ));
                    }

                    if remaining == 0
                        && Self::fits_enclosing(lookup, &current_owner, access_width, context)
                    {
                        return Some(Arc::new(current.clone()));
                    }

                    if Self::covers_homogeneous_tail(
                        lookup,
                        &current_owner,
                        remaining,
                        width,
                        context,
                    ) || (is_load && width == 8)
                    {
                        return Some(Self::make_field(
                            leaf.key.clone(),
                            Arc::new(current.clone()),
                            leaf.ty.clone(),
                            WideAccessEvidence::tag(evidence, width, remaining),
                        ));
                    }
                    wide_access_rejected = true;
                }
                if wide_access_rejected {
                    return None;
                }

                return Some(Self::make_field(
                    leaf.key.clone(),
                    Arc::new(current.clone()),
                    leaf.ty.clone(),
                    evidence.clone(),
                ));
            }

            if remaining == 0 && Self::fits_enclosing(lookup, &current_owner, access_width, context)
            {
                return Some(Arc::new(current.clone()));
            }
        }

        None
    }

    fn try_peel_pointer_add(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, i64, bool)> {
        let (left, right): (Arc<SemanticExpression>, Arc<SemanticExpression>) =
            match &expression.kind {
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
                } if operator.as_ref() == "+" => (left.clone(), right.clone()),
                _ => return None,
            };

        if let Some(left_const) = SemanticConstants::try_int64(&left)
            && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
        {
            return Some((right, left_const, false));
        }

        if let Some(right_const) = SemanticConstants::try_int64(&right)
            && !matches!(left.kind, SemanticExpressionKind::Constant { .. })
        {
            return Some((left, right_const, false));
        }

        Some((Arc::new(expression.clone()), 0, true))
    }

    /// 早一趟已经把 `str w` 收成 `settings = 2`。结构体比这次写大，
    /// 或只有一个同宽标量时，源码写的是 0 号字段（`fxaaSettings.preset`）。
    /// 枚举的 `value__` 不是源码字段。整颗 `new Settings(...)` 不拆。
    fn try_drill_struct_assign(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Field {
            is_static: false, ..
        } = &target.kind
        else {
            return None;
        };
        let inner = match &target.ty {
            TypeConstraint::ManagedValue { ty: inner, .. } => inner.clone(),
            _ => return None,
        };
        if let TypeConstraint::ManagedValue { ty: value_type, .. } = &value.ty
            && TypeKey::same_definition(value_type, &inner)
        {
            return None;
        }
        // 值就是这个值类型的一次构造（定型可能被别的趟标成了引用）：整颗赋值，不是写 0 号字段。
        if let SemanticExpressionKind::NewObject {
            object_type: constructed,
            ..
        } = &value.kind
            && TypeKey::same_definition(constructed, &inner)
        {
            return None;
        }
        // 值是一次调用的结果、调用返回的就是这个值类型：写了多宽看值是怎么来的，不看局部此刻挂着的类型——
        // `x0 = e.get_Current()` 的调用已经定成 KeyValuePair（x0:x1 两格返回），局部还挂着共享代码里的 `ref T`（8 字节），
        // 按它量就成了「只写了首字段」，`<>2__current = e.Current` 钻成 `<>2__current.key = …`，value 那半丢了。
        let derefed_value = SemanticDefinitions::deref(value, definitions);
        if let TypeConstraint::ManagedValue { ty: produced, .. } = &derefed_value.ty
            && TypeKey::same_definition(produced, &inner)
        {
            return None;
        }
        let head = lookup.find_instance_field(&inner, 0, Some(context))?;
        if head.key.name.as_ref() == "value__" {
            return None;
        }
        if !Self::access_stops_at_head(lookup, &head, &inner, Self::width_of(&value.ty), context) {
            return None;
        }

        let written = Self::bool_bits(value, &head.ty);
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Self::make_field(
                    head.key.clone(),
                    target.clone(),
                    head.ty.clone(),
                    statement.evidence.clone(),
                ),
                value: Arc::new(written),
            },
            evidence: statement.evidence.clone(),
        })
    }

    /// 9–16 字节的非 HFA 值类型 X 经 x0:x1 写进同类型的存储 S：x0 那次写在降层被收成整颗赋值 `S = x0`，
    /// x0 随后被宽读折叠收成 X 的首字段（读宽 8、起点 0 记在证据里，`WideAccessEvidence`）。这次写搬的是 X 的
    /// [0, 8)：首字段之后、8 字节之内的字段也在里面。sanandreas PedManager 构造里 FocusPointParameters
    /// （bool hasRevealRadius、float revealRadius、float timeToKeepRevealingAfterRemoved）以前钻成了
    /// `S.hasRevealRadius = X.hasRevealRadius`，revealRadius 丢了。这里给出整颗写和 [0, 8) 里逐字段的写。
    fn try_wide_head_copy(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<WideHeadCopy> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        if !matches!(
            &target.kind,
            SemanticExpressionKind::Field {
                is_static: false,
                ..
            }
        ) {
            return None;
        }
        let inner = match &target.ty {
            TypeConstraint::ManagedValue { ty: inner, .. } => inner.clone(),
            _ => return None,
        };
        let SemanticExpressionKind::Field {
            key: head_key,
            is_static: false,
            receiver: Some(source),
            ..
        } = &value.kind
        else {
            return None;
        };
        let source_type = match &source.ty {
            TypeConstraint::ManagedValue {
                ty: source_type, ..
            } => source_type.clone(),
            _ => return None,
        };
        if !TypeKey::same_definition(&inner, &source_type) {
            return None;
        }
        let (width, wide_offset) = WideAccessEvidence::read(&value.evidence)?;
        if wide_offset != 0 {
            return None;
        }
        let head_bytes = Self::stored_bytes(lookup, &value.ty, context)?;
        if head_bytes >= width {
            return None;
        }
        let first = lookup.find_instance_field(&inner, 0, Some(context))?;
        if first.key.name != head_key.name {
            return None;
        }
        let size = lookup.unboxed_instance_size(&inner, Some(context))?;

        let whole = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: source.clone(),
            },
            evidence: statement.evidence.clone(),
        };
        if width >= size {
            return Some(WideHeadCopy {
                target: target.clone(),
                source: source.clone(),
                width,
                whole: whole.clone(),
                pieces: vec![whole],
            });
        }

        let fields_arc = lookup.value_type_instance_fields(&inner, Some(context))?;
        if fields_arc.is_empty() {
            return None;
        }
        let mut fields: Vec<_> = fields_arc.iter().cloned().collect();
        fields.sort_by_key(|field| field.offset);

        let mut pieces: Vec<SemanticStatement> = Vec::new();
        for field in &fields {
            let bytes = Self::stored_bytes(lookup, &field.ty, context)?;
            if field.offset + bytes > width {
                // 跨在这次写的边上的字段说不清写了哪几个字节。
                if field.offset < width {
                    return None;
                }
                continue;
            }

            pieces.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::make_field(
                        field.key.clone(),
                        target.clone(),
                        field.ty.clone(),
                        statement.evidence.clone(),
                    ),
                    value: Self::make_field(
                        field.key.clone(),
                        source.clone(),
                        field.ty.clone(),
                        value.evidence.clone(),
                    ),
                },
                evidence: statement.evidence.clone(),
            });
        }

        Some(WideHeadCopy {
            target: target.clone(),
            source: source.clone(),
            width,
            whole,
            pieces,
        })
    }

    /// `S.f = X.f`：从同一颗值把首段之后剩下的全部字段拷过来（f 起点就是首段的宽、之后再没有别的字段），
    /// 与首段那次写合起来正好是整颗 X。
    fn is_tail_copy(
        statement: &SemanticStatement,
        target: &Arc<SemanticExpression>,
        source: &Arc<SemanticExpression>,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let SemanticStatementKind::Assign {
            target: tail_target,
            value: tail_value,
        } = &statement.kind
        else {
            return false;
        };
        let (
            SemanticExpressionKind::Field {
                key: tail_target_key,
                receiver: Some(tail_owner),
                is_static: false,
            },
            SemanticExpressionKind::Field {
                key: tail_value_key,
                receiver: Some(tail_source),
                is_static: false,
            },
        ) = (&tail_target.kind, &tail_value.kind)
        else {
            return false;
        };
        if tail_target_key.name != tail_value_key.name {
            return false;
        }
        if !SemanticDefinitions::structurally_equal(tail_owner, target) {
            return false;
        }
        if !SemanticDefinitions::structurally_equal(tail_source, source) {
            return false;
        }
        let owner = match &target.ty {
            TypeConstraint::ManagedValue { ty: owner, .. } => owner.clone(),
            _ => return false,
        };
        let Some(tail) = lookup.find_instance_field(&owner, width as i64, Some(context)) else {
            return false;
        };
        if tail.key.name != tail_target_key.name {
            return false;
        }
        let Some(fields) = lookup.value_type_instance_fields(&owner, Some(context)) else {
            return false;
        };
        fields.iter().all(|field| field.offset <= width)
    }

    fn bool_bits(value: &SemanticExpression, field_type: &TypeConstraint) -> SemanticExpression {
        if !matches!(field_type, TypeConstraint::Integer { width, .. } if *width <= 8)
            || !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || (!Self::is_integer_zero(value) && !Self::is_integer_one(value))
        {
            return value.clone();
        }

        let flag = !Self::is_integer_zero(value);
        let mut result = value.clone();
        if let SemanticExpressionKind::Constant { value: raw, .. } = &mut result.kind {
            *raw = if flag {
                ConstValue::I32(1)
            } else {
                ConstValue::I32(0)
            };
        }
        result.ty = field_type.clone();
        result
    }

    fn fits_enclosing(
        lookup: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        access_width: Option<i32>,
        context: &TypeKey,
    ) -> bool {
        lookup
            .unboxed_instance_size(owner, Some(context))
            .is_some_and(|size| size > 0 && access_width.is_none_or(|width| width <= size))
    }

    fn bind_exact_field(
        start: InstanceFieldBinding,
        receiver: &SemanticExpression,
        access_width: Option<i32>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        owner: &TypeKey,
        field_offset: i64,
        depth: i32,
        is_load: bool,
    ) -> Option<Arc<SemanticExpression>> {
        // 4 字节的 str 打在一颗更大的结构体起点上时，源码是它的 0 号字段
        // （Settings.mode / FxaaSettings.preset），不是整颗结构体。
        // 访问宽度盖住整颗时才保留结构体本身。2020–6000 的字段都内嵌，与 metadata 版本无关。
        if depth < MAXIMUM_DEPTH
            && let TypeConstraint::ManagedValue { ty: inner, .. } = &start.ty
            && let Some(head) = lookup.find_instance_field(inner, 0, Some(context))
            && head.key.name.as_ref() != "value__"
            && Self::access_stops_at_head(lookup, &head, inner, access_width, context)
        {
            let parent = SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: start.key.clone(),
                    receiver: Some(Arc::new(receiver.clone())),
                    is_static: false,
                },
                start.ty.clone(),
                evidence.clone(),
            );
            return Self::bind_exact_field(
                head,
                &parent,
                access_width,
                lookup,
                context,
                evidence,
                inner,
                0,
                depth + 1,
                is_load,
            );
        }

        if let TypeConstraint::ManagedValue { ty: whole, .. } = &start.ty {
            let fits = Self::fits_enclosing(lookup, whole, access_width, context);
            let store_covers_whole = !is_load
                && access_width.is_some_and(|store_width| {
                    lookup
                        .unboxed_instance_size(whole, Some(context))
                        .is_some_and(|whole_size| whole_size > 0 && store_width >= whole_size)
                });
            if fits || store_covers_whole {
                return Some(Self::make_field(
                    start.key.clone(),
                    Arc::new(receiver.clone()),
                    start.ty.clone(),
                    evidence.clone(),
                ));
            }
        }

        if let (Some(width), Some(leaf_width)) =
            (access_width, Self::stored_bytes(lookup, &start.ty, context))
            && width > leaf_width
        {
            let promoted = Self::promoted_without_overlap(
                lookup,
                owner,
                field_offset,
                width,
                &start.ty,
                leaf_width,
                context,
            );
            if crate::cached_env!("IL2CPP_TRACE_LANE") == Some("1")
                && start.key.name.as_ref() == "hasValue"
            {
                eprintln!(
                    "[has] bind width={width} promoted={}",
                    if promoted { "True" } else { "False" }
                );
            }

            if promoted {
                return Some(Self::make_field(
                    start.key.clone(),
                    Arc::new(receiver.clone()),
                    start.ty.clone(),
                    evidence.clone(),
                ));
            }

            return if depth > 0 && is_load && width == 8 {
                Some(Self::make_field(
                    start.key.clone(),
                    Arc::new(receiver.clone()),
                    start.ty.clone(),
                    WideAccessEvidence::tag(evidence, width, field_offset),
                ))
            } else {
                None
            };
        }

        if crate::cached_env!("IL2CPP_TRACE_LANE") == Some("1")
            && start.key.name.as_ref() == "hasValue"
        {
            eprintln!(
                "[has] exact-return width={}",
                access_width.map_or_else(|| "-".to_string(), |width| width.to_string())
            );
        }

        Some(Self::make_field(
            start.key.clone(),
            Arc::new(receiver.clone()),
            start.ty.clone(),
            evidence.clone(),
        ))
    }

    fn owner_of(
        receiver: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<TypeKey> {
        if let Some(typed) = Self::managed_owner(&receiver.ty)
            && !Self::is_open_type_parameter(&typed)
        {
            return Some(typed);
        }

        if let SemanticExpressionKind::Field { key, .. } = &receiver.kind {
            for name in Self::field_name_candidates(&key.name) {
                for search in [context.clone(), key.declaring_type.clone()] {
                    if let Some(from_field) =
                        Self::closed_field_type(lookup, &search, &name, context)
                    {
                        return Some(from_field);
                    }
                }
            }
        }

        if let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: call_receiver,
            ..
        } = &receiver.kind
        {
            let call_name: &str = method
                .as_ref()
                .map(|method| method.name.as_ref())
                .unwrap_or_else(|| display_name.as_ref());
            for name in Self::field_name_candidates(&Self::property_stem(call_name)) {
                let searches: [Option<TypeKey>; 3] = [
                    Some(context.clone()),
                    method.as_ref().map(|method| method.declaring_type.clone()),
                    call_receiver
                        .as_ref()
                        .and_then(|recv| Self::managed_owner(&recv.ty)),
                ];
                for search in searches {
                    if let Some(owner) = search
                        && let Some(closed) =
                            Self::closed_field_type(lookup, &owner, &name, context)
                    {
                        return Some(closed);
                    }
                }
            }
        }

        let managed = Self::managed_owner(&receiver.ty);
        SharedGenericUseFolding::concrete_witness(managed.as_ref())
    }

    fn closed_field_type(
        lookup: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        field_name: &str,
        context: &TypeKey,
    ) -> Option<TypeKey> {
        if field_name.is_empty() {
            return None;
        }
        let binding = lookup.find_instance_field_by_name(owner, field_name, Some(context))?;
        let closed = Self::managed_owner(&binding.ty)?;
        if Self::is_open_type_parameter(&closed) {
            return None;
        }
        Some(closed)
    }

    /// 自动属性后备字段 `<X>k__BackingField` 在 metadata 里也可能只登记成
    /// `X`；反过来 get_X / 局部名 `X` 也要能对上后备字段。
    /// 两种名字都问一遍；这是编译器约定，与 Unity 版本无关。
    fn field_name_candidates(name: &str) -> Vec<String> {
        let mut result = vec![name.to_string()];
        match CompilerGeneratedNames::try_strip_backing_field(name) {
            Some(property) if property != name => result.push(property),
            _ if !name.is_empty() && !name.starts_with('<') && !name.contains('>') => {
                result.push(format!("<{name}>k__BackingField"));
            }
            _ => {}
        }
        result
    }

    fn property_stem(name: &str) -> String {
        let tail = match name.rfind('.') {
            Some(dot) if dot + 1 < name.len() => &name[dot + 1..],
            _ => name,
        };
        if tail.starts_with("get_") && tail.len() > 4 {
            tail[4..].to_string()
        } else {
            tail.to_string()
        }
    }

    fn managed_owner(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference.clone()),
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value.clone()),
            _ => None,
        }
    }

    fn is_open_type_parameter(key: &TypeKey) -> bool {
        let name: &str = &key.name;
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && (name == "T" || (name.starts_with('T') && name[1..].parse::<i32>().is_ok()))
    }

    /// 指令带了字节宽度时用它。`ldp x` 的结果类型经常还是 Unknown，
    /// 只看类型会把 8 字节整段收成起点上那个 1 字节字段。
    fn observed_width(access: &SemanticExpression) -> Option<i32> {
        if let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &access.kind
            && *access_width > 0
        {
            Some(*access_width)
        } else {
            Self::width_of(&access.ty)
        }
    }

    /// AAPCS64 把 bool / byte 零扩展进 w 寄存器：访问宽度是 4，字段仍是 1 字节。
    /// 16 字节 SIMD 罩住两个字段仍拒绝。x 寄存器的 8 字节若盖住后面的字段，
    /// 那不是零扩展，是把两段拼在一个寄存器里，不能收成起点字段。
    fn is_integer_register_promotion(
        access_width: i32,
        leaf: &TypeConstraint,
        leaf_width: i32,
    ) -> bool {
        matches!(leaf, TypeConstraint::Integer { .. })
            && matches!(leaf_width, 1 | 2 | 4)
            && matches!(access_width, 4 | 8)
    }

    fn promoted_without_overlap(
        lookup: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        field_offset: i64,
        access_width: i32,
        leaf: &TypeConstraint,
        leaf_width: i32,
        context: &TypeKey,
    ) -> bool {
        if !Self::is_integer_register_promotion(access_width, leaf, leaf_width) {
            return false;
        }

        if access_width <= 4 {
            return true;
        }

        for at in field_offset + 1..field_offset + access_width as i64 {
            if lookup
                .find_instance_field(owner, at, Some(context))
                .is_some()
            {
                return false;
            }
        }

        true
    }

    fn width_of(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 && *width <= 8 => Some(1),
            TypeConstraint::Integer { width, .. } if *width > 8 => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => Self::width_of(underlying),
            TypeConstraint::Float { width, .. } if *width > 0 => Some(width / 8),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            _ => None,
        }
    }

    /// 这次写正好停在 `head` 上：宽度与字段相同，或 bool/byte
    /// 被零扩展进 w/x 寄存器（内存仍是 1 或 2 字节）。比字段更宽的
    /// `str x` / `str q` 不在这里拆，否则会丢掉后面的字节。
    fn access_stops_at_head(
        lookup: &dyn IInstanceFieldLookup,
        head: &InstanceFieldBinding,
        owner: &TypeKey,
        access_width: Option<i32>,
        context: &TypeKey,
    ) -> bool {
        let Some(width) = access_width.filter(|width| *width > 0) else {
            return false;
        };

        if let Some(bytes) = Self::stored_bytes(lookup, &head.ty, context) {
            if width == bytes {
                return true;
            }

            // 窄首字段被零扩展进 w/x 寄存器：只有这颗值类型的大小已知且比写宽大、写宽盖住的其余字节里
            // 也没有别的字段起点时，才是只写了首字段。`str x` 打满 8 字节的 Nullable<float>（hasValue@0、
            // value@4）是整颗写，钻成 hasValue 会把 value 丢掉。
            return matches!(bytes, 1 | 2)
                && matches!(width, 4 | 8)
                && matches!(head.ty, TypeConstraint::Integer { .. })
                && lookup
                    .unboxed_instance_size(owner, Some(context))
                    .is_some_and(|owner_size| owner_size > width)
                && !(bytes..width).any(|offset| {
                    lookup
                        .find_instance_field(owner, offset as i64, Some(context))
                        .is_some()
                });
        }

        match &head.ty {
            TypeConstraint::ManagedValue { ty: nested, .. } => lookup
                .unboxed_instance_size(nested, Some(context))
                .is_some_and(|size| width < size),
            _ => false,
        }
    }

    fn stored_bytes(
        lookup: &dyn IInstanceFieldLookup,
        ty: &TypeConstraint,
        context: &TypeKey,
    ) -> Option<i32> {
        if let Some(scalar) = Self::width_of(ty) {
            return Some(scalar);
        }

        // 枚举有时被收成托管值类型，体积仍是底层整数（1/2/4/8）。
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => {
                let size = lookup.unboxed_instance_size(key, Some(context))?;
                if (1..=8).contains(&size) {
                    Some(size)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 没有实例字段的值类型（`struct Settings { }`，体积 1）被写成 0。
    /// 位里没有字段，这次写不改变任何值。
    fn is_empty_struct_zero(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !matches!(target.kind, SemanticExpressionKind::Field { .. }) {
            return false;
        }
        let key = match &target.ty {
            TypeConstraint::ManagedValue { ty: key, .. } => key.clone(),
            _ => return false,
        };
        if !Self::is_integer_zero(value) {
            return false;
        }
        let Some(size) = lookup.unboxed_instance_size(&key, Some(context)) else {
            return false;
        };
        if !(1..=8).contains(&size) {
            return false;
        }
        if lookup.find_instance_field(&key, 0, Some(context)).is_some() {
            return false;
        }
        lookup
            .find_enclosing_value_field(&key, 0, Some(context))
            .is_none()
    }

    /// `stur wzr, [obj, #unaligned]`：零写进对齐填充，并可能盖住下一个字段的
    /// 头一个字节。填充不影响值；被盖住的字段若在这条写之后又整字段写过，这次
    /// 非对齐清零就是多余的。纯填充（碰不到任何字段）同样丢掉。
    fn is_redundant_padding_zero(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        block: &SemanticBlock,
        index: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if name.as_ref() != "store.unknown" || arguments.len() != 3 {
            return false;
        }
        let value = &arguments[0];
        let address = &arguments[1];
        let displacement = &arguments[2];
        if !Self::is_integer_zero(value) {
            return false;
        }
        let Some(offset) = SemanticConstants::try_int64(displacement) else {
            return false;
        };
        let Some(width) = Self::width_of(&value.ty).filter(|w| (1..=8).contains(w)) else {
            return false;
        };

        let resolved = SemanticDefinitions::deref(&Arc::new(address.clone()), definitions);
        let Some(owner) = Self::owner_of(&resolved, lookup, context) else {
            return false;
        };

        if Self::field_covering(lookup, &owner, offset, context).is_some() {
            return false;
        }

        for delta in 1..width {
            let Some(field) = Self::field_covering(lookup, &owner, offset + delta as i64, context)
            else {
                continue;
            };

            if !Self::later_store_covers(method, block, index, address, &field) {
                return false;
            }
        }

        true
    }

    fn field_covering(
        lookup: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        offset: i64,
        context: &TypeKey,
    ) -> Option<FieldSite> {
        for back in 0..8 {
            if let Some(site) = Self::field_starting_at(lookup, owner, offset - back, context, 0)
                && i64::from(site.size) > back
            {
                return Some(site);
            }
        }

        None
    }

    fn field_starting_at(
        lookup: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        offset: i64,
        context: &TypeKey,
        depth: i32,
    ) -> Option<FieldSite> {
        if depth > MAXIMUM_DEPTH || offset < 0 {
            return None;
        }

        if let Some(exact) = lookup.find_instance_field(owner, offset, Some(context)) {
            if let TypeConstraint::ManagedValue { ty: inner, .. } = &exact.ty
                && let Some(head) = Self::field_starting_at(lookup, inner, 0, context, depth + 1)
            {
                return Some(FieldSite {
                    offset,
                    size: head.size,
                });
            }

            return Self::stored_bytes(lookup, &exact.ty, context)
                .map(|size| FieldSite { offset, size });
        }

        let (enclosing, start) = lookup.find_enclosing_value_field(owner, offset, Some(context))?;
        let inner_type = match &enclosing.ty {
            TypeConstraint::ManagedValue { ty: inner_type, .. } => inner_type.clone(),
            _ => return None,
        };

        Self::field_starting_at(lookup, &inner_type, offset - start, context, depth + 1).map(
            |nested| FieldSite {
                offset: start + nested.offset,
                size: nested.size,
            },
        )
    }

    fn later_store_covers(
        method: &SemanticMethod,
        block: &SemanticBlock,
        index: i32,
        address: &SemanticExpression,
        field: &FieldSite,
    ) -> bool {
        if Self::store_after(&block.statements, index + 1, address, field) {
            return true;
        }

        let mut seen: HashSet<i32> = HashSet::new();
        seen.insert(block.id);
        let mut pending: VecDeque<i32> = VecDeque::new();
        Self::enqueue_unconditional(block, &mut seen, &mut pending);
        let blocks: std::collections::HashMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|item| (item.id, item)).collect();
        while let Some(next) = pending.pop_front() {
            let Some(successor) = blocks.get(&next) else {
                continue;
            };

            if Self::store_after(&successor.statements, 0, address, field) {
                return true;
            }

            Self::enqueue_unconditional(successor, &mut seen, &mut pending);
        }

        false
    }

    fn enqueue_unconditional(
        block: &SemanticBlock,
        seen: &mut HashSet<i32>,
        pending: &mut VecDeque<i32>,
    ) {
        if block.statements.is_empty() {
            return;
        }
        let Some(SemanticStatementKind::Branch { target_block }) =
            block.statements.last().map(|statement| &statement.kind)
        else {
            return;
        };
        if seen.insert(*target_block) {
            pending.push_back(*target_block);
        }
    }

    fn store_after(
        statements: &[SemanticStatement],
        start: i32,
        address: &SemanticExpression,
        field: &FieldSite,
    ) -> bool {
        let start_usize = start.max(0) as usize;
        for statement in statements.iter().skip(start_usize) {
            let SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } = &statement.kind
            else {
                continue;
            };
            if name.as_ref() != "store.unknown" || arguments.len() != 3 {
                continue;
            }
            let value = &arguments[0];
            let stored = &arguments[1];
            let displacement = &arguments[2];
            let Some(offset) = SemanticConstants::try_int64(displacement) else {
                continue;
            };
            if offset != field.offset {
                continue;
            }
            if !Self::same_address(address, stored) {
                continue;
            }
            let Some(width) = Self::width_of(&value.ty) else {
                continue;
            };
            if width < field.size {
                continue;
            }

            return true;
        }

        false
    }

    fn same_address(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first_id, .. },
                SemanticExpressionKind::Local { id: second_id, .. },
            ) => first_id == second_id,
            (
                SemanticExpressionKind::Parameter {
                    index: first_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: second_index,
                    ..
                },
            ) => first_index == second_index,
            _ => false,
        }
    }

    fn is_integer_one(value: &SemanticExpression) -> bool {
        if !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || !matches!(value.ty, TypeConstraint::Integer { .. })
        {
            return false;
        }

        match &value.kind {
            SemanticExpressionKind::Constant { value: raw, .. } => match raw {
                // 各整数宽度归一到 i64 后比较（与 C# `Convert.ToInt64(raw) == 1` 一致）。
                ConstValue::I8(_)
                | ConstValue::I16(_)
                | ConstValue::I32(_)
                | ConstValue::I64(_)
                | ConstValue::U8(_)
                | ConstValue::U16(_)
                | ConstValue::U32(_) => raw.as_i64() == Some(1),
                ConstValue::U64(unsigned) => *unsigned == 1,
                _ => false,
            },
            _ => false,
        }
    }

    fn is_integer_zero(value: &SemanticExpression) -> bool {
        if !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || !matches!(value.ty, TypeConstraint::Integer { .. })
        {
            return false;
        }

        match &value.kind {
            SemanticExpressionKind::Constant { value: raw, .. } => match raw {
                ConstValue::I8(_)
                | ConstValue::I16(_)
                | ConstValue::I32(_)
                | ConstValue::I64(_)
                | ConstValue::U8(_)
                | ConstValue::U16(_)
                | ConstValue::U32(_) => raw.as_i64() == Some(0),
                ConstValue::U64(unsigned) => *unsigned == 0,
                _ => false,
            },
            _ => false,
        }
    }

    /// 从 `start` 起的连续同构字段（同宽 float / 同宽整数 /
    /// 指针）能否罩住这次 SIMD 访问。结构体末尾的对齐填充算进去——
    /// AAPCS64 的 q 寄存器总是 16 字节。
    fn covers_homogeneous_tail(
        lookup: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        start: i64,
        width: i32,
        context: &TypeKey,
    ) -> bool {
        if width <= 0 || start < 0 {
            return false;
        }
        let Some(first) = lookup.find_instance_field(owner, start, Some(context)) else {
            return false;
        };
        let Some(lane) = Self::homogeneous_lane_size(&first.ty) else {
            return false;
        };

        let mut covered: i32 = 0;
        let mut at: i64 = start;
        let size = lookup.unboxed_instance_size(owner, Some(context));
        while covered < width {
            if let Some(end) = size
                && at >= end as i64
            {
                return covered > 0;
            }

            let Some(field) = lookup.find_instance_field(owner, at, Some(context)) else {
                return false;
            };
            let Some(step) = Self::homogeneous_lane_size(&field.ty) else {
                return false;
            };
            if step != lane {
                return false;
            }

            covered += step;
            at += step as i64;
        }

        true
    }

    /// `stp` 第二路常是旁边还活着的引用 / 另一颗结构体，不是相邻字段。
    /// 第二路也是标量时交给 store 折叠拆成一对分量，这里不抢。
    fn is_unrelated_compound_leftover(
        leftover: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let lane = SemanticDefinitions::deref(&Arc::new(leftover.clone()), definitions);
        matches!(
            lane.ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::ManagedValue { .. }
        ) || matches!(lane.kind, SemanticExpressionKind::Unknown { .. })
            || matches!(
                &lane.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::I32(0)
                        | ConstValue::I64(0)
                        | ConstValue::U64(0)
                        | ConstValue::Null,
                    ..
                }
            )
            || matches!(
                &lane.kind,
                SemanticExpressionKind::Constant { value: ConstValue::F32(v), .. } if *v == 0.0
            )
            || matches!(
                &lane.kind,
                SemanticExpressionKind::Constant { value: ConstValue::F64(v), .. } if *v == 0.0
            )
    }

    fn homogeneous_lane_size(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Float { width, .. } if *width > 0 => Some(width / 8),
            TypeConstraint::Float { .. } => Some(4),
            TypeConstraint::Integer { width, .. } if *width >= 8 => Some(width / 8),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            _ => None,
        }
    }

    fn same_homogeneous_kind(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        (matches!(left, TypeConstraint::Float { .. })
            && matches!(right, TypeConstraint::Float { .. }))
            || (matches!(
                (left, right),
                (
                    TypeConstraint::Integer { width: left_bits, .. },
                    TypeConstraint::Integer { width: right_bits, .. },
                ) if left_bits == right_bits && *left_bits >= 8
            ))
            || ((matches!(
                left,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            )) && (matches!(
                right,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            )))
    }

    fn make_field(
        key: FieldKey,
        receiver: Arc<SemanticExpression>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            },
            ty,
            evidence,
        ))
    }
}
