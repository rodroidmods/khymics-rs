//! Port of `Khymics.Decompiler/Semantics/AdjacentFieldLaneFolding.cs` (334 lines).
//!
//! 一条宽读一次读了几个相邻字段：超出第一个字段的第 k 条 lane 就是同一宿主上
//! 偏移 `F + k × lane 宽` 处、宽度相同的字段。
//!
//! C# `lookup as IStaticFieldLookup` 的静态字段分支经
//! `IInstanceFieldLookup::static_fields_lookup` 取同一适配器的静态面。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};
use super::semantic_value_stability::SemanticValueStability;

#[derive(Debug)]
pub struct AdjacentFieldLaneFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueKind {
    Unclear,
    Floating,
    Integral,
    Reference,
}

pub struct AdjacentFieldLaneFolding;

impl AdjacentFieldLaneFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> AdjacentFieldLaneFoldingResult {
        let Some(lookup) = lookup else {
            return AdjacentFieldLaneFoldingResult { method, folded: 0 };
        };
        let context = method.method.declaring_type.clone();
        let definitions = SemanticDefinitions::collect(&method);
        let consumer_types = Self::collect_local_consumer_types(&method, lookup, &context);
        let stability = SemanticValueStability::new(&method);
        let mut folded = 0;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                let top_expected_type: Option<TypeConstraint> = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => consumer_types.get(id).cloned(),
                        _ => Some(target.ty.clone()),
                    },
                    _ => None,
                };
                let top_value: Option<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
                    _ => None,
                };
                let count = Cell::new(0);
                let next = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        let expected = top_value
                            .as_ref()
                            .filter(|top| Arc::ptr_eq(top, &expression))
                            .map(|_| top_expected_type.clone())
                            .unwrap_or_default();
                        Self::rewrite(
                            expression,
                            lookup,
                            &context,
                            &definitions,
                            &stability,
                            block.id,
                            index as i32,
                            expected,
                            &count,
                        )
                    },
                    false,
                );
                if count.get() == 0 {
                    continue;
                }
                statements.get_or_insert_with(|| block.statements.to_vec())[index] = next;
                folded += count.get();
            }
            if let Some(statements) = statements {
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

        if folded == 0 {
            AdjacentFieldLaneFoldingResult { method, folded: 0 }
        } else {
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
            AdjacentFieldLaneFoldingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded,
            }
        }
    }

    /// 仅当某局部的全部读取都是直接赋给同一种类的目标时，记录该消费端类型。
    fn collect_local_consumer_types(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> HashMap<i32, TypeConstraint> {
        let mut result: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut poisoned: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && !matches!(target.kind, SemanticExpressionKind::Local { .. })
                && let SemanticExpressionKind::Local { id: rhs, .. } = &value.kind
            {
                if Self::kind(&target.ty, lookup, context) == ValueKind::Unclear {
                    poisoned.insert(*rhs);
                } else if let Some(existing) = result.get(rhs) {
                    if !Self::same_kind(existing, &target.ty, lookup, context) {
                        poisoned.insert(*rhs);
                    }
                } else {
                    result.insert(*rhs, target.ty.clone());
                }
                for loc in SemanticExpressionWalk::all(Some(target)) {
                    if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                        poisoned.insert(*id);
                    }
                }
                continue;
            }

            let reads: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionWalk::all(Some(value))
                }
                _ => SemanticExpressionWalk::all_statement(statement),
            };
            for loc in &reads {
                if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                    poisoned.insert(*id);
                }
            }
        }
        for id in &poisoned {
            result.remove(id);
        }
        result
    }

    /// 按需沿定义链解引用局部，仅当到达该局部的每条路径上定义式所读状态均未变时才展开。
    fn stable_deref(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
    ) -> SemanticExpression {
        let mut current = expression.clone();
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
            current = (**defined).clone();
        }
        current
    }

    fn rewrite(
        expression: Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
        expected_type: Option<TypeConstraint>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some(summed) = Self::try_horizontal_add(
            &expression,
            lookup,
            context,
            definitions,
            stability,
            block_id,
            statement_index,
            folded,
        ) {
            return summed;
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return expression;
        }
        let (token, index) = (&arguments[0], &arguments[1]);
        let first = Self::stable_deref(token, definitions, stability, block_id, statement_index);
        let SemanticExpressionKind::Field {
            key: first_key,
            receiver: first_receiver,
            is_static: first_static,
        } = &first.kind
        else {
            return expression;
        };
        let lane = SemanticConstants::try_int64(index).unwrap_or(-1);
        let lane_bytes = Self::bytes(&expression.ty, lookup, context);
        let field_bytes = Self::bytes(&first.ty, lookup, context);
        if lane < 1
            || lane_bytes <= 0
            || lane_bytes > 8
            || field_bytes <= 0
            || lane * lane_bytes as i64 >= field_bytes as i64
        {
            return expression;
        }
        let Some(start) = Self::offset(first_key, *first_static, lookup) else {
            return expression;
        };
        let Some(next) = Self::adjacent(
            first_receiver.as_deref(),
            first_key,
            *first_static,
            start + lane * lane_bytes as i64,
            lookup,
            context,
        ) else {
            return expression;
        };
        if Self::bytes(&next.ty, lookup, context) != lane_bytes {
            return expression;
        }
        let kind_ok = Self::same_kind(&expression.ty, &next.ty, lookup, context)
            || (expected_type.is_some()
                && matches!(expression.ty, TypeConstraint::Float { .. })
                && Self::same_kind(expected_type.as_ref().unwrap(), &next.ty, lookup, context)
                && Self::same_kind(&first.ty, &next.ty, lookup, context)
                && field_bytes == lane_bytes);
        if !kind_ok {
            return expression;
        }
        folded.set(folded.get() + 1);
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: next.key.clone(),
                receiver: first_receiver.clone(),
                is_static: *first_static,
            },
            next.ty.clone(),
            expression.evidence.clone(),
        ))
    }

    /// `ldr q0, [obj, #off]; addv s0, v0.4s`：相邻整数字段的加法还原为连加。
    fn try_horizontal_add(
        expression: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: &SemanticValueStability,
        block_id: i32,
        statement_index: i32,
        folded: &Cell<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.addv" || arguments.len() != 1 {
            return None;
        }
        let (element_bytes, count) = Self::vector_format_read(&expression.evidence)?;
        if !matches!(element_bytes, 1 | 2 | 4) || !(2..=16).contains(&count) {
            return None;
        }
        let first = Self::stable_deref(
            &arguments[0],
            definitions,
            stability,
            block_id,
            statement_index,
        );
        let SemanticExpressionKind::Field {
            key: first_key,
            receiver: first_receiver,
            is_static: first_static,
        } = &first.kind
        else {
            return None;
        };
        if Self::bytes(&first.ty, lookup, context) != element_bytes
            || Self::kind(&first.ty, lookup, context) != ValueKind::Integral
        {
            return None;
        }
        let start = Self::offset(first_key, *first_static, lookup)?;
        let mut fields: Vec<SemanticExpression> = vec![first.clone()];
        for index in 1..count {
            let next = Self::adjacent(
                first_receiver.as_deref(),
                first_key,
                *first_static,
                start + index as i64 * element_bytes as i64,
                lookup,
                context,
            )?;
            if Self::bytes(&next.ty, lookup, context) != element_bytes
                || Self::kind(&next.ty, lookup, context) != ValueKind::Integral
            {
                return None;
            }
            fields.push(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: next.key.clone(),
                    receiver: first_receiver.clone(),
                    is_static: *first_static,
                },
                next.ty.clone(),
                expression.evidence.clone(),
            ));
        }

        let sum_type = if matches!(expression.ty, TypeConstraint::Integer { .. }) {
            expression.ty.clone()
        } else {
            first.ty.clone()
        };
        let mut acc = Arc::new(fields[0].clone());
        for field in &fields[1..] {
            acc = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: acc,
                    right: Arc::new(field.clone()),
                },
                sum_type.clone(),
                expression.evidence.clone(),
            ));
        }
        folded.set(folded.get() + 1);
        Some(acc)
    }

    /// NOTE(port): `VectorFormatEvidence.Read`（F6 的 SimdByteShuffleFolding 尚未落地该静态）
    /// 的本地镜像：证据里 `"lowering.vector-format"` 规则的 Note 为 `"{bytes}x{count}"`。
    fn vector_format_read(evidence: &khymics_core::evidence::EvidenceSet) -> Option<(i32, i32)> {
        for item in evidence.items() {
            if item.rule_id.as_ref() == "lowering.vector-format" {
                let note: &str = &item.note;
                if let Some(at) = note.find('x')
                    && at > 0
                    && let Ok(element) = note[..at].trim().parse::<i32>()
                    && let Ok(count) = note[at + 1..].trim().parse::<i32>()
                {
                    return Some((element, count));
                }
            }
        }
        None
    }

    fn offset(key: &FieldKey, is_static: bool, lookup: &dyn IInstanceFieldLookup) -> Option<i64> {
        if is_static {
            lookup
                .static_fields_lookup()
                .and_then(|statics| statics.static_field_offset(key))
        } else {
            lookup
                .instance_field_offset(key)
                .or_else(|| Self::value_field_offset(key, lookup))
        }
    }

    /// 值类型的字段：按未装箱布局找。
    fn value_field_offset(key: &FieldKey, lookup: &dyn IInstanceFieldLookup) -> Option<i64> {
        if lookup.is_value_type(&key.declaring_type, None) != Some(true) {
            return None;
        }
        let size = lookup.unboxed_instance_size(&key.declaring_type, None)?;
        for offset in 0..size as i64 {
            if let Some(found) = lookup.find_instance_field(&key.declaring_type, offset, None)
                && found.key == *key
            {
                return Some(offset);
            }
        }
        None
    }

    fn adjacent(
        receiver: Option<&SemanticExpression>,
        key: &FieldKey,
        is_static: bool,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        if is_static {
            return lookup.static_fields_lookup().and_then(|statics| {
                statics.find_static_field_ctx(&key.declaring_type, offset, Some(context))
            });
        }
        // 接收者的静态类型可能比 F 的声明类型更派生。
        if let Some(receiver) = receiver
            && let TypeConstraint::ManagedReference {
                ty: Some(receiver_type),
                ..
            } = &receiver.ty
            && let Some(on_receiver) =
                lookup.find_instance_field(receiver_type, offset, Some(context))
        {
            return Some(on_receiver);
        }
        lookup.find_instance_field(&key.declaring_type, offset, Some(context))
    }

    fn same_kind(
        lane: &TypeConstraint,
        field: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let kind = Self::kind(lane, lookup, context);
        kind != ValueKind::Unclear && kind == Self::kind(field, lookup, context)
    }

    fn kind(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> ValueKind {
        match ty {
            TypeConstraint::Float { .. } => ValueKind::Floating,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => ValueKind::Integral,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                ValueKind::Reference
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if lookup
                    .find_instance_field_by_name(key, "value__", Some(context))
                    .is_some_and(|b| matches!(b.ty, TypeConstraint::Integer { .. })) =>
            {
                ValueKind::Integral
            }
            _ => ValueKind::Unclear,
        }
    }

    /// 值在内存里占的字节数。说不清为 0。
    fn bytes(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup, context: &TypeKey) -> i32 {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => (*width / 8).max(1),
            TypeConstraint::Float { width, .. } if *width > 0 => width / 8,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => (*width / 8).max(1),
                _ => 0,
            },
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::ManagedValue { ty: key, .. } => lookup
                .unboxed_instance_size(key, Some(context))
                .map_or(0, |s| s as i32),
            _ => 0,
        }
    }
}
