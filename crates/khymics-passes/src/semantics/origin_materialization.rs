//! Port of `Khymics.Decompiler/Semantics/OriginMaterialization.cs`.
//!
//! 由来源引擎驱动的落地（docs/ORIGIN_ENGINE.md ③ 的起步）：降层刚出来、语句与指令还一一对应时，
//! 把引擎说得清地址的内存写按字节区间落到存储上。目前接管的是静态存储块上的清零与整块拷贝：
//! 盖满整颗就是 `T.f = default`，只盖住几个叶子就是那几个叶子清零，切进标量中间的原样留下。

use std::sync::Arc;

use khymics_core::evidence::{EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ByRefDirection, ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::hfa_value_packing::HfaValuePacking;
use super::linear_address::LinearAddress;
use super::origin_snapshot_forwarding::OriginSnapshotForwarding;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};
use crate::analysis::origins::linear_form::LinearForm;
use crate::analysis::origins::origin_analysis::{AddressKind, MemorySite, OriginFacts};
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::origins::origin_types::{OriginTypes, RuntimeKind};

pub struct OriginMaterialization;

struct Zeroing {
    field: InstanceFieldBinding,
    ranges: Vec<(i64, i64)>,
    originals: Vec<SemanticStatement>,
}

impl OriginMaterialization {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let (Some(facts), Some(types)) = (OriginScope::current(), OriginScope::current_types())
        else {
            return method;
        };
        let trace = crate::cached_env!("IL2CPP_TRACE_ORIGINS") == Some("1");

        // 帧上的整块拷贝快照先转发：从快照里再拷出去的直接取自源，下面才认得出源是哪颗值。
        let method = OriginSnapshotForwarding::apply(method, &facts, &types, trace);
        let mut resolver = AccessPathResolver::new(
            Arc::clone(&lookup),
            Some(method.method.declaring_type.clone()),
        );
        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        for block in &method.blocks {
            let mut output: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut pending: Vec<Zeroing> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let Some((field, start, width)) = Self::zeroed_static(statement, &facts, &types)
                {
                    let position = pending
                        .iter()
                        .position(|item| field_key_same_definition(&item.field, &field));
                    let zeroing = match position {
                        Some(position) => &mut pending[position],
                        None => {
                            pending.push(Zeroing {
                                field: field.clone(),
                                ranges: Vec::new(),
                                originals: Vec::new(),
                            });
                            pending.last_mut().expect("just pushed")
                        }
                    };
                    zeroing.ranges.push((start, start + width));
                    zeroing.originals.push(statement.clone());
                    continue;
                }

                if !pending.is_empty() && Self::interferes(statement) {
                    changed |= Self::flush(
                        &mut pending,
                        &mut output,
                        &mut resolver,
                        lookup.as_ref(),
                        &method,
                    );
                }

                if let Some(copied) = Self::copied_static(
                    statement,
                    &facts,
                    &types,
                    &mut resolver,
                    lookup.as_ref(),
                    &method,
                    trace,
                ) {
                    output.push(copied);
                    changed = true;
                    continue;
                }

                output.push(statement.clone());
            }

            changed |= Self::flush(
                &mut pending,
                &mut output,
                &mut resolver,
                lookup.as_ref(),
                &method,
            );
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(output),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            method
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
            AccessPathFolding::with_blocks(&method, blocks)
        }
    }

    /// 这条语句是不是往某个值类型静态字段里写零：全零的 `store.*`（按访存点问引擎地址）或 `memset(地址, 0, n)`。
    fn zeroed_static(
        statement: &SemanticStatement,
        facts: &OriginFacts,
        types: &OriginTypes,
    ) -> Option<(InstanceFieldBinding, i64, i64)> {
        let (address, width): (Option<LinearForm>, i64) = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                value_count,
                ..
            } if matches!(name.as_ref(), "store.unknown" | "store.compound") => {
                let values = if *value_count > 0 && (*value_count as usize) < arguments.len() {
                    *value_count as usize
                } else {
                    arguments.len()
                        - if arguments.len() >= 3
                            && matches!(
                                arguments.last().unwrap().kind,
                                SemanticExpressionKind::Constant { .. }
                            )
                        {
                            2
                        } else {
                            1
                        }
                };
                if values == 0
                    || !arguments[..values].iter().all(Self::is_zero)
                    || Self::site_of(&statement.evidence, facts).is_none()
                {
                    return None;
                }
                let site = Self::site_of(&statement.evidence, facts).unwrap();
                if site.size <= 0 {
                    return None;
                }
                (Some(site.address.clone()), i64::from(site.size))
            }
            SemanticStatementKind::Expression { value }
                if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if name.as_ref() == "call.memset" && arguments.len() == 3
                        && Self::is_zero(&arguments[1])
                        && SemanticConstants::try_int64(&arguments[2]).is_some_and(|bytes| bytes > 0)) =>
            {
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
                    unreachable!()
                };
                (
                    OriginScope::form_of(&arguments[0]),
                    SemanticConstants::try_int64(&arguments[2]).unwrap(),
                )
            }
            _ => return None,
        };

        let address = address?;
        let rooted = facts.classify(&address);
        if rooted.kind != AddressKind::Rooted {
            return None;
        }
        let owner_type = types.type_of(rooted.base);
        if owner_type.runtime != Some(RuntimeKind::StaticStorage) {
            return None;
        }
        let holder = owner_type.subject.as_ref()?;
        let (field, inner) = types.static_field_covering(holder, rooted.offset)?;
        if !matches!(field.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        Some((field, inner, width))
    }

    /// `memcpy(目的, 源, n)` 的一头或两头是静态存储块里一颗正好 n 字节的值：换成这颗值的存储本身。
    fn copied_static(
        statement: &SemanticStatement,
        facts: &OriginFacts,
        types: &OriginTypes,
        resolver: &mut AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        method: &SemanticMethod,
        trace: bool,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "call.memcpy" | "call.memmove") || arguments.len() != 3 {
            return None;
        }
        let size = SemanticConstants::try_int64(&arguments[2])?;
        if size <= 0 || size > i64::from(i32::MAX) {
            return None;
        }
        let size_i32 = size as i32;

        let to = Self::static_value(
            &arguments[0],
            size_i32,
            facts,
            types,
            resolver,
            lookup,
            method,
            &value.evidence,
        );
        let from = Self::static_value(
            &arguments[1],
            size_i32,
            facts,
            types,
            resolver,
            lookup,
            method,
            &value.evidence,
        );
        if trace {
            eprintln!(
                "[origin-copy] {} {} 字节：目的 {} ← 源 {}",
                method.method.name,
                size,
                Self::describe_side(&arguments[0], facts, types),
                Self::describe_side(&arguments[1], facts, types)
            );
        }

        if to.is_none() && from.is_none() {
            return None;
        }

        if let (Some(to_expr), Some(from_expr)) = (&to, &from)
            && let TypeConstraint::ManagedValue {
                ty: target_type, ..
            } = &to_expr.ty
            && let TypeConstraint::ManagedValue {
                ty: source_type, ..
            } = &from_expr.ty
            && TypeKey::same_definition(target_type, source_type)
            && target_type == source_type
        {
            if trace {
                eprintln!(
                    "[origin-land] {} 两颗值的存储之间整块拷贝 {} 字节 → 赋值",
                    method.method, size
                );
            }
            return Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: to_expr.clone(),
                    value: from_expr.clone(),
                },
                evidence: value.evidence.clone(),
            });
        }

        if trace {
            eprintln!(
                "[origin-land] {} memcpy 的{}是一颗 {} 字节的值的存储（静态字段 / 按地址传入的形参）",
                method.method,
                if to.is_some() { "目的" } else { "源" },
                size
            );
        }

        let new_arguments = vec![
            to.as_deref()
                .cloned()
                .unwrap_or_else(|| arguments[0].clone()),
            from.as_deref()
                .cloned()
                .unwrap_or_else(|| arguments[1].clone()),
            arguments[2].clone(),
        ];
        Some(SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(with_intrinsic_arguments(value, new_arguments)),
            },
            evidence: statement.evidence.clone(),
        })
    }

    fn describe_side(
        operand: &SemanticExpression,
        facts: &OriginFacts,
        types: &OriginTypes,
    ) -> String {
        match OriginScope::form_of(operand) {
            Some(form) => {
                let classified = facts.classify(&form);
                let kind_text = if classified.kind == AddressKind::Rooted {
                    types.type_of(classified.base).to_string()
                } else {
                    format!("{:?}", classified.kind)
                };
                format!("{} [{}]", facts.describe(&form, 4), kind_text)
            }
            None => "?".to_string(),
        }
    }

    /// 地址表达式指着静态存储块里一颗正好 `size` 字节的值类型的值：给出它的存储。
    fn static_value(
        address: &SemanticExpression,
        size: i32,
        facts: &OriginFacts,
        types: &OriginTypes,
        resolver: &mut AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        method: &SemanticMethod,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let form = OriginScope::form_of(address)?;
        let rooted = facts.classify(&form);
        if rooted.kind != AddressKind::Rooted {
            return None;
        }
        let context = Some(&method.method.declaring_type);

        // 按地址传入的值类型形参（AAPCS64 B.4 的调用方拷贝）。
        let base_type = types.type_of(rooted.base);
        if base_type.runtime == Some(RuntimeKind::ValuePointer)
            && let Some(pointee) = base_type.subject.clone()
            && let Some(parameter) = types.parameter_of(rooted.base)
            && let TypeConstraint::ManagedValue { .. } = &parameter.ty
        {
            if rooted.offset == 0 && lookup.unboxed_instance_size(&pointee, context) == Some(size) {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Parameter {
                        index: parameter.index,
                        name: parameter.name.clone(),
                    },
                    ty: parameter.ty.clone(),
                    evidence: evidence.clone(),
                }));
            }
            let pointer = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Parameter {
                    index: parameter.index,
                    name: parameter.name.clone(),
                },
                ty: TypeConstraint::ManagedByRef {
                    ty: Some(pointee.clone()),
                    evidence: evidence.clone(),
                    direction: ByRefDirection::Ref,
                    erased_reference: false,
                },
                evidence: evidence.clone(),
            });
            resolver.access_bytes = size;
            let resolved = resolver.resolve(
                &LinearAddress::from_base_offset(pointer, rooted.offset),
                &TypeConstraint::unknown(evidence.clone()),
                evidence,
            );
            resolver.access_bytes = 0;
            return resolved.filter(|in_value| {
                matches!(&in_value.ty, TypeConstraint::ManagedValue { ty: member, .. }
                    if lookup.unboxed_instance_size(member, context) == Some(size))
            });
        }

        if base_type.runtime != Some(RuntimeKind::StaticStorage) {
            return None;
        }
        let holder = base_type.subject.as_ref()?;
        let (field, inner) = types.static_field_covering(holder, rooted.offset)?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = &field.ty else {
            return None;
        };
        let storage = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: None,
                is_static: true,
            },
            ty: field.ty.clone(),
            evidence: evidence.clone(),
        });
        if inner == 0 && lookup.unboxed_instance_size(owner, context) == Some(size) {
            return Some(storage);
        }

        // 往里：字段内位移上正好一颗 size 字节的值类型字段。
        resolver.access_bytes = size;
        let resolved = resolver.resolve(
            &LinearAddress::from_base_offset(storage, inner),
            &TypeConstraint::unknown(evidence.clone()),
            evidence,
        );
        resolver.access_bytes = 0;
        resolved.filter(|inside| {
            matches!(&inside.ty, TypeConstraint::ManagedValue { ty: nested, .. }
                if lookup.unboxed_instance_size(nested, context) == Some(size))
        })
    }

    /// 语句的证据里的指令地址上正好一个写访存点。
    fn site_of(evidence: &EvidenceSet, facts: &OriginFacts) -> Option<MemorySite> {
        let mut found: Option<MemorySite> = None;
        for item in evidence.items() {
            if item.source_kind != EvidenceSourceKind::Instruction {
                continue;
            }
            let Some(address) = item.address_start else {
                continue;
            };
            for site in facts.sites_at(address) {
                if !site.is_store {
                    continue;
                }
                if let Some(existing) = &found
                    && (existing.block != site.block
                        || existing.operation.address != site.operation.address
                        || existing.operation.source_operation != site.operation.source_operation)
                {
                    return None;
                }
                found = Some(site);
            }
        }
        found
    }

    /// 累积着的清零遇到这条语句要不要先落地：只有给局部赋纯算术值、或读运行时结构的赋值不碍事。
    fn interferes(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return true;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return true;
        }
        for node in khymics_core::ir::SemanticExpressionWalk::all(Some(value)) {
            match &node.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. } => continue,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("metadata.") =>
                {
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && OriginScope::kind_of(&node)
                            .is_some_and(|kind| kind.runtime.is_some()) =>
                {
                    continue;
                }
                _ => return true,
            }
        }
        false
    }

    fn flush(
        pending: &mut Vec<Zeroing>,
        output: &mut Vec<SemanticStatement>,
        resolver: &mut AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        method: &SemanticMethod,
    ) -> bool {
        let mut changed = false;
        let drained: Vec<Zeroing> = std::mem::take(pending);
        for zeroing in &drained {
            match Self::landed(zeroing, resolver, lookup, method) {
                Some(landed) => {
                    output.extend(landed);
                    changed = true;
                }
                None => output.extend(zeroing.originals.iter().cloned()),
            }
        }
        changed
    }

    /// 把累积的零字节区间落成赋值：盖满整颗 → `T.f = default`；否则每段区间里的叶子字段各清零。
    fn landed(
        zeroing: &Zeroing,
        resolver: &mut AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        method: &SemanticMethod,
    ) -> Option<Vec<SemanticStatement>> {
        let TypeConstraint::ManagedValue { ty: owner, .. } = &zeroing.field.ty else {
            return None;
        };
        let size = lookup
            .unboxed_instance_size(owner, Some(&method.method.declaring_type))
            .filter(|size| *size > 0)?;
        let evidence = zeroing.originals.last()?.evidence.clone();
        let storage = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: zeroing.field.key.clone(),
                receiver: None,
                is_static: true,
            },
            ty: zeroing.field.ty.clone(),
            evidence: evidence.clone(),
        });
        let merged = Self::merged(zeroing.ranges.clone());
        if merged
            .iter()
            .any(|(start, end)| *start < 0 || *end > i64::from(size))
        {
            return None;
        }

        let trace = crate::cached_env!("IL2CPP_TRACE_ORIGINS") == Some("1");
        if Self::covers(&merged, owner, size, resolver) {
            if trace {
                eprintln!(
                    "[origin-land] {} 静态字段 {} 整颗清零（{} 条写，{} 字节）",
                    method.method,
                    zeroing.field.key.name,
                    zeroing.originals.len(),
                    size
                );
            }
            return Some(vec![SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: storage,
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("Default"),
                            arguments: Arc::from(Vec::<SemanticExpression>::new()),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::new()),
                            argument_registers: Arc::from(Vec::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        ty: zeroing.field.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                evidence: evidence.clone(),
            }]);
        }

        let mut statements: Vec<SemanticStatement> = Vec::new();
        for (start, end) in &merged {
            if end - start > i64::from(i32::MAX) {
                return None;
            }
            let leaves = resolver.leaves_in_span(owner, *start, (end - start) as i32)?;
            if leaves.is_empty() {
                return None;
            }
            for chain in &leaves {
                let mut target = storage.clone();
                for step in chain {
                    target = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: step.key.clone(),
                            receiver: Some(target),
                            is_static: false,
                        },
                        ty: step.ty.clone(),
                        evidence: evidence.clone(),
                    });
                }
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        value: Arc::new(Self::zero_of(&target.ty, &evidence)),
                        target: target.clone(),
                    },
                    evidence: evidence.clone(),
                });
            }
        }

        if trace {
            eprintln!(
                "[origin-land] {} 静态字段 {} 清零 {} 个叶子（{} 条写）",
                method.method,
                zeroing.field.key.name,
                statements.len(),
                zeroing.originals.len()
            );
        }
        Some(statements)
    }

    fn merged(mut ranges: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
        ranges.sort_by_key(|range| range.0);
        let mut merged: Vec<(i64, i64)> = Vec::new();
        for range in ranges {
            if let Some(last) = merged.last_mut()
                && range.0 <= last.1
            {
                last.1 = last.1.max(range.1);
            } else {
                merged.push(range);
            }
        }
        merged
    }

    /// 零区间合起来盖住了整颗值：没盖到的字节都是布局里的填充。
    fn covers(
        merged: &[(i64, i64)],
        owner: &TypeKey,
        size: i32,
        resolver: &AccessPathResolver,
    ) -> bool {
        let mut at: i64 = 0;
        for (start, end) in merged {
            if *start > at && !resolver.is_padding(owner, at, *start) {
                return false;
            }
            at = at.max(*end);
        }
        at >= i64::from(size) || resolver.is_padding(owner, at, i64::from(size))
    }

    fn zero_of(ty: &TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
        match ty {
            TypeConstraint::Float { .. } => HfaValuePacking::zero(ty, evidence),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                SemanticExpression::constant(ConstValue::Null, ty.clone(), evidence.clone())
            }
            TypeConstraint::ManagedValue { .. } => SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("Default"),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            },
            _ => SemanticExpression::constant(ConstValue::I64(0), ty.clone(), evidence.clone()),
        }
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if matches!(value, ConstValue::Null) || value.is_zero())
    }
}

fn field_key_same_definition(left: &InstanceFieldBinding, right: &InstanceFieldBinding) -> bool {
    khymics_core::model::FieldKey::same_definition(&left.key, &right.key)
}

fn with_intrinsic_arguments(
    original: &SemanticExpression,
    arguments: Vec<SemanticExpression>,
) -> SemanticExpression {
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
    } = &original.kind
    else {
        return original.clone();
    };
    SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: name.clone(),
            arguments: Arc::from(arguments),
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
        ty: original.ty.clone(),
        evidence: original.evidence.clone(),
    }
}

// `LinearAddress::from_base_offset` 是本文件用的构造子（base + offset，无下标项）。
trait FromBaseOffset {
    fn from_base_offset(base: Arc<SemanticExpression>, offset: i64) -> Self;
}

impl FromBaseOffset for LinearAddress {
    fn from_base_offset(base: Arc<SemanticExpression>, offset: i64) -> Self {
        Self {
            base: Some(base),
            terms: Arc::from(Vec::<super::linear_address::ScaledTerm>::new()),
            offset,
            runtime_descriptor_only: false,
        }
    }
}
