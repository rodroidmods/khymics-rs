//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.SpanStore.cs`.
//!
//! `LaneAssignments` 及其下级（`LaneCandidates` / `WholeFieldFitsOwnerSlot` /
//! `ZeroLane` / `LaneSpanCopy` / `IsFieldLoadStableUntil` /
//! `EmitNonClobberingSpanAssignments` / `TryExtLaneSpanCopy` / 常数 lane 四件套）、
//! `SpanStore` 前导与 `MayFieldExpressionsAlias` 均已 port。

use std::collections::HashSet;
use std::sync::Arc;

use crate::analysis::origins::OriginScope;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::{AddressEvaluator, LinearAddress};
use super::semantic_resolvers::InstanceFieldBinding;

impl AccessPathFolding {
    pub(crate) fn try_field_span_store(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        next_local: &mut i32,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind else {
            return None;
        };
        let assignments = Self::span_store_full(statement, evaluator, resolver, next_local)?;
        // 一次 store.unknown 恰好落在一个字段上是普通字段写，归 RewriteStore。
        if name.as_ref() == "store.unknown" && assignments.len() == 1 {
            None
        } else {
            Some(assignments)
        }
    }

    /// 拆分本体；拆不开时给出原因码（残留普查按它聚合）。供 Census 的两参形。
    pub(crate) fn span_store(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> Option<Vec<SemanticStatement>> {
        let mut next_local = 1_000_000;
        Self::span_store_full(statement, evaluator, resolver, &mut next_local)
    }

    fn span_store_full(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        next_local: &mut i32,
    ) -> Option<Vec<SemanticStatement>> {
        let _ = next_local;
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !(name.as_ref() == "store.compound" || name.as_ref() == "store.unknown") {
            return None;
        }
        let (values, target, offset) = Self::span_store_parts(statement)?;
        if values.is_empty() {
            return None;
        }
        // 降层没记下访问宽度时，只有一路的写按值本身的宽度算；多路同宽标量按各路等宽推算。
        let width = if *access_width > 0 {
            *access_width
        } else if values.len() == 1 {
            Self::value_width(&values[0], resolver)
        } else {
            let uniform = Self::uniform_lane_width(&values, resolver);
            if uniform > 0 {
                uniform * values.len() as i32
            } else {
                0
            }
        };
        let _ = arguments;
        if width <= 0 || width % values.len() as i32 != 0 {
            return None;
        }
        let (address, _) = evaluator.evaluate_raw(&target);
        let address = address?;
        let lane = width / values.len() as i32;
        let mut assignments = Vec::new();
        for (index, value) in values.iter().enumerate() {
            let mut at = address.clone();
            at.offset = address
                .offset
                .wrapping_add(offset)
                .wrapping_add(index as i64 * lane as i64);
            let at = AddressEvaluator::rebase(Some(at))?;
            let (written, _failure) = Self::lane_assignments(
                value,
                &at,
                lane,
                &statement.evidence,
                Some(&mut *evaluator),
                resolver,
                next_local,
                None,
                -1,
            );
            let Some(written) = written else {
                return None;
            };
            assignments.extend(written);
        }
        Some(assignments)
    }

    /// 一次写全落在值类型的填充上：什么也没写。
    pub(crate) fn is_padding_store(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return false;
        };
        if name.as_ref() != "store.unknown" || *access_width <= 0 {
            return false;
        }
        if !matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        let Some((_, address)) = Self::store_address_full(statement, evaluator) else {
            return false;
        };
        let width = *access_width as i64;
        if let Some(array) = &address.base
            && ManagedArrayType::is_array(&array.ty)
        {
            let Some((element, stride)) = resolver.element_layout(&array.ty) else {
                return false;
            };
            let vector = ManagedArrayType::VECTOR_OFFSET as i64;
            let mut within = (address.offset - vector) % stride;
            if within < 0 {
                within += stride;
            }
            return within + width <= stride
                && resolver.is_padding(&element, within, within + width);
        }
        if !address.terms.is_empty() {
            return false;
        }
        let Some((_, owner)) = Self::span_container(&address, resolver) else {
            return false;
        };
        if resolver.is_value_owner(&owner) {
            return resolver.value_size(&owner).is_some_and(|size| {
                address.offset >= 0
                    && address.offset + width <= size as i64
                    && resolver.is_padding(&owner, address.offset, address.offset + width)
            });
        }
        // 引用类型对象内的值类型字段：整段写完全落在已绑定字段内部填充区上。
        if let Some((field, field_start)) = resolver.lookup.find_enclosing_value_field(
            &owner,
            address.offset,
            resolver.context.as_ref(),
        ) && let TypeConstraint::ManagedValue { ty: field_type, .. } = &field.ty
            && let Some(field_size) = resolver.value_size(field_type)
        {
            let inner = address.offset - field_start;
            return inner >= 0
                && inner + width <= field_size as i64
                && resolver.is_padding(field_type, inner, inner + width);
        }
        false
    }

    pub(crate) fn value_width(value: &SemanticExpression, resolver: &AccessPathResolver) -> i32 {
        match &value.ty {
            TypeConstraint::Float { width, .. } => width / 8,
            TypeConstraint::Integer { width, .. } => width / 8,
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } => width / 8,
                _ => 0,
            },
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::ManagedValue { ty: key, .. } => resolver.value_size(key).unwrap_or(0),
            _ => 0,
        }
    }

    /// 写的各条 lane、目标与常数位移。
    pub(crate) fn span_store_parts(
        statement: &SemanticStatement,
    ) -> Option<(Vec<Arc<SemanticExpression>>, Arc<SemanticExpression>, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            value_count,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        // 寄存器变址写：地址是 base + index。
        if (name.as_ref() == "store.unknown" || *value_count == 1)
            && arguments.len() == 3
            && AccessPathFacts::try_integer(&arguments[2]).is_none()
        {
            let sum = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(arguments[1].clone()),
                    right: Arc::new(arguments[2].clone()),
                },
                ty: arguments[2].ty.clone(),
                evidence: statement.evidence.clone(),
            });
            return Some((vec![Arc::new(arguments[0].clone())], sum, 0));
        }
        let mut offset: i64 = 0;
        let mut count = arguments.len();
        if count >= 3
            && let Some(displacement) = AccessPathFacts::try_integer(&arguments[count - 1])
            && !(name.as_ref() == "store.compound"
                && count == 3
                && AccessPathFacts::try_integer(&arguments[1]).is_some())
        {
            offset = displacement;
            count -= 1;
        }
        let values: Vec<Arc<SemanticExpression>> = arguments[..count - 1]
            .iter()
            .map(|a| Arc::new(a.clone()))
            .collect();
        if name.as_ref() == "store.unknown" && values.len() != 1 {
            return None;
        }
        Some((values, Arc::new(arguments[count - 1].clone()), offset))
    }

    /// 跨字段 span 拷贝源的布局宿主。
    pub(crate) fn source_span_owner(
        receiver: &SemanticExpression,
        resolver: &AccessPathResolver,
    ) -> Option<TypeKey> {
        match &receiver.ty {
            TypeConstraint::ManagedValue { ty: key, .. } if resolver.is_value_owner(key) => {
                Some(key.clone())
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if resolver.is_value_this(receiver, key) =>
            {
                Some(key.clone())
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                resolver.object_layout_owner(key)
            }
            TypeConstraint::ManagedByRef { ty: Some(key), .. } if resolver.is_value_owner(key) => {
                Some(key.clone())
            }
            _ => None,
        }
    }

    /// 没有下标项时 lane 写进的容器就是基址本身（数组元素不在此列）。
    pub(crate) fn span_container(
        at: &LinearAddress,
        resolver: &AccessPathResolver,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        if at.base.is_none() || !at.terms.is_empty() {
            return None;
        }
        let container = at.base.as_ref().unwrap();
        if ManagedArrayType::is_array(&container.ty) {
            return None;
        }
        match &container.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if resolver.is_value_this(container, key) =>
            {
                Some((container.clone(), key.clone()))
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => resolver
                .object_layout_owner(key)
                .map(|layout| (container.clone(), layout)),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } if resolver.is_value_owner(key) => {
                Some((container.clone(), key.clone()))
            }
            TypeConstraint::ManagedValue { ty: key, .. } if resolver.is_value_owner(key) => {
                Some((container.clone(), key.clone()))
            }
            _ => None,
        }
    }

    pub(crate) fn chain(
        container: &Arc<SemanticExpression>,
        path: &[InstanceFieldBinding],
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let mut target = container.clone();
        for binding in path {
            target = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: binding.key.clone(),
                    receiver: Some(target),
                    is_static: false,
                },
                ty: binding.ty.clone(),
                evidence: evidence.clone(),
            });
        }
        target
    }

    pub(crate) fn uniform_lane_width(
        values: &[Arc<SemanticExpression>],
        resolver: &AccessPathResolver,
    ) -> i32 {
        if values.is_empty() {
            return 0;
        }
        let first = Self::value_width(&values[0], resolver);
        if first <= 0 {
            return 0;
        }
        // 无 AccessWidth 的多路写中，32 位整数操作数可能来自被收窄的 64 位寄存器；
        // 仅放行显式浮点或 8/16 字节类型，避免把 stp x 误拆成 +0/+4。
        if first < 8
            && values
                .iter()
                .any(|v| !matches!(v.ty, TypeConstraint::Float { width: 32, .. }))
        {
            return 0;
        }
        for v in &values[1..] {
            if Self::value_width(v, resolver) != first {
                return 0;
            }
        }
        first
    }

    pub(crate) fn may_field_expressions_alias(
        write_target: &SemanticExpression,
        read_source: &SemanticExpression,
    ) -> bool {
        if super::semantic_definitions::SemanticDefinitions::structurally_equal(
            &Arc::new(write_target.clone()),
            &Arc::new(read_source.clone()),
        ) {
            return true;
        }
        let (
            SemanticExpressionKind::Field {
                key: wf_key,
                receiver: wf_receiver,
                is_static: wf_static,
                ..
            },
            SemanticExpressionKind::Field {
                key: rf_key,
                receiver: rf_receiver,
                is_static: rf_static,
                ..
            },
        ) = (&write_target.kind, &read_source.kind)
        else {
            return false;
        };
        if wf_key.name == rf_key.name
            && super::access_path_facts::same_type(
                Some(&wf_key.declaring_type),
                Some(&rf_key.declaring_type),
            )
        {
            if *wf_static || *rf_static {
                return true;
            }
            if let (Some(wl), Some(rl)) = (wf_receiver, rf_receiver)
                && matches!(wl.ty, TypeConstraint::ManagedValue { .. })
                && matches!(rl.ty, TypeConstraint::ManagedValue { .. })
                && matches!((&wl.kind, &rl.kind), (SemanticExpressionKind::Local { id: a, .. }, SemanticExpressionKind::Local { id: b, .. }) if a != b)
            {
                return false;
            }
            return true;
        }
        if let Some(wr) = wf_receiver
            && Self::may_field_expressions_alias(wr, read_source)
        {
            return true;
        }
        if let Some(rr) = rf_receiver
            && Self::may_field_expressions_alias(write_target, rr)
        {
            return true;
        }
        false
    }

    pub(crate) fn lane_assignments(
        value: &Arc<SemanticExpression>,
        at: &LinearAddress,
        lane: i32,
        evidence: &EvidenceSet,
        evaluator: Option<&mut AddressEvaluator>,
        resolver: &mut AccessPathResolver,
        next_local: &mut i32,
        current_block: Option<&SemanticBlock>,
        current_index: i32,
    ) -> (Option<Vec<SemanticStatement>>, Option<String>) {
        let mut failure: Option<String>;
        if Self::is_zero_value(value) {
            let zero = Self::zero_lane(at, lane, evidence, resolver)
                .or_else(|| Self::static_constant_lane(0, at, lane, evidence, resolver))
                .or_else(|| Self::array_constant_lane(0, at, lane, evidence, resolver, true));
            failure = if zero.is_none() {
                Some("zero".to_string())
            } else {
                None
            };
            return (zero, failure);
        }
        if matches!(lane, 2 | 4 | 8)
            && let Some(packed) = AccessPathFacts::try_integer(value)
        {
            let bits = packed as u64;
            if let Some(static_packed) =
                Self::static_constant_lane(bits, at, lane, evidence, resolver)
            {
                return (Some(static_packed), None);
            }
            if let Some(instance_packed) =
                Self::instance_constant_lane(bits, at, lane, evidence, resolver)
            {
                return (Some(instance_packed), None);
            }
            if let Some(array_packed) =
                Self::array_constant_lane(bits, at, lane, evidence, resolver, false)
            {
                return (Some(array_packed), None);
            }
        }
        if let Some(ext_copied) =
            Self::try_ext_lane_span_copy(value, at, lane, evidence, resolver, next_local)
        {
            return (Some(ext_copied), None);
        }
        if let Some(copied) = Self::lane_span_copy(
            value,
            at,
            lane,
            evidence,
            evaluator,
            resolver,
            next_local,
            current_block,
            current_index,
        ) {
            return (Some(copied), None);
        }
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() != "Default")
            || matches!(value.kind, SemanticExpressionKind::Unknown { .. })
        {
            return (None, Some("value:intrinsic".to_string()));
        }
        failure = Some("value:shape".to_string());
        for (lane_value, access) in Self::lane_candidates(value, at, lane, evidence, resolver) {
            let untyped = matches!(access, TypeConstraint::Unknown { .. });
            resolver.access_bytes = if untyped { lane } else { 0 };
            let resolved = resolver.resolve(at, &access, evidence);
            resolver.access_bytes = 0;
            match resolved {
                Some(lvalue)
                    if !AccessPathResolver::is_read_only_runtime_member(&lvalue)
                        && (!untyped || resolver.slot_width(&lvalue.ty) == Some(lane)) =>
                {
                    let retargeted = Self::retarget(&lane_value, &lvalue.ty);
                    return (
                        Some(vec![SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: lvalue,
                                value: retargeted,
                            },
                            evidence: evidence.clone(),
                        }]),
                        None,
                    );
                }
                _ => {
                    failure = Some("resolve:".to_string());
                }
            }
        }
        (None, failure)
    }

    fn lane_candidates(
        value: &Arc<SemanticExpression>,
        _at: &LinearAddress,
        lane: i32,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
    ) -> Vec<(Arc<SemanticExpression>, TypeConstraint)> {
        let mut out: Vec<(Arc<SemanticExpression>, TypeConstraint)> = Vec::new();
        match &value.ty {
            TypeConstraint::Float { width, .. } if *width == lane * 8 => {
                out.push((value.clone(), value.ty.clone()));
            }
            TypeConstraint::Integer { width, .. } if *width == lane * 8 => {
                out.push((value.clone(), value.ty.clone()));
            }
            TypeConstraint::Enum { underlying, .. } if matches!(&**underlying, TypeConstraint::Integer { width, .. } if *width == lane * 8) =>
            {
                out.push((value.clone(), value.ty.clone()));
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
                if lane == 8 =>
            {
                out.push((value.clone(), value.ty.clone()));
            }
            TypeConstraint::Unknown { .. } => {
                out.push((value.clone(), value.ty.clone()));
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                if resolver.value_size(key) == Some(lane) {
                    out.push((value.clone(), value.ty.clone()));
                    out.push((
                        value.clone(),
                        TypeConstraint::Integer {
                            width: lane * 8,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                    ));
                    return out;
                }
                if Self::whole_field_fits_owner_slot(_at, lane, key, resolver) {
                    out.push((value.clone(), value.ty.clone()));
                    return out;
                }
                for access in [
                    TypeConstraint::Float {
                        width: lane * 8,
                        evidence: evidence.clone(),
                    },
                    TypeConstraint::Integer {
                        width: lane * 8,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                ] {
                    if let Some(first) =
                        resolver.resolve_value_field(value, key, 0, &access, evidence)
                    {
                        out.push((first.clone(), first.ty.clone()));
                        break;
                    }
                }
            }
            _ => {}
        }
        out
    }

    fn whole_field_fits_owner_slot(
        at: &LinearAddress,
        lane: i32,
        value_key: &TypeKey,
        resolver: &AccessPathResolver,
    ) -> bool {
        if !at.terms.is_empty() {
            return false;
        }
        if resolver
            .value_size(value_key)
            .is_some_and(|size| size <= lane)
        {
            return false;
        }
        let Some((_, owner)) = Self::span_container(at, resolver) else {
            return false;
        };
        let Some(field) =
            resolver
                .lookup
                .find_instance_field(&owner, at.offset, resolver.context.as_ref())
        else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: field_key, .. } = &field.ty else {
            return false;
        };
        if !super::access_path_facts::same_type(Some(field_key), Some(value_key)) {
            return false;
        }
        let end = at.offset + lane as i64;
        for probe in at.offset + 1..end {
            if resolver
                .lookup
                .find_instance_field(&owner, probe, resolver.context.as_ref())
                .is_some()
            {
                return false;
            }
        }
        if resolver
            .value_size(&owner)
            .is_some_and(|size| end >= size as i64)
        {
            return true;
        }
        resolver
            .lookup
            .find_instance_field(&owner, end, resolver.context.as_ref())
            .is_some()
    }

    fn zero_lane(
        at: &LinearAddress,
        lane: i32,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
    ) -> Option<Vec<SemanticStatement>> {
        let (container, owner) = Self::span_container(at, resolver)?;
        let leaves = resolver.leaves_in_span(&owner, at.offset, lane)?;
        Some(
            leaves
                .iter()
                .map(|path| Self::chain(&container, path, evidence))
                .map(|target| {
                    let zero = Self::typed_zero(&target.ty, evidence.clone(), Some(resolver));
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: zero,
                        },
                        evidence: evidence.clone(),
                    }
                })
                .collect(),
        )
    }

    fn lane_span_copy(
        value: &Arc<SemanticExpression>,
        at: &LinearAddress,
        lane: i32,
        evidence: &EvidenceSet,
        evaluator: Option<&mut AddressEvaluator>,
        resolver: &mut AccessPathResolver,
        next_local: &mut i32,
        current_block: Option<&SemanticBlock>,
        current_index: i32,
    ) -> Option<Vec<SemanticStatement>> {
        if let Some(evaluator) = evaluator
            && matches!(lane, 8 | 16)
        {
            let mut compound_load: Option<Arc<SemanticExpression>> = match &value.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "load.compound" =>
                {
                    Some(value.clone())
                }
                SemanticExpressionKind::Local { id, .. } => {
                    let defined = resolver.definition.as_ref().and_then(|f| f(*id))?;
                    if matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "load.compound" && !arguments.is_empty())
                        && Self::is_field_load_stable_until(
                            current_block,
                            current_index,
                            *id,
                            &Arc::new(match &defined.kind {
                                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                                    arguments[0].clone()
                                }
                                _ => unreachable!(),
                            }),
                        )
                    {
                        Some(defined)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(load) = compound_load.take() {
                let load_width_ok = matches!(&load.kind, SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } if *access_width == 0 || *access_width == lane);
                let (src_at, _) = if load_width_ok {
                    Self::load_address(&load, evaluator)
                } else {
                    (None, None)
                };
                if let Some(src_at) = src_at
                    && let Some((src_container, src_owner)) =
                        Self::span_container(&src_at, resolver)
                    && let Some((dst_container, dst_owner)) = Self::span_container(at, resolver)
                    && matches!(dst_container.ty, TypeConstraint::ManagedReference { .. })
                {
                    let src_pieces = resolver.pieces_in_span(&src_owner, src_at.offset, lane, 0);
                    let dst_pieces = resolver.pieces_in_span(&dst_owner, at.offset, lane, 0);
                    if let (Some(src_pieces), Some(dst_pieces)) = (src_pieces, dst_pieces)
                        && src_pieces.len() >= 2
                        && dst_pieces.len() == src_pieces.len()
                        && src_pieces.iter().all(|p| p.path.len() == 1)
                        && dst_pieces.iter().all(|p| p.path.len() == 1)
                        && dst_pieces.iter().zip(src_pieces.iter()).all(|(d, s)| {
                            d.offset - at.offset == s.offset - src_at.offset
                                && d.width == s.width
                                && khymics_core::ir::TypeConstraintShape::same(
                                    Some(&d.path.last().unwrap().ty),
                                    Some(&s.path.last().unwrap().ty),
                                )
                        })
                    {
                        let pairs: Vec<(
                            Arc<SemanticExpression>,
                            Arc<SemanticExpression>,
                            i64,
                            i64,
                        )> = dst_pieces
                            .iter()
                            .zip(src_pieces.iter())
                            .map(|(d, s)| {
                                (
                                    Self::chain(&dst_container, &d.path, evidence),
                                    Self::chain(&src_container, &s.path, evidence),
                                    d.offset,
                                    s.offset,
                                )
                            })
                            .collect();
                        return Some(Self::emit_non_clobbering_span_assignments(
                            pairs, evidence, next_local,
                        ));
                    }
                }
            }
        }

        let field_expr: Option<Arc<SemanticExpression>> = match &value.kind {
            SemanticExpressionKind::Field { .. } => Some(value.clone()),
            SemanticExpressionKind::Local { id, .. } => resolver
                .definition
                .as_ref()
                .and_then(|f| f(*id))
                .filter(|def| {
                    matches!(
                        &def.kind,
                        SemanticExpressionKind::Field {
                            receiver: Some(_),
                            ..
                        }
                    ) && Self::is_field_load_stable_until(
                        current_block,
                        current_index,
                        *id,
                        match &def.kind {
                            SemanticExpressionKind::Field {
                                receiver: Some(r), ..
                            } => r,
                            _ => unreachable!(),
                        },
                    )
                }),
            _ => None,
        };
        let field_expr = field_expr?;
        let SemanticExpressionKind::Field {
            key: first,
            receiver: Some(source),
            ..
        } = &field_expr.kind
        else {
            return None;
        };
        let source = source.clone();
        let first = first.clone();
        let source_owner = Self::source_span_owner(&source, resolver)?;
        if Self::value_width(&field_expr, resolver) >= lane {
            return None;
        }
        let source_start = resolver.offset_of_field(&source_owner, &first)?;
        let source_pieces = resolver.pieces_in_span(&source_owner, source_start, lane, 0)?;
        let (container, owner) = Self::span_container(at, resolver)?;
        let target_pieces = resolver.pieces_in_span(&owner, at.offset, lane, 0)?;
        if target_pieces.len() != source_pieces.len()
            || !target_pieces
                .iter()
                .zip(source_pieces.iter())
                .all(|(d, s)| {
                    d.offset - at.offset == s.offset - source_start
                        && d.width == s.width
                        && khymics_core::ir::TypeConstraintShape::same(
                            Some(&d.path.last().unwrap().ty),
                            Some(&s.path.last().unwrap().ty),
                        )
                })
        {
            return None;
        }
        let pairs: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64, i64)> =
            target_pieces
                .iter()
                .zip(source_pieces.iter())
                .map(|(d, s)| {
                    (
                        Self::chain(&container, &d.path, evidence),
                        Self::chain(&source, &s.path, evidence),
                        d.offset,
                        s.offset,
                    )
                })
                .collect();
        Some(Self::emit_non_clobbering_span_assignments(
            pairs, evidence, next_local,
        ))
    }

    fn is_field_load_stable_until(
        block: Option<&SemanticBlock>,
        store_index: i32,
        local_id: i32,
        field_receiver: &Arc<SemanticExpression>,
    ) -> bool {
        let Some(block) = block else {
            return false;
        };
        if store_index < 0 || store_index as usize >= block.statements.len() {
            return false;
        }
        let mut def_index: i32 = -1;
        for i in (0..store_index).rev() {
            if let SemanticStatementKind::Assign { target, .. } = &block.statements[i as usize].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                def_index = i;
                break;
            }
        }
        if def_index < 0 {
            return false;
        }
        let mut recv_locals: HashSet<i32> = HashSet::new();
        let mut recv_params: HashSet<i32> = HashSet::new();
        for node in SemanticExpressionWalk::all(Some(field_receiver)) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    recv_locals.insert(id.to_owned());
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    recv_params.insert(index.to_owned());
                }
                _ => {}
            }
        }
        for i in def_index + 1..store_index {
            let stmt = &block.statements[i as usize];
            let bad = matches!(
                stmt.kind,
                SemanticStatementKind::MemoryFence { .. }
                    | SemanticStatementKind::StoreIntrinsic { .. }
            ) || matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. } if !matches!(target.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }))
                || matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. } if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) && matches!(target.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }))
                || matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if recv_locals.contains(id)))
                || matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Parameter { index, .. } if recv_params.contains(index)))
                || SemanticExpressionWalk::roots(stmt)
                    .iter()
                    .any(|r| super::evaluation_effects::EvaluationEffects::writes_memory(r));
            if bad {
                return false;
            }
        }
        let _ = local_id;
        true
    }

    fn emit_non_clobbering_span_assignments(
        pairs: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64, i64)>,
        evidence: &EvidenceSet,
        next_local: &mut i32,
    ) -> Vec<SemanticStatement> {
        let mut needs_temps = false;
        'outer: for i in 0..pairs.len() {
            for j in i + 1..pairs.len() {
                if Self::may_field_expressions_alias(&pairs[i].0, &pairs[j].1) {
                    needs_temps = true;
                    break 'outer;
                }
            }
        }
        if !needs_temps {
            return pairs
                .into_iter()
                .map(|(dst, src, _, _)| SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: dst,
                        value: src,
                    },
                    evidence: evidence.clone(),
                })
                .collect();
        }
        let mut result = Vec::with_capacity(pairs.len() * 2);
        let mut temps: Vec<Arc<SemanticExpression>> = Vec::with_capacity(pairs.len());
        for (dst, src, _, _) in &pairs {
            let _ = dst;
            let temp = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *next_local,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: src.ty.clone(),
                evidence: evidence.clone(),
            });
            *next_local += 1;
            result.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: temp.clone(),
                    value: src.clone(),
                },
                evidence: evidence.clone(),
            });
            temps.push(temp);
        }
        for (i, (dst, _, _, _)) in pairs.iter().enumerate() {
            result.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: dst.clone(),
                    value: temps[i].clone(),
                },
                evidence: evidence.clone(),
            });
        }
        result
    }

    fn try_ext_lane_span_copy(
        value: &Arc<SemanticExpression>,
        at: &LinearAddress,
        lane: i32,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
        next_local: &mut i32,
    ) -> Option<Vec<SemanticStatement>> {
        if lane != 16 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.ext" || arguments.len() != 3 {
            return None;
        }
        let shift = AccessPathFacts::try_integer(&arguments[2])?;
        if shift <= 0 || shift >= 16 {
            return None;
        }
        let (low_receiver, low_first) = match &arguments[0].kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(_r),
                ..
            } => (Arc::new(arguments[0].clone()), key.clone()),
            _ => return None,
        };
        let (high_receiver, high_first) = match &arguments[1].kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(r),
                ..
            } => {
                let _ = r;
                (Arc::new(arguments[1].clone()), key.clone())
            }
            _ => return None,
        };
        let _ = (&low_receiver, &high_receiver);
        let (low_expr, low_key) = (
            Arc::new(arguments[0].clone()),
            if let SemanticExpressionKind::Field { key, .. } = &arguments[0].kind {
                key.clone()
            } else {
                unreachable!()
            },
        );
        let (high_expr, high_key) = (
            Arc::new(arguments[1].clone()),
            if let SemanticExpressionKind::Field { key, .. } = &arguments[1].kind {
                key.clone()
            } else {
                unreachable!()
            },
        );
        let _ = (low_first, high_first);
        let low_source = match &low_expr.kind {
            SemanticExpressionKind::Field {
                receiver: Some(r), ..
            } => r.clone(),
            _ => return None,
        };
        let high_source = match &high_expr.kind {
            SemanticExpressionKind::Field {
                receiver: Some(r), ..
            } => r.clone(),
            _ => return None,
        };
        let low_owner = Self::source_span_owner(&low_source, resolver)?;
        let high_owner = Self::source_span_owner(&high_source, resolver)?;
        let low_start = resolver.offset_of_field(&low_owner, &low_key)?;
        let high_start = resolver.offset_of_field(&high_owner, &high_key)?;
        let (target_container, target_owner) = Self::span_container(at, resolver)?;
        let low_len = (16 - shift) as i32;
        let high_len = shift as i32;
        let low_pieces = resolver.pieces_in_span(&low_owner, low_start + shift, low_len, 0)?;
        let high_pieces = resolver.pieces_in_span(&high_owner, high_start, high_len, 0)?;
        let target_pieces = resolver.pieces_in_span(&target_owner, at.offset, 16, 0)?;
        let mut source_entries: Vec<(i64, i32, Arc<SemanticExpression>, TypeConstraint)> =
            Vec::new();
        for piece in &low_pieces {
            source_entries.push((
                piece.offset - (low_start + shift),
                piece.width,
                Self::chain(&low_source, &piece.path, evidence),
                piece.path.last().unwrap().ty.clone(),
            ));
        }
        for piece in &high_pieces {
            source_entries.push((
                low_len as i64 + (piece.offset - high_start),
                piece.width,
                Self::chain(&high_source, &piece.path, evidence),
                piece.path.last().unwrap().ty.clone(),
            ));
        }
        if source_entries.len() != target_pieces.len() {
            return None;
        }
        let mut pairs: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>, i64, i64)> =
            Vec::new();
        for (i, dst) in target_pieces.iter().enumerate() {
            let src = &source_entries[i];
            let dst_rel = dst.offset - at.offset;
            if dst_rel != src.0
                || dst.width != src.1
                || !khymics_core::ir::TypeConstraintShape::same(
                    Some(&dst.path.last().unwrap().ty),
                    Some(&src.3),
                )
            {
                return None;
            }
            pairs.push((
                Self::chain(&target_container, &dst.path, evidence),
                src.2.clone(),
                dst.offset,
                src.0,
            ));
        }
        Some(Self::emit_non_clobbering_span_assignments(
            pairs, evidence, next_local,
        ))
    }

    fn static_constant_lane(
        bits: u64,
        at: &LinearAddress,
        lane: i32,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
    ) -> Option<Vec<SemanticStatement>> {
        if !at.terms.is_empty() {
            return None;
        }
        let leaf = at.base.as_ref()?;
        let holder = match OriginScope::kind_of(leaf) {
            Some(kind)
                if kind.runtime == Some(crate::analysis::origins::RuntimeKind::StaticStorage) =>
            {
                kind.subject.clone()
            }
            _ => resolver.try_semantic_static_storage_owner(leaf),
        }?;
        let statics = resolver.static_lookup.as_ref()?;
        let fields = statics.complete_static_fields(&holder)?;
        if fields.is_empty() {
            return None;
        }
        let start = at.offset;
        let end = start + lane as i64;
        let mut covered: Vec<(khymics_core::model::FieldKey, i32, TypeConstraint, i64)> =
            Vec::new();
        for field in fields.iter() {
            let Some(width) = resolver.slot_width(&field.ty).filter(|w| *w > 0) else {
                if field.offset as i64 >= start && (field.offset as i64) < end {
                    return None;
                }
                continue;
            };
            let f_start = field.offset as i64;
            let f_end = f_start + width as i64;
            if f_end <= start || f_start >= end {
                continue;
            }
            if f_start < start || f_end > end {
                return None;
            }
            covered.push((field.key.clone(), width, field.ty.clone(), f_start));
        }
        if covered.is_empty() {
            return None;
        }
        covered.sort_by_key(|(_, _, _, off)| *off);
        let mut assignments = Vec::new();
        for (key, width, ty, f_start) in covered {
            let rel = (f_start - start) as i32;
            let sliced =
                Self::try_slice_packed_constant(bits, rel, width, &ty, evidence, resolver)?;
            assignments.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: field_arc_local(key, ty.clone(), evidence),
                    value: sliced,
                },
                evidence: evidence.clone(),
            });
        }
        Some(assignments)
    }

    fn instance_constant_lane(
        bits: u64,
        at: &LinearAddress,
        lane: i32,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
    ) -> Option<Vec<SemanticStatement>> {
        let (container, owner) = Self::span_container(at, resolver)?;
        let pieces = resolver.pieces_in_span(&owner, at.offset, lane, 0)?;
        if pieces.len() < 2 {
            return None;
        }
        let mut assignments = Vec::new();
        for piece in &pieces {
            let rel = (piece.offset - at.offset) as i32;
            if rel < 0 || rel + piece.width > lane {
                return None;
            }
            let target = Self::chain(&container, &piece.path, evidence);
            let sliced = Self::try_slice_packed_constant(
                bits,
                rel,
                piece.width,
                &target.ty,
                evidence,
                resolver,
            )?;
            assignments.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target,
                    value: sliced,
                },
                evidence: evidence.clone(),
            });
        }
        Some(assignments)
    }

    fn array_constant_lane(
        bits: u64,
        at: &LinearAddress,
        lane: i32,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
        all_zero: bool,
    ) -> Option<Vec<SemanticStatement>> {
        if !all_zero && lane > 8 {
            return None;
        }
        let saved_bytes = resolver.access_bytes;
        let saved_exact = resolver.exact_width;
        let result = (|| {
            resolver.access_bytes = 0;
            resolver.exact_width = false;
            let first =
                resolver.resolve(at, &TypeConstraint::unknown(evidence.clone()), evidence)?;
            if !matches!(
                &first.kind,
                SemanticExpressionKind::ArrayElement { second: None, .. }
            ) {
                return None;
            }
            let elem_type = first.ty.clone();
            if !matches!(
                elem_type,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            ) {
                return None;
            }
            let elem_width = resolver.slot_width(&elem_type).filter(|w| *w > 0)?;
            if elem_width >= lane || lane % elem_width != 0 {
                return None;
            }
            let count = lane / elem_width;
            let mut assignments = Vec::new();
            resolver.access_bytes = elem_width;
            resolver.exact_width = true;
            for index in 0..count {
                let byte_offset = index * elem_width;
                let mut elem_at = at.clone();
                elem_at.offset = at.offset.wrapping_add(byte_offset as i64);
                let elem_at = AddressEvaluator::rebase(Some(elem_at))?;
                let element = resolver.resolve(&elem_at, &elem_type, evidence)?;
                if !matches!(element.kind, SemanticExpressionKind::ArrayElement { .. }) {
                    return None;
                }
                let sliced = if all_zero {
                    Self::try_slice_packed_constant(
                        0, 0, elem_width, &elem_type, evidence, resolver,
                    )?
                } else {
                    Self::try_slice_packed_constant(
                        bits,
                        byte_offset,
                        elem_width,
                        &elem_type,
                        evidence,
                        resolver,
                    )?
                };
                assignments.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: element,
                        value: sliced,
                    },
                    evidence: evidence.clone(),
                });
            }
            Some(assignments)
        })();
        resolver.access_bytes = saved_bytes;
        resolver.exact_width = saved_exact;
        result
    }

    fn try_slice_packed_constant(
        bits: u64,
        byte_offset: i32,
        byte_width: i32,
        field_type: &TypeConstraint,
        evidence: &EvidenceSet,
        resolver: &AccessPathResolver,
    ) -> Option<Arc<SemanticExpression>> {
        if byte_offset < 0 || byte_width <= 0 || byte_offset + byte_width > 8 {
            return None;
        }
        let raw = if byte_width == 8 {
            bits
        } else {
            (bits >> (byte_offset * 8)) & ((1u64 << (byte_width * 8)) - 1)
        };
        let const_expr = |value: khymics_core::ir::ConstValue| {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value,
                    written_to_register: false,
                },
                ty: field_type.clone(),
                evidence: evidence.clone(),
            })
        };
        match field_type {
            TypeConstraint::Float { width: 32, .. } if byte_width == 4 => {
                Some(const_expr(khymics_core::ir::ConstValue::F32(f32::from_bits(raw as u32))))
            }
            TypeConstraint::Float { width: 64, .. } if byte_width == 8 => {
                Some(const_expr(khymics_core::ir::ConstValue::F64(f64::from_bits(raw))))
            }
            TypeConstraint::Integer { width: 1, .. } if byte_width == 1 => {
                if raw > 1 {
                    None
                } else {
                    Some(const_expr(khymics_core::ir::ConstValue::Bool(raw != 0)))
                }
            }
            TypeConstraint::Integer { width: 16, is_character: true, .. } if byte_width == 2 => {
                Some(const_expr(khymics_core::ir::ConstValue::Char(
                    char::from_u32(raw as u32).unwrap_or('\0'),
                )))
            }
            TypeConstraint::Integer { width: int_bits, signedness: sign, .. }
                if byte_width == (*int_bits / 8).max(1) =>
            {
                let value = if *int_bits == 64 && *sign == Signedness::Unsigned {
                    khymics_core::ir::ConstValue::U64(raw)
                } else if *sign == Signedness::Signed {
                    khymics_core::ir::ConstValue::I64(Self::sign_extend(raw, *int_bits))
                } else {
                    khymics_core::ir::ConstValue::I64(raw as i64)
                };
                Some(const_expr(value))
            }
            TypeConstraint::Enum { underlying, .. }
                if matches!(&**underlying, TypeConstraint::Integer { width: uw, .. } if byte_width == (*uw / 8).max(1)) =>
            {
                let (uw, us) = match &**underlying {
                    TypeConstraint::Integer { width, signedness, .. } => (*width, *signedness),
                    _ => unreachable!(),
                };
                let value = if uw == 64 && us == Signedness::Unsigned {
                    khymics_core::ir::ConstValue::U64(raw)
                } else if us == Signedness::Signed {
                    khymics_core::ir::ConstValue::I64(Self::sign_extend(raw, uw))
                } else {
                    khymics_core::ir::ConstValue::I64(raw as i64)
                };
                Some(const_expr(value))
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
                if byte_width == 8 && raw == 0 =>
            {
                Some(const_expr(khymics_core::ir::ConstValue::Null))
            }
            TypeConstraint::ManagedValue { ty: enum_key, .. }
                if resolver
                    .lookup
                    .find_instance_field(enum_key, 0, resolver.context.as_ref())
                    .is_some_and(|b| {
                        b.key.name.as_ref() == "value__"
                            && matches!(&b.ty, TypeConstraint::Integer { width: uw, .. } if byte_width == (*uw / 8).max(1))
                    }) =>
            {
                let underlying = resolver
                    .lookup
                    .find_instance_field(enum_key, 0, resolver.context.as_ref())
                    .unwrap();
                let (uw, us) = match &underlying.ty {
                    TypeConstraint::Integer { width, signedness, .. } => (*width, *signedness),
                    _ => unreachable!(),
                };
                let value = if uw == 64 && us == Signedness::Unsigned {
                    khymics_core::ir::ConstValue::U64(raw)
                } else if us == Signedness::Signed {
                    khymics_core::ir::ConstValue::I64(Self::sign_extend(raw, uw))
                } else {
                    khymics_core::ir::ConstValue::I64(raw as i64)
                };
                Some(const_expr(value))
            }
            TypeConstraint::ManagedValue { ty: value_key, .. }
                if raw == 0 && resolver.value_size(value_key) == Some(byte_width) =>
            {
                Some(Arc::new(SemanticExpression {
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
                    ty: field_type.clone(),
                    evidence: evidence.clone(),
                }))
            }
            _ => None,
        }
    }

    pub(crate) fn sign_extend(raw: u64, bits: i32) -> i64 {
        match bits {
            8 => raw as u8 as i8 as i64,
            16 => raw as u16 as i16 as i64,
            32 => raw as u32 as i32 as i64,
            _ => raw as i64,
        }
    }

    pub(crate) fn is_zero_value(value: &SemanticExpression) -> bool {
        AccessPathFacts::try_integer(value) == Some(0)
            || matches!(&value.kind, SemanticExpressionKind::Constant { value: khymics_core::ir::ConstValue::F32(v), .. } if *v == 0.0)
            || matches!(&value.kind, SemanticExpressionKind::Constant { value: khymics_core::ir::ConstValue::F64(v), .. } if *v == 0.0)
    }

    pub(crate) fn typed_zero(
        ty: &TypeConstraint,
        evidence: EvidenceSet,
        resolver: Option<&AccessPathResolver>,
    ) -> Arc<SemanticExpression> {
        let constant = |value: khymics_core::ir::ConstValue| {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value,
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            })
        };
        match ty {
            TypeConstraint::Float { width: 64, .. } => {
                constant(khymics_core::ir::ConstValue::F64(0.0))
            }
            TypeConstraint::Float { .. } => constant(khymics_core::ir::ConstValue::F32(0.0)),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                constant(khymics_core::ir::ConstValue::Null)
            }
            TypeConstraint::ManagedValue { ty: enum_key, .. } => {
                let is_enum_underlying_int64_unsigned = resolver.is_some_and(|r| {
                    r.lookup
                        .find_instance_field(enum_key, 0, r.context.as_ref())
                        .is_some_and(|binding| {
                            binding.key.name.as_ref() == "value__"
                                && matches!(
                                    &binding.ty,
                                    TypeConstraint::Integer {
                                        width: 64,
                                        signedness: Signedness::Unsigned,
                                        ..
                                    }
                                )
                        })
                });
                if is_enum_underlying_int64_unsigned {
                    constant(khymics_core::ir::ConstValue::U64(0))
                } else if resolver.is_some_and(|r| {
                    r.lookup
                        .find_instance_field(enum_key, 0, r.context.as_ref())
                        .is_some_and(|binding| binding.key.name.as_ref() == "value__")
                }) {
                    constant(khymics_core::ir::ConstValue::I64(0))
                } else {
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
                        ty: ty.clone(),
                        evidence,
                    })
                }
            }
            _ => constant(khymics_core::ir::ConstValue::I64(0)),
        }
    }

    // 供兄弟文件引用的块类型别名（C# `SemanticBlock?` 形参）。
}

fn field_arc_local(
    key: khymics_core::model::FieldKey,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key,
            receiver: None,
            is_static: true,
        },
        ty,
        evidence: evidence.clone(),
    })
}
