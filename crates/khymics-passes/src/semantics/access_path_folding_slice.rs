//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.Slice.cs`.
//!
//! 别的折叠都收不掉、一直留到语义阶段末尾的宽写：按目标的叶子字段逐个切。
//!
//! `CursorLanded` 已接线 `ArrayAddressing::collect_byte_cursors` / `try_slot`
//! （F2 已落地）。NOTE(port): `IncomingStackLayout` 在 landed
//! `incoming_stack_argument.rs` 中仍不存在（只有 `stack_locations` /
//! `parameter_locations`），`SliceIncomingStack` 分支 deferred
//! （`incoming_stack` 恒 None）；见 `slice_incoming_stack` 处精确签名。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::access_path_facts::{AccessPathFacts, same_type};
use super::access_path_folding::{AccessPathFolding, AccessPathFoldingResult};
use super::access_path_resolver::AccessPathResolver;
use super::array_addressing::ArrayAddressing;
use super::bit_pieces::BitPieces;
use super::linear_address::{AddressEvaluator, LinearAddress};
use super::semantic_resolvers::{
    IConstantMemoryReader, IInstanceFieldLookup, InstanceFieldBinding,
};
use super::value_image_decoding::ValueImageDecoding;
use crate::analysis::origins::{OriginScope, RuntimeKind};

/// C# `SliceLeaf` record。
#[derive(Clone, Debug)]
pub struct SliceLeaf {
    pub(crate) path: Vec<InstanceFieldBinding>,
    pub(crate) offset: i64,
    pub(crate) width: i32,
    pub(crate) ty: TypeConstraint,
}

#[derive(Clone)]
pub struct SlicePosition {
    pub(crate) block: SemanticBlock,
    pub(crate) index: i32,
    pub(crate) sites: IndexMap<i32, (i32, i32)>,
    pub(crate) facts: Arc<AccessPathFacts>,
}

/// C# `LaneSlice` record。
#[derive(Clone, Debug)]
pub struct LaneSlice {
    pub(crate) value: Arc<SemanticExpression>,
    pub(crate) root: Option<Arc<SemanticExpression>>,
    pub(crate) path: Option<Vec<InstanceFieldBinding>>,
}

/// C# `IncomingStackLayout`：已由 `incoming_stack_argument.rs` 落地（lead 补齐
/// `TryIncomingStackLayout` / `TryIncomingLoadOffset` 后改引真类型）。
pub(crate) use super::incoming_stack_argument::IncomingStackLayout;

pub struct LaneSlicer {
    pub lookup: Arc<dyn IInstanceFieldLookup>,
    pub resolver: AccessPathResolver,
    pub context: TypeKey,
    pub definition: Arc<dyn Fn(i32) -> Option<Arc<SemanticExpression>>>,
    pub memory: Option<Arc<dyn IConstantMemoryReader>>,
    pub incoming_stack: Option<IncomingStackLayout>,
    pub fired: HashSet<String>,
    pub position: Option<SlicePosition>,
    pub evaluator: Option<AddressEvaluator>,
    offsets: std::cell::RefCell<IndexMap<(TypeKey, String), Option<i64>>>,
    pub snapshots: IndexMap<i32, Vec<SemanticStatement>>,
    pub next_local: i32,
}

const SLICE_MAX_NESTING: i32 = 6;

fn int_ty(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn const_i32(value: i32, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::I32(value),
            written_to_register: false,
        },
        ty: int_ty(32, Signedness::Signed, evidence),
        evidence: evidence.clone(),
    })
}

fn binary_arc(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence: evidence.clone(),
    })
}

fn field_arc(
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        },
        ty,
        evidence: evidence.clone(),
    })
}

fn is_open_type_parameter(ty: &TypeConstraint) -> bool {
    super::array_addressing::ArrayAddressing::is_open_type_parameter(ty)
}

impl LaneSlicer {
    pub fn new(
        lookup: Arc<dyn IInstanceFieldLookup>,
        resolver: AccessPathResolver,
        context: TypeKey,
        definition: Arc<dyn Fn(i32) -> Option<Arc<SemanticExpression>>>,
    ) -> Self {
        Self {
            lookup,
            resolver,
            context,
            definition,
            memory: None,
            incoming_stack: None,
            fired: HashSet::new(),
            position: None,
            evaluator: None,
            offsets: std::cell::RefCell::new(IndexMap::new()),
            snapshots: IndexMap::new(),
            next_local: 0,
        }
    }

    pub fn deref_local(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..6 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let Some(next) = (self.definition)(*id) else {
                break;
            };
            current = next;
        }
        current
    }

    fn static_storage_owner(&self, base_value: &SemanticExpression) -> Option<TypeKey> {
        if let Some(kind) = OriginScope::kind_of(base_value)
            && kind.runtime == Some(RuntimeKind::StaticStorage)
        {
            return kind.subject.clone();
        }
        self.resolver.try_semantic_static_storage_owner(base_value)
    }

    pub fn container(
        &mut self,
        at: &LinearAddress,
        width: i32,
        evidence: &EvidenceSet,
        allow_stub_class: bool,
    ) -> Option<(Arc<SemanticExpression>, TypeKey, i64)> {
        if let Some((container, owner)) = AccessPathFolding::span_container(at, &self.resolver) {
            self.fired.insert("container:base".to_string());
            return Some((container, owner, at.offset));
        }
        if allow_stub_class
            && at.terms.is_empty()
            && let Some(stub_base) = &at.base
            && !ManagedArrayType::is_array(&stub_base.ty)
        {
            if let TypeConstraint::ManagedValue { ty: mv_key, .. } = &stub_base.ty
                && self.lookup.is_value_type(mv_key, Some(&self.context)) != Some(false)
            {
                self.fired.insert("container:base".to_string());
                return Some((stub_base.clone(), mv_key.clone(), at.offset));
            }
            if let TypeConstraint::ManagedByRef {
                ty: Some(by_ref_key),
                ..
            } = &stub_base.ty
                && self.lookup.is_value_type(by_ref_key, Some(&self.context)) != Some(false)
            {
                self.fired.insert("container:base".to_string());
                return Some((stub_base.clone(), by_ref_key.clone(), at.offset));
            }
            if let TypeConstraint::ManagedReference {
                ty: Some(stub_key), ..
            } = &stub_base.ty
                && !is_open_type_parameter(&stub_base.ty)
                && stub_key.full_name() != "System.String"
                && self
                    .lookup
                    .is_value_type(stub_key, Some(&self.context))
                    .is_none()
                && (self
                    .lookup
                    .find_instance_field(stub_key, at.offset, Some(&self.context))
                    .is_some()
                    || self
                        .lookup
                        .find_enclosing_value_field(stub_key, at.offset, Some(&self.context))
                        .is_some())
            {
                self.fired.insert("container:base".to_string());
                return Some((stub_base.clone(), stub_key.clone(), at.offset));
            }
        }
        let array = at.base.as_ref()?;
        if !ManagedArrayType::is_array(&array.ty) {
            return None;
        }
        let (element, stride) = self.resolver.element_layout(&array.ty)?;
        if at.terms.len() > 1 {
            return None;
        }
        if at.terms.len() == 1 && at.terms[0].scale != stride {
            return None;
        }
        let relative = at.offset - ManagedArrayType::VECTOR_OFFSET as i64;
        let mut whole = relative.div_euclid(stride);
        let mut remainder = relative.rem_euclid(stride);
        if remainder < 0 {
            whole -= 1;
            remainder += stride;
        }
        if remainder + width as i64 > stride {
            return None;
        }
        let index: Arc<SemanticExpression> = if at.terms.is_empty() {
            if whole < 0 {
                return None;
            }
            const_i32(whole as i32, evidence)
        } else {
            let term = &at.terms[0];
            if whole == 0 {
                term.index.clone()
            } else {
                binary_arc(
                    if whole > 0 { "+" } else { "-" },
                    term.index.clone(),
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: khymics_core::ir::ConstValue::I64(whole.abs()),
                            written_to_register: false,
                        },
                        ty: term.index.ty.clone(),
                        evidence: term.index.evidence.clone(),
                    }),
                    term.index.ty.clone(),
                    evidence,
                )
            }
        };
        let item = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: array.clone(),
                index,
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            ty: TypeConstraint::ManagedValue {
                ty: element.clone(),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        });
        self.fired.insert("container:element".to_string());
        Some((item, element, remainder))
    }

    pub fn segments(
        &mut self,
        at: &LinearAddress,
        width: i32,
        evidence: &EvidenceSet,
        allow_stub_class: bool,
    ) -> Option<Vec<(Arc<SemanticExpression>, TypeKey, i64, i64, i32, bool)>> {
        if at.terms.is_empty()
            && let Some(static_base) = &at.base
            && let Some(static_owner) = self.static_storage_owner(static_base)
        {
            self.fired.insert("container:static".to_string());
            return Some(vec![(
                static_base.clone(),
                static_owner,
                at.offset,
                0,
                width,
                true,
            )]);
        }
        if let Some((single, single_owner, single_start)) =
            self.container(at, width, evidence, allow_stub_class)
        {
            return Some(vec![(single, single_owner, single_start, 0, width, false)]);
        }
        if let Some(scalars) = self.scalar_element_segments(at, width, evidence) {
            return Some(
                scalars
                    .into_iter()
                    .map(|s| (s.0, s.1, s.2, s.3, s.4, false))
                    .collect(),
            );
        }
        let array = at.base.as_ref()?;
        if !ManagedArrayType::is_array(&array.ty) {
            return None;
        }
        let (_, stride) = self.resolver.element_layout(&array.ty)?;
        if stride <= 0 {
            return None;
        }
        let mut segments = Vec::new();
        let mut skip: i64 = 0;
        while skip < width as i64 {
            let mut here = at.clone();
            here.offset = at.offset.wrapping_add(skip);
            let within = (here.offset - ManagedArrayType::VECTOR_OFFSET as i64).rem_euclid(stride);
            let piece = (width as i64 - skip).min(stride - within) as i32;
            let (container, owner, start) = self.container(&here, piece, evidence, false)?;
            segments.push((container, owner, start, skip, piece, false));
            skip += piece as i64;
        }
        self.fired.insert("container:elements".to_string());
        Some(segments)
    }

    fn scalar_element_segments(
        &mut self,
        at: &LinearAddress,
        width: i32,
        evidence: &EvidenceSet,
    ) -> Option<Vec<(Arc<SemanticExpression>, TypeKey, i64, i64, i32)>> {
        let array = at.base.as_ref()?;
        if !ManagedArrayType::is_single_dimensional(&array.ty) {
            return None;
        }
        let element = ManagedArrayType::try_element(&array.ty)?;
        let refined = self.refine_element(&element);
        let stride = Self::scalar_bytes(&refined)?;
        if width <= stride || width % stride != 0 {
            return None;
        }
        if at.terms.len() > 1 {
            return None;
        }
        if at.terms.len() == 1 && at.terms[0].scale != stride as i64 {
            return None;
        }
        let bytes = at.offset - ManagedArrayType::VECTOR_OFFSET as i64;
        if (bytes < 0 && at.terms.is_empty()) || bytes % stride as i64 != 0 {
            return None;
        }
        let first = bytes / stride as i64;
        let mut segments = Vec::with_capacity((width / stride) as usize);
        for skip in (0..width).step_by(stride as usize) {
            let whole = first + (skip / stride) as i64;
            let index: Arc<SemanticExpression> = if at.terms.is_empty() {
                const_i32(whole as i32, evidence)
            } else if whole == 0 {
                at.terms[0].index.clone()
            } else {
                binary_arc(
                    if whole > 0 { "+" } else { "-" },
                    at.terms[0].index.clone(),
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: khymics_core::ir::ConstValue::I64(whole.abs()),
                            written_to_register: false,
                        },
                        ty: at.terms[0].index.ty.clone(),
                        evidence: at.terms[0].index.evidence.clone(),
                    }),
                    at.terms[0].index.ty.clone(),
                    evidence,
                )
            };
            segments.push((
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: array.clone(),
                        index,
                        second: None,
                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                    },
                    ty: element.clone(),
                    evidence: evidence.clone(),
                }),
                TypeKey::default(),
                0,
                skip as i64,
                stride,
            ));
        }
        self.fired.insert("container:scalar-elements".to_string());
        Some(segments)
    }

    fn refine_element(&self, element: &TypeConstraint) -> TypeConstraint {
        super::array_addressing::ArrayAddressing::refine_value_element(
            element,
            Some(self.lookup.as_ref()),
            Some(&self.context),
        )
    }

    pub(crate) fn scalar_bytes(element: &TypeConstraint) -> Option<i32> {
        match element {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if matches!(*width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(*width, 32 | 64) => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if matches!(*width, 8 | 16 | 32 | 64) => {
                    Some(width / 8)
                }
                _ => None,
            },
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            _ => None,
        }
    }

    pub fn is_scalar_container(&self, container: &SemanticExpression) -> bool {
        matches!(&container.kind, SemanticExpressionKind::ArrayElement { .. } if !matches!(container.ty, TypeConstraint::ManagedValue { .. }))
            && Self::scalar_bytes(&self.refine_element(&container.ty)).is_some()
    }

    pub fn leaves_of(
        &mut self,
        container: &Arc<SemanticExpression>,
        owner: &TypeKey,
        start: i64,
        width: i32,
        is_static: bool,
    ) -> Option<Vec<SliceLeaf>> {
        if is_static {
            let pieces = self.resolver.static_pieces_in_span(owner, start, width)?;
            if pieces.is_empty() {
                return None;
            }
            return Some(
                pieces
                    .into_iter()
                    .map(|piece| SliceLeaf {
                        ty: piece.path.last().unwrap().ty.clone(),
                        offset: piece.offset,
                        width: piece.width,
                        path: piece.path,
                    })
                    .collect(),
            );
        }
        if self.is_scalar_container(container) {
            if start == 0 && Self::scalar_bytes(&container.ty) == Some(width) {
                return Some(vec![SliceLeaf {
                    path: Vec::new(),
                    offset: 0,
                    width,
                    ty: container.ty.clone(),
                }]);
            }
            return None;
        }
        self.leaves(owner, start, width)
    }

    pub fn check_constant_padding(
        &mut self,
        values: &[Arc<SemanticExpression>],
        lane: i32,
        origin: i64,
        start: i64,
        segment_width: i32,
        leaves: &[SliceLeaf],
    ) -> bool {
        let mut covered = vec![false; segment_width.max(0) as usize];
        for leaf in leaves {
            let from = (leaf.offset - start).max(0) as usize;
            let to = ((leaf.offset + leaf.width as i64 - start) as i64)
                .min(segment_width as i64)
                .max(0) as usize;
            for slot in covered.iter_mut().skip(from).take(to.saturating_sub(from)) {
                *slot = true;
            }
        }
        if covered.iter().all(|c| *c) {
            return true;
        }
        for i in 0..segment_width {
            if covered[i as usize] {
                continue;
            }
            let rel = (start + i as i64) - origin;
            let lane_idx = (rel / lane as i64) as usize;
            let within = (rel % lane as i64) as usize;
            if lane_idx >= values.len() {
                return false;
            }
            let v = self.deref_local(&values[lane_idx]);
            if let Some(ro) = self.read_only_image(&v) {
                if within >= ro.len() || ro[within] != 0 {
                    return false;
                }
            } else if let Some((img, img_len)) = ValueImageDecoding::try_image(&v) {
                let effective_len = if matches!(v.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(img_len, 4 | 8)
                    && matches!(lane, 8 | 16)
                    && img_len <= lane
                {
                    lane
                } else {
                    img_len
                };
                if within >= effective_len as usize || (within < img.len() && img[within] != 0) {
                    return false;
                }
            } else {
                return false;
            }
        }
        true
    }

    pub fn leaves(&mut self, owner: &TypeKey, start: i64, width: i32) -> Option<Vec<SliceLeaf>> {
        let pieces = self.resolver.pieces_in_span(owner, start, width, 0)?;
        let mut leaves = Vec::with_capacity(pieces.len());
        for piece in pieces {
            if piece.width <= 0 {
                return None;
            }
            leaves.push(SliceLeaf {
                ty: piece.path.last().unwrap().ty.clone(),
                offset: piece.offset,
                width: piece.width,
                path: piece.path,
            });
        }
        Some(leaves)
    }

    pub fn within_lanes(
        &mut self,
        leaves: &[SliceLeaf],
        start: i64,
        lane: i32,
    ) -> Option<Vec<SliceLeaf>> {
        let mut result: Vec<SliceLeaf> = Vec::new();
        let mut pending: Vec<SliceLeaf> = leaves.iter().rev().cloned().collect();
        while let Some(leaf) = pending.pop() {
            if (leaf.offset - start) % lane as i64 + leaf.width as i64 <= lane as i64 {
                result.push(leaf);
                continue;
            }
            let inside = self.inside(&leaf)?;
            self.fired.insert("split".to_string());
            for item in inside.into_iter().rev() {
                pending.push(item);
            }
        }
        Some(result)
    }

    pub fn inside(&mut self, leaf: &SliceLeaf) -> Option<Vec<SliceLeaf>> {
        if leaf.path.len() > SLICE_MAX_NESTING as usize {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: inner, .. } = &leaf.ty else {
            return None;
        };
        if let Some(layout) = self
            .lookup
            .value_type_instance_fields(inner, Some(&self.context))
            && ValueImageDecoding::is_enum_layout(&layout)
        {
            return None;
        }
        let inside = self.leaves(inner, 0, leaf.width)?;
        if inside.is_empty() {
            return None;
        }
        Some(
            inside
                .into_iter()
                .map(|piece| {
                    let mut path = leaf.path.clone();
                    path.extend(piece.path.iter().cloned());
                    SliceLeaf {
                        offset: leaf.offset + piece.offset,
                        path,
                        width: piece.width,
                        ty: piece.ty,
                    }
                })
                .collect(),
        )
    }

    fn read_only_image(&self, value: &SemanticExpression) -> Option<Vec<u8>> {
        let memory = self.memory.as_ref()?;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.compound" | "load.unknown")
            || arguments.is_empty()
            || arguments.len() > 2
        {
            return None;
        }
        let page = AccessPathFacts::try_integer(&arguments[0])?;
        if arguments.len() == 2 && AccessPathFacts::try_integer(&arguments[1]).is_none() {
            return None;
        }
        let width = if *access_width > 0 {
            *access_width
        } else if name.as_ref() == "load.compound" {
            16
        } else {
            0
        };
        if !matches!(width, 4 | 8 | 16) {
            return None;
        }
        let displacement = if arguments.len() == 2 {
            AccessPathFacts::try_integer(&arguments[1]).unwrap_or(0)
        } else {
            0
        };
        let address = (page as u64).wrapping_add(displacement as u64);
        if !memory.is_read_only(address, width) {
            return None;
        }
        let bytes = memory.try_read(address, width)?;
        if bytes.len() < width as usize {
            return None;
        }
        Some(bytes[..width as usize].to_vec())
    }

    pub fn slice(
        &mut self,
        value_in: &Arc<SemanticExpression>,
        within_in: i64,
        leaf: &SliceLeaf,
        lane_width: i32,
        evidence: &EvidenceSet,
    ) -> Option<LaneSlice> {
        let mut value = value_in.clone();
        let mut within = within_in;
        // 按位拼装溯源。
        if let Some((bot_source, bot_within)) = BitPieces::locate(&value, within, leaf.width)
            && !matches!(&bot_source, Some(s) if Arc::ptr_eq(s, &value))
        {
            self.fired.insert("bits".to_string());
            match bot_source {
                None => {
                    let cleared = self.literal(leaf, &vec![0u8; leaf.width as usize], evidence)?;
                    return Some(LaneSlice {
                        value: cleared,
                        root: None,
                        path: None,
                    });
                }
                Some(source) => {
                    value = source;
                    within = bot_within;
                }
            }
        }
        // select 分布。
        let derefed = self.deref_local(&value);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &derefed.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
        {
            let condition_ok = SemanticExpressionWalk::all(Some(&Arc::new(arguments[0].clone())))
                .iter()
                .all(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Constant { .. }
                            | SemanticExpressionKind::Unary { .. }
                            | SemanticExpressionKind::Binary { .. }
                    ) && !matches!(node.ty, TypeConstraint::ManagedValue { .. })
                });
            if condition_ok {
                let taken = Arc::new(arguments[1].clone());
                let other = Arc::new(arguments[2].clone());
                let first = self.slice(&taken, within, leaf, lane_width, evidence);
                let second = self.slice(&other, within, leaf, lane_width, evidence);
                if let (Some(first), Some(second)) = (first, second) {
                    self.fired.insert("select".to_string());
                    let mut kind = derefed.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind
                    {
                        *a = Arc::from(vec![
                            arguments[0].clone(),
                            (*first.value).clone(),
                            (*second.value).clone(),
                        ]);
                    }
                    return Some(LaneSlice {
                        value: Arc::new(SemanticExpression {
                            kind,
                            ty: leaf.ty.clone(),
                            evidence: derefed.evidence.clone(),
                        }),
                        root: None,
                        path: None,
                    });
                }
                return None;
            }
        }

        for _depth in 0..5 {
            // arm64.ext
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && name.as_ref() == "arm64.ext"
                && arguments.len() == 3
                && let Some(ext_shift) = AccessPathFacts::try_integer(&arguments[2])
                && ext_shift > 0
                && ext_shift < lane_width as i64
            {
                self.fired.insert("ext".to_string());
                if within + leaf.width as i64 <= lane_width as i64 - ext_shift {
                    value = Arc::new(arguments[0].clone());
                    within += ext_shift;
                    continue;
                }
                if within >= lane_width as i64 - ext_shift {
                    value = Arc::new(arguments[1].clone());
                    within -= lane_width as i64 - ext_shift;
                    continue;
                }
                return None;
            }
            if AccessPathFolding::is_zero_value(&value)
                || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty())
            {
                self.fired.insert("zero".to_string());
                if let TypeConstraint::ManagedValue {
                    ty: zero_struct, ..
                } = &leaf.ty
                    && !(self
                        .lookup
                        .value_type_instance_fields(zero_struct, Some(&self.context))
                        .is_some_and(|layout| ValueImageDecoding::is_enum_layout(&layout)))
                {
                    return Some(LaneSlice {
                        value: AccessPathFolding::typed_zero(
                            &leaf.ty,
                            evidence.clone(),
                            Some(&self.resolver),
                        ),
                        root: None,
                        path: None,
                    });
                }
                let cleared = self.literal(leaf, &vec![0u8; leaf.width as usize], evidence)?;
                return Some(LaneSlice {
                    value: cleared,
                    root: None,
                    path: None,
                });
            }
            if let Some(rodata) = self.read_only_image(&value) {
                self.fired.insert("constant".to_string());
                if within + leaf.width as i64 <= rodata.len() as i64 {
                    let lit = self.literal(
                        leaf,
                        &rodata[within as usize..(within + leaf.width as i64) as usize],
                        evidence,
                    )?;
                    return Some(LaneSlice {
                        value: lit,
                        root: None,
                        path: None,
                    });
                }
                return None;
            }
            if self.memory.is_none()
                && let Some(shifted) = self.shift_rodata_load(&value, within, leaf, evidence)
            {
                self.fired.insert("rodata-shift".to_string());
                return Some(LaneSlice {
                    value: shifted,
                    root: None,
                    path: None,
                });
            }
            if let Some((image, image_bytes)) = ValueImageDecoding::try_image(&value) {
                let effective = if matches!(value.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(image_bytes, 4 | 8)
                    && matches!(lane_width, 8 | 16)
                    && image_bytes <= lane_width
                {
                    lane_width
                } else {
                    image_bytes
                };
                if within + leaf.width as i64 <= effective as i64 {
                    let slice_bytes: Vec<u8> = if within + leaf.width as i64 <= image.len() as i64 {
                        image[within as usize..(within + leaf.width as i64) as usize].to_vec()
                    } else {
                        let mut padded = vec![0u8; effective as usize];
                        let copy_len = image.len().min(effective as usize);
                        padded[..copy_len].copy_from_slice(&image[..copy_len]);
                        padded[within as usize..(within + leaf.width as i64) as usize].to_vec()
                    };
                    self.fired.insert("constant".to_string());
                    let lit = self.literal(leaf, &slice_bytes, evidence)?;
                    return Some(LaneSlice {
                        value: lit,
                        root: None,
                        path: None,
                    });
                }
                return None;
            }
            if let SemanticExpressionKind::Field {
                is_static: true,
                key,
                ..
            } = &value.kind
                && let Some((static_width, static_offset)) =
                    super::wide_access_evidence::WideAccessEvidence::read(&value.evidence)
                && within + leaf.width as i64 <= static_width as i64
                && let Some(static_piece) = self.slice_static_source(
                    &key.declaring_type,
                    static_offset + within,
                    leaf,
                    evidence,
                )
            {
                self.fired.insert("static-wide".to_string());
                return Some(static_piece);
            }
            if let Some(piece) = self.slice_incoming_stack(&value, within, leaf, evidence) {
                self.fired.insert("incoming-stack".to_string());
                return Some(piece);
            }
            if let TypeConstraint::ManagedValue { ty: value_type, .. } = &value.ty
                && !matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat" | "arm64.ext"))
                && self
                    .resolver
                    .value_size(value_type)
                    .is_some_and(|size| within + leaf.width as i64 <= size as i64)
            {
                self.fired.insert("value".to_string());
                let value_type = value_type.clone();
                return self
                    .sub_path(&value_type, within, leaf)
                    .map(|path| LaneSlice {
                        value: AccessPathFolding::chain(&value, &path, evidence),
                        root: Some(value.clone()),
                        path: Some(path),
                    });
            }
            if let SemanticExpressionKind::Local { id: wide_id, .. } = &value.kind
                && let Some(defined) = (self.definition)(*wide_id)
                && matches!(&defined.kind, SemanticExpressionKind::Field { is_static: false, .. } if super::wide_access_evidence::WideAccessEvidence::read(&defined.evidence).is_some_and(|(w, _)| within + leaf.width as i64 <= w as i64))
                && let Some((wide_source, wide_owner, wide_start)) = self.wide_field_read(&value)
            {
                self.fired.insert("wide-value".to_string());
                return self
                    .sub_path(&wide_owner, wide_start + within, leaf)
                    .map(|path| {
                        let read = AccessPathFolding::chain(&wide_source, &path, evidence);
                        LaneSlice {
                            value: self.snapshot(&value, read, &leaf.ty, evidence),
                            root: None,
                            path: None,
                        }
                    });
            }
            // 比 lane 窄的字段读 / 内联 getter。
            let field_tail: Option<(Arc<SemanticExpression>, String)> = match &value.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(r),
                    key,
                    ..
                } => Some((r.clone(), key.name.to_string())),
                SemanticExpressionKind::Call {
                    inlined_accessor,
                    inlined_field: Some(_gf),
                    receiver: Some(r),
                    arguments,
                    method: Some(getter),
                    ..
                } if *inlined_accessor == khymics_core::ir::InlinedAccessorKind::Getter
                    && arguments.is_empty() =>
                {
                    self.backing_field_name(&r.ty, getter)
                        .map(|name| (r.clone(), name))
                }
                _ => None,
            };
            if let Some((receiver0, field_name)) = field_tail
                && (within == 0
                    || super::wide_access_evidence::WideAccessEvidence::read(&value.evidence)
                        .is_some_and(|(w, _)| within + leaf.width as i64 <= w as i64))
                && let Some(source_owner) = self.owner_of(&receiver0.ty)
            {
                let field_start =
                    match super::wide_access_evidence::WideAccessEvidence::read(&value.evidence) {
                        Some((_, off)) if off >= 0 => Some(off),
                        _ => self.offset_of(&source_owner, &field_name),
                    };
                if let Some(field_start) = field_start {
                    self.fired.insert("field-tail".to_string());
                    let mut cur_receiver = receiver0.clone();
                    let mut cur_owner = source_owner.clone();
                    let mut cur_start = field_start + within;
                    let mut outcome: Option<LaneSlice> = None;
                    let mut failed = false;
                    for _climb in 0..6 {
                        if let Some(path) = self.sub_path(&cur_owner, cur_start, leaf) {
                            outcome = Some(LaneSlice {
                                value: AccessPathFolding::chain(&cur_receiver, &path, evidence),
                                root: Some(cur_receiver.clone()),
                                path: Some(path),
                            });
                            break;
                        }
                        if let SemanticExpressionKind::Field {
                            is_static: false,
                            receiver: Some(parent_receiver),
                            key: parent_key,
                            ..
                        } = &cur_receiver.kind
                            && matches!(cur_receiver.ty, TypeConstraint::ManagedValue { .. })
                            && let Some(parent_owner) = self.owner_of(&parent_receiver.ty)
                            && let Some(parent_offset) =
                                self.offset_of(&parent_owner, &parent_key.name)
                        {
                            cur_start += parent_offset;
                            cur_receiver = parent_receiver.clone();
                            cur_owner = parent_owner;
                        } else {
                            failed = true;
                            break;
                        }
                    }
                    if outcome.is_some() {
                        return outcome;
                    }
                    if failed {
                        return None;
                    }
                }
            }
            // 内联宽内存读。
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &value.kind
                && matches!(name.as_ref(), "load.compound" | "load.unknown")
                && !arguments.is_empty()
                && arguments.len() <= 2
                && (*access_width == 0 || within + leaf.width as i64 <= *access_width as i64)
                && (arguments.len() == 1 || AccessPathFacts::try_integer(&arguments[1]).is_some())
            {
                let load_disp = if arguments.len() == 2 {
                    AccessPathFacts::try_integer(&arguments[1]).unwrap_or(0)
                } else {
                    0
                };
                let load_base = Arc::new(arguments[0].clone());
                let resolved_base = self.deref_local(&load_base);
                if let Some(load_owner) = self.owner_of(&resolved_base.ty)
                    && let Some(path) = self.sub_path(&load_owner, load_disp + within, leaf)
                {
                    self.fired.insert("memory-inline".to_string());
                    return Some(LaneSlice {
                        value: AccessPathFolding::chain(&resolved_base, &path, evidence),
                        root: Some(resolved_base),
                        path: Some(path),
                    });
                }
                if name.as_ref() == "load.compound"
                    && (if *access_width > 0 {
                        within + leaf.width as i64 <= *access_width as i64
                    } else {
                        within + leaf.width as i64 <= 16
                    })
                    && self.inside(leaf).is_none()
                {
                    self.fired.insert("memory-shift".to_string());
                    let disp_ty = if arguments.len() == 2 {
                        arguments[1].ty.clone()
                    } else {
                        int_ty(64, Signedness::Signed, evidence)
                    };
                    let shifted = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("load.unknown"),
                            arguments: Arc::from(vec![
                                arguments[0].clone(),
                                SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: khymics_core::ir::ConstValue::I64(
                                            load_disp.wrapping_add(within),
                                        ),
                                        written_to_register: false,
                                    },
                                    ty: disp_ty,
                                    evidence: evidence.clone(),
                                },
                            ]),
                            access: None,
                            is_slot_address: false,
                            access_width: leaf.width,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        ty: leaf.ty.clone(),
                        evidence: evidence.clone(),
                    });
                    return Some(LaneSlice {
                        value: shifted,
                        root: None,
                        path: None,
                    });
                }
            }
            // 8B pair constructor before scalar.
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && AccessPathFacts::try_integer(&arguments[1]) == Some(0)
                && lane_width == 8
                && leaf.width == 4
                && matches!(within, 0 | 4)
            {
                let pair_expr = Arc::new(arguments[0].clone());
                let derefed = self.deref_local(&pair_expr);
                if let SemanticExpressionKind::NewObject {
                    arguments: pair_args,
                    members,
                    ..
                } = &derefed.kind
                    && pair_args.len() == 2
                    && members.is_empty()
                {
                    let part = Arc::new(pair_args[(within / 4) as usize].clone());
                    if self.resolver_slot_width(&part.ty) == Some(4)
                        && Self::interchangeable(&part.ty, &leaf.ty)
                    {
                        self.fired.insert("pair-ctor".to_string());
                        return Some(LaneSlice {
                            value: AccessPathFolding::retarget(&part, &leaf.ty),
                            root: None,
                            path: None,
                        });
                    }
                }
            }
            if within == 0
                && !matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat" | "arm64.ext"))
                && self.resolver_slot_width(&value.ty) == Some(leaf.width)
                && Self::interchangeable(&value.ty, &leaf.ty)
            {
                self.fired.insert("scalar".to_string());
                return Some(LaneSlice {
                    value: AccessPathFolding::retarget(&value, &leaf.ty),
                    root: None,
                    path: None,
                });
            }
            if let Some(lane_value) = self.vector_lane(&value, within, leaf, lane_width, evidence) {
                self.fired.insert("vector-lane".to_string());
                return Some(LaneSlice {
                    value: lane_value,
                    root: None,
                    path: None,
                });
            }
            let derefed_or = self.deref_local(&value);
            if matches!(&derefed_or.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "|")
                && let SemanticExpressionKind::Binary { .. } = &derefed_or.kind
                && let Some(packed_piece) =
                    self.try_slice_bit_packed_or(&derefed_or, within, leaf, evidence)
            {
                self.fired.insert("bit-or".to_string());
                return Some(LaneSlice {
                    value: packed_piece,
                    root: None,
                    path: None,
                });
            }
            // load.compound_part(pair) branches.
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let Some(pair_idx) =
                    AccessPathFacts::try_integer(&arguments[1]).filter(|i| *i >= 0)
            {
                let pair_inner = Arc::new(arguments[0].clone());
                let deref_pair = self.deref_local(&pair_inner);
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name: pn,
                    arguments: pa,
                    ..
                } = &deref_pair.kind
                    && pn.as_ref() == "load.compound"
                    && pa.len() >= 2
                    && let Some(pair_at) = AccessPathFacts::try_integer(&pa[1])
                {
                    let pair_holder = Arc::new(pa[0].clone());
                    if let Some(pair_owner) = self.owner_of(&pair_holder.ty)
                        && let Some(pair_path) = self.sub_path(
                            &pair_owner,
                            pair_at + pair_idx * lane_width as i64 + within,
                            leaf,
                        )
                    {
                        self.fired.insert("pair-load".to_string());
                        return Some(LaneSlice {
                            value: AccessPathFolding::chain(&pair_holder, &pair_path, evidence),
                            root: Some(pair_holder),
                            path: Some(pair_path),
                        });
                    }
                }
                if matches!(value.ty, TypeConstraint::Integer { width: 64, .. })
                    && matches!(pair_idx, 0 | 1)
                    && !matches!(
                        deref_pair.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { .. }
                    )
                    && let TypeConstraint::ManagedValue { ty: gpr_owner, .. } = &deref_pair.ty
                {
                    let gpr_owner = gpr_owner.clone();
                    if let Some(gpr_size) = self.resolver.value_size(&gpr_owner).filter(|s| *s > 0)
                        && pair_idx * 8 + within + leaf.width as i64 <= gpr_size as i64
                    {
                        self.fired.insert("gpr-lane".to_string());
                        value = deref_pair;
                        within += pair_idx * 8;
                        continue;
                    }
                }
            }
            // wide lane read (ldp high part).
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &value.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
                && let Some(part_index) =
                    AccessPathFacts::try_integer(&arguments[1]).filter(|i| *i > 0)
            {
                let step = if *access_width > 0 {
                    *access_width
                } else {
                    self.resolver_slot_width(&value.ty).unwrap_or(0)
                };
                let wide_local = Arc::new(arguments[0].clone());
                if step > 0
                    && let Some((wide_source, wide_owner, wide_start)) =
                        self.wide_field_read(&wide_local)
                {
                    self.fired.insert("wide-lane".to_string());
                    return self
                        .sub_path(
                            &wide_owner,
                            wide_start + part_index * step as i64 + within,
                            leaf,
                        )
                        .map(|path| LaneSlice {
                            value: self.snapshot(
                                &wide_local,
                                AccessPathFolding::chain(&wide_source, &path, evidence),
                                &leaf.ty,
                                evidence,
                            ),
                            root: None,
                            path: None,
                        });
                }
            }
            // value lane read.
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &value.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let TypeConstraint::ManagedValue { ty: lane_owner, .. } = &arguments[0].ty
                && let Some(lane_idx) =
                    AccessPathFacts::try_integer(&arguments[1]).filter(|i| *i >= 0)
            {
                let lane_owner = lane_owner.clone();
                if let Some(owner_size) = self.resolver.value_size(&lane_owner) {
                    let width_step = if *access_width > 0 { *access_width } else { 4 };
                    let lane_start = if lane_idx * width_step as i64 + within + leaf.width as i64
                        <= owner_size as i64
                    {
                        lane_idx * width_step as i64
                    } else if lane_idx >= 2
                        && lane_idx * 4 + within + leaf.width as i64 <= owner_size as i64
                    {
                        lane_idx * 4
                    } else {
                        -1
                    };
                    if lane_start >= 0 {
                        self.fired.insert("value-lane".to_string());
                        value = Arc::new(arguments[0].clone());
                        within += lane_start;
                        continue;
                    }
                }
            }
            // register_lane pair.
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && name.as_ref() == "load.register_lane"
                && arguments.len() == 2
                && let TypeConstraint::ManagedValue { ty: pair_type, .. } = &arguments[0].ty
                && let Some(lane_index) =
                    AccessPathFacts::try_integer(&arguments[1]).filter(|i| *i > 0 && *i < 2)
            {
                let pair_type = pair_type.clone();
                if self
                    .resolver
                    .value_size(&pair_type)
                    .is_some_and(|s| s > 8 && s <= 16)
                {
                    self.fired.insert("pair".to_string());
                    value = Arc::new(arguments[0].clone());
                    within += lane_index * 8;
                    continue;
                }
            }
            // memory source (same-block wide read).
            if let SemanticExpressionKind::Local { .. } = &value.kind
                && let Some((memory_src, memory_owner, memory_start)) = self.memory_source(&value)
            {
                self.fired.insert("memory".to_string());
                return self
                    .sub_path(&memory_owner, memory_start + within, leaf)
                    .map(|path| LaneSlice {
                        value: AccessPathFolding::chain(&memory_src, &path, evidence),
                        root: Some(memory_src),
                        path: Some(path),
                    });
            }
            // local lane/ext peeks.
            let mut advanced = false;
            if let SemanticExpressionKind::Local { id: lane_id, .. } = &value.kind
                && let Some(defined) = (self.definition)(*lane_id)
            {
                if matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane") && arguments.len() == 2 && matches!(&arguments[0].ty, TypeConstraint::ManagedValue { .. }))
                    && self.position.is_some()
                    && self
                        .position
                        .as_ref()
                        .unwrap()
                        .facts
                        .assign_count(match &defined.kind {
                            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                                match &arguments[0].kind {
                                    SemanticExpressionKind::Local { id, .. } => *id,
                                    _ => -1,
                                }
                            }
                            _ => -1,
                        })
                        == 1
                {
                    self.fired.insert("local-lane".to_string());
                    value = defined;
                    advanced = true;
                } else if matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.ext")
                {
                    self.fired.insert("local-ext".to_string());
                    value = defined;
                    advanced = true;
                } else if let Some(piece) =
                    self.slice_incoming_stack(&defined, within, leaf, evidence)
                {
                    self.fired.insert("incoming-stack".to_string());
                    return Some(piece);
                } else if matches!(&defined.kind, SemanticExpressionKind::Field { is_static: true, .. } if super::wide_access_evidence::WideAccessEvidence::read(&defined.evidence).is_some_and(|(w, _)| within + leaf.width as i64 <= w as i64))
                    && let SemanticExpressionKind::Field {
                        key: static_key, ..
                    } = &defined.kind
                    && let Some((s_read_w, s_read_off)) =
                        super::wide_access_evidence::WideAccessEvidence::read(&defined.evidence)
                    && let Some(static_piece) = self.slice_static_source(
                        &static_key.declaring_type,
                        s_read_off + within,
                        leaf,
                        evidence,
                    )
                {
                    let _ = s_read_w;
                    self.fired.insert("static-wide".to_string());
                    return Some(LaneSlice {
                        value: self.snapshot(
                            &value,
                            static_piece.value.clone(),
                            &leaf.ty,
                            evidence,
                        ),
                        root: None,
                        path: None,
                    });
                }
            }
            if advanced {
                continue;
            }
            // local-constant peek-through (final loop iteration consumes defined and continues).
            if let SemanticExpressionKind::Local { id: local_id, .. } = &value.kind
                && let Some(defined) = (self.definition)(*local_id)
            {
                let defined_kind_ok = matches!(
                    defined.kind,
                    SemanticExpressionKind::Constant { .. }
                ) || matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "insert.compound_part" | "arm64.lane_splat" | "load.compound" | "load.unknown"));
                let insert_blocked = matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat"))
                    && ValueImageDecoding::try_image(&defined).is_none()
                    && !Self::is_stable_insert_chain(
                        &defined,
                        self.position.as_ref().map(|p| p.facts.as_ref()),
                    );
                let load_blocked = matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound" | "load.unknown"))
                    && self.read_only_image(&defined).is_none()
                    && (self.memory.is_some()
                        || self
                            .shift_rodata_load(&defined, within, leaf, evidence)
                            .is_none());
                if !defined_kind_ok || insert_blocked || load_blocked {
                    return None;
                }
                self.fired.insert("local-constant".to_string());
                value = defined;
                continue;
            }
            return None;
        }
        None
    }

    fn shift_rodata_load(
        &mut self,
        value: &Arc<SemanticExpression>,
        within: i64,
        leaf: &SliceLeaf,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.compound" | "load.unknown")
            || arguments.is_empty()
            || arguments.len() > 2
        {
            return None;
        }
        let page = AccessPathFacts::try_integer(&arguments[0])?;
        if arguments.len() == 2 && AccessPathFacts::try_integer(&arguments[1]).is_none() {
            return None;
        }
        if self.inside(leaf).is_some() {
            return None;
        }
        let lane_type = match &leaf.ty {
            TypeConstraint::Float { width: 32 | 64, .. } => leaf.ty.clone(),
            TypeConstraint::Integer { width: 1, .. } => int_ty(8, Signedness::Unsigned, evidence),
            TypeConstraint::Integer {
                width: 8 | 16 | 32 | 64,
                ..
            } => leaf.ty.clone(),
            TypeConstraint::Enum { .. } | TypeConstraint::ManagedValue { .. } => {
                int_ty(leaf.width * 8, Signedness::Signed, evidence)
            }
            _ => TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
        };
        let make_load = |args: Vec<SemanticExpression>| {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("load.unknown"),
                    arguments: Arc::from(args),
                    access: None,
                    is_slot_address: false,
                    access_width: leaf.width,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                    argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: lane_type.clone(),
                evidence: evidence.clone(),
            })
        };
        if arguments.len() == 2 {
            let disp = AccessPathFacts::try_integer(&arguments[1]).unwrap_or(0);
            return Some(make_load(vec![
                arguments[0].clone(),
                SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: khymics_core::ir::ConstValue::I64(disp.wrapping_add(within)),
                        written_to_register: false,
                    },
                    ty: arguments[1].ty.clone(),
                    evidence: evidence.clone(),
                },
            ]));
        }
        Some(make_load(vec![SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::I64(
                    (page as u64).wrapping_add(within as u64) as i64
                ),
                written_to_register: false,
            },
            ty: arguments[0].ty.clone(),
            evidence: evidence.clone(),
        }]))
    }

    fn slice_static_source(
        &self,
        owner: &TypeKey,
        at: i64,
        leaf: &SliceLeaf,
        evidence: &EvidenceSet,
    ) -> Option<LaneSlice> {
        let statics = self.resolver.static_lookup.as_ref()?;
        if let Some(direct) = statics.find_static_field_ctx(owner, at, Some(&self.context)) {
            let field_expr = field_arc(direct.key.clone(), None, true, direct.ty.clone(), evidence);
            if self.resolver.slot_width(&direct.ty) == Some(leaf.width)
                && Self::interchangeable(&direct.ty, &leaf.ty)
            {
                return Some(LaneSlice {
                    value: AccessPathFolding::retarget(&field_expr, &leaf.ty),
                    root: None,
                    path: None,
                });
            }
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &direct.ty
                && let Some(path) = self.sub_path(nested, 0, leaf)
            {
                return Some(LaneSlice {
                    value: AccessPathFolding::chain(&field_expr, &path, evidence),
                    root: Some(field_expr),
                    path: Some(path),
                });
            }
            return None;
        }
        let static_fields = statics.complete_static_fields(owner)?;
        if static_fields.is_empty() {
            return None;
        }
        for entry in static_fields.iter() {
            if entry.offset as i64 <= at
                && let TypeConstraint::ManagedValue { ty: enclosing, .. } = &entry.ty
                && self
                    .resolver
                    .value_size(enclosing)
                    .is_some_and(|size| at < entry.offset as i64 + size as i64)
            {
                let enclosing_field =
                    field_arc(entry.key.clone(), None, true, entry.ty.clone(), evidence);
                return self
                    .sub_path(enclosing, at - entry.offset as i64, leaf)
                    .map(|path| LaneSlice {
                        value: AccessPathFolding::chain(&enclosing_field, &path, evidence),
                        root: Some(enclosing_field),
                        path: Some(path),
                    });
            }
        }
        None
    }

    /// C# `SliceIncomingStack`（AccessPathFolding.Slice.cs:2234-2278）。
    fn slice_incoming_stack(
        &self,
        stack_load: &Arc<SemanticExpression>,
        within: i64,
        leaf: &SliceLeaf,
        evidence: &EvidenceSet,
    ) -> Option<LaneSlice> {
        let empty_defs: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let defs: &IndexMap<i32, Arc<SemanticExpression>> = match &self.position {
            Some(pos) => pos.facts.single_definitions(),
            None => &empty_defs,
        };
        let entry_offset =
            super::incoming_stack_argument::IncomingStackArgumentFolding::try_incoming_load_offset(
                stack_load, defs,
            )?;
        if entry_offset < 0 {
            return None;
        }
        let stack = self.incoming_stack.as_ref()?;
        let at = entry_offset + within;
        if let (Some(direct_param), Some(direct_held)) = (stack.slots.get(&at), stack.held.get(&at))
        {
            if *direct_held == leaf.width && Self::interchangeable(&direct_param.ty, &leaf.ty) {
                return Some(LaneSlice {
                    value: AccessPathFolding::retarget(direct_param, &leaf.ty),
                    root: None,
                    path: None,
                });
            }
            if let TypeConstraint::ManagedValue {
                ty: param_struct, ..
            } = &direct_param.ty
                && let Some(path) = self.sub_path(param_struct, 0, leaf)
            {
                return Some(LaneSlice {
                    value: AccessPathFolding::chain(direct_param, &path, evidence),
                    root: Some(direct_param.clone()),
                    path: Some(path),
                });
            }
            return None;
        }

        for (slot_offset, param) in &stack.slots {
            if *slot_offset <= at
                && stack
                    .held
                    .get(slot_offset)
                    .is_some_and(|held_bytes| at < slot_offset + i64::from(*held_bytes))
                && let TypeConstraint::ManagedValue {
                    ty: enclosing_param,
                    ..
                } = &param.ty
                && let Some(path) = self.sub_path(enclosing_param, at - *slot_offset, leaf)
            {
                return Some(LaneSlice {
                    value: AccessPathFolding::chain(param, &path, evidence),
                    root: Some(param.clone()),
                    path: Some(path),
                });
            }
        }
        None
    }

    fn is_stable_insert_chain(
        expression: &Arc<SemanticExpression>,
        facts: Option<&AccessPathFacts>,
    ) -> bool {
        let Some(facts) = facts else {
            return false;
        };
        fn is_stable_leaf(leaf: &Arc<SemanticExpression>, facts: &AccessPathFacts) -> bool {
            matches!(leaf.kind, SemanticExpressionKind::Constant { .. })
                || matches!(&leaf.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty())
                || matches!(
                    leaf.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) && facts.is_stable(leaf)
        }
        let mut current = expression.clone();
        for _ in 0..32 {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && name.as_ref() == "insert.compound_part"
                && arguments.len() == 3
                && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
            {
                if !is_stable_leaf(&Arc::new(arguments[2].clone()), facts) {
                    return false;
                }
                current = Arc::new(arguments[0].clone());
                continue;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && name.as_ref() == "arm64.lane_splat"
                && arguments.len() == 1
            {
                return is_stable_leaf(&Arc::new(arguments[0].clone()), facts);
            }
            return is_stable_leaf(&current, facts);
        }
        false
    }

    fn try_slice_bit_packed_or(
        &mut self,
        packed: &Arc<SemanticExpression>,
        within: i64,
        leaf: &SliceLeaf,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(leaf.width, 1 | 2 | 4 | 8) {
            return None;
        }
        let mut terms: Vec<(i64, i32, Arc<SemanticExpression>)> = Vec::new();
        if !self.collect_or_terms(packed, &mut terms) || terms.len() < 2 {
            return None;
        }
        let leaf_start = within;
        let leaf_end = within + leaf.width as i64;
        let mut chosen: Option<(i64, i32, Arc<SemanticExpression>)> = None;
        for term in &terms {
            let term_end = term.0 + term.1 as i64;
            if term_end <= leaf_start || term.0 >= leaf_end {
                continue;
            }
            if chosen.is_some() {
                return None;
            }
            if term.0 > leaf_start || term_end < leaf_end {
                return None;
            }
            chosen = Some(term.clone());
        }
        let (start_byte, _max_bytes, expr) = chosen?;
        let rel = leaf_start - start_byte;
        let unwrapped = self.unwrap_bit_packed_term(&expr, leaf.width);
        if rel == 0
            && matches!(unwrapped.ty, TypeConstraint::Float { .. })
            && matches!(leaf.ty, TypeConstraint::Float { .. })
            && self.resolver_slot_width(&unwrapped.ty) == Some(leaf.width)
        {
            return Some(AccessPathFolding::retarget(&unwrapped, &leaf.ty));
        }
        if rel == 0
            && self.resolver_slot_width(&unwrapped.ty) == Some(leaf.width)
            && Self::interchangeable(&unwrapped.ty, &leaf.ty)
        {
            return Some(AccessPathFolding::retarget(&unwrapped, &leaf.ty));
        }
        if let TypeConstraint::ManagedValue { ty: mv_type, .. } = &unwrapped.ty
            && self
                .resolver
                .value_size(mv_type)
                .is_some_and(|size| rel + leaf.width as i64 <= size as i64)
            && let Some(mv_path) = self.sub_path(mv_type, rel, leaf)
        {
            return Some(self.component(&unwrapped, &mv_path, evidence));
        }
        None
    }

    fn collect_or_terms(
        &self,
        expr: &Arc<SemanticExpression>,
        terms: &mut Vec<(i64, i32, Arc<SemanticExpression>)>,
    ) -> bool {
        if terms.len() > 8 {
            return false;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expr.kind
            && operator.as_ref() == "|"
        {
            return self.collect_or_terms(left, terms) && self.collect_or_terms(right, terms);
        }
        let mut shift_bytes: i64 = 0;
        let mut payload = expr.clone();
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expr.kind
            && operator.as_ref() == "<<"
            && let Some(shift_bits) = AccessPathFacts::try_integer(right)
            && shift_bits > 0
            && shift_bits < 64
            && shift_bits % 8 == 0
        {
            shift_bytes = shift_bits / 8;
            payload = left.clone();
        }
        let mut width = self.packed_term_byte_width(&payload);
        if width <= 0 || shift_bytes + width as i64 > 8 {
            if shift_bytes > 0 && width <= 0 {
                width = (8 - shift_bytes) as i32;
            } else {
                return false;
            }
        }
        terms.push((shift_bytes, width, payload));
        true
    }

    fn packed_term_byte_width(&self, expr: &Arc<SemanticExpression>) -> i32 {
        fn mask_byte_width(mask: i64) -> i32 {
            match mask as u64 {
                0xFF => 1,
                0xFFFF => 2,
                0xFFFF_FFFF => 4,
                _ => 0,
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expr.kind
            && operator.as_ref() == "&"
        {
            if let Some(r_mask) = AccessPathFacts::try_integer(right)
                && mask_byte_width(r_mask) > 0
            {
                return mask_byte_width(r_mask);
            }
            if let Some(l_mask) = AccessPathFacts::try_integer(left)
                && mask_byte_width(l_mask) > 0
            {
                return mask_byte_width(l_mask);
            }
        }
        if matches!(&expr.kind, SemanticExpressionKind::Call { display_name, arguments, .. } if matches!(display_name.as_ref(), "SingleToInt32Bits" | "SingleToUInt32Bits") && arguments.len() == 1)
        {
            return 4;
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind
            && matches!(
                operator.as_ref(),
                "zero_extend"
                    | "sign_extend"
                    | "cast"
                    | "truncate"
                    | "uint_convert"
                    | "int_convert"
            )
        {
            let inner_w = self.packed_term_byte_width(operand);
            if inner_w > 0 {
                return inner_w;
            }
        }
        // C# `(lookup as IAbiLayoutClassifier)?.Classify(...)`：Rust 下 lookup 本身即
        // AbiLayoutClassifier 超 trait 实现，可直接 classify。
        if let TypeConstraint::ManagedValue { ty: hfa, .. } = &expr.ty
            && self
                .lookup
                .classify(&expr.ty)
                .is_homogeneous_floating_aggregate()
            && self
                .lookup
                .find_instance_field(hfa, 0, Some(&self.context))
                .is_some_and(|b| matches!(b.ty, TypeConstraint::Float { width: 32, .. }))
        {
            return 4;
        }
        if let TypeConstraint::ManagedValue { ty: mv, .. } = &expr.ty
            && self
                .resolver
                .value_size(mv)
                .is_some_and(|s| s > 0 && s <= 8)
        {
            return self.resolver.value_size(mv).unwrap();
        }
        self.resolver.slot_width(&expr.ty).unwrap_or(0)
    }

    fn unwrap_bit_packed_term(
        &self,
        expr_in: &Arc<SemanticExpression>,
        target_width: i32,
    ) -> Arc<SemanticExpression> {
        let mut expr = expr_in.clone();
        for _ in 0..6 {
            let derefed = self.deref_local(&expr);
            if !Arc::ptr_eq(&derefed, &expr)
                && (matches!(&derefed.kind, SemanticExpressionKind::Call { display_name, arguments, .. } if matches!(display_name.as_ref(), "SingleToInt32Bits" | "SingleToUInt32Bits" | "DoubleToInt64Bits" | "DoubleToUInt64Bits") && arguments.len() == 1)
                    || matches!(&derefed.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "&")
                    || matches!(&derefed.kind, SemanticExpressionKind::Unary { operator, .. } if matches!(operator.as_ref(), "zero_extend" | "cast" | "uint_convert")))
            {
                expr = derefed;
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expr.kind
                && operator.as_ref() == "&"
            {
                let (mask, mask_is_right) = match AccessPathFacts::try_integer(right) {
                    Some(m) => (m, true),
                    None => (AccessPathFacts::try_integer(left).unwrap_or(0), false),
                };
                let expected_mask = match target_width {
                    1 => 0xFF,
                    2 => 0xFFFF,
                    4 => 0xFFFF_FFFF,
                    _ => 0,
                };
                if expected_mask != 0 && mask == expected_mask {
                    expr = if mask_is_right {
                        left.clone()
                    } else {
                        right.clone()
                    };
                    continue;
                }
            }
            if let SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } = &expr.kind
                && matches!(
                    display_name.as_ref(),
                    "SingleToInt32Bits" | "SingleToUInt32Bits"
                )
                && target_width == 4
                && arguments.len() == 1
            {
                return Arc::new(arguments[0].clone());
            }
            if let SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } = &expr.kind
                && matches!(
                    display_name.as_ref(),
                    "DoubleToInt64Bits" | "DoubleToUInt64Bits"
                )
                && target_width == 8
                && arguments.len() == 1
            {
                return Arc::new(arguments[0].clone());
            }
            if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind
                && matches!(operator.as_ref(), "zero_extend" | "cast" | "uint_convert")
            {
                expr = operand.clone();
                continue;
            }
            break;
        }
        expr
    }

    fn vector_lane(
        &mut self,
        value_in: &Arc<SemanticExpression>,
        within_in: i64,
        leaf: &SliceLeaf,
        lane_width: i32,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let is_insert_chain = matches!(&value_in.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part");
        if !matches!(leaf.width, 1 | 2 | 4 | 8)
            || (!matches!(
                leaf.ty,
                TypeConstraint::Float { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
            ) && !(is_insert_chain && matches!(leaf.ty, TypeConstraint::ManagedValue { .. })))
        {
            return None;
        }
        let mut current = value_in.clone();
        let mut within = within_in;
        let mut stripped_inserts = false;
        for _depth in 0..32 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &current.kind
            else {
                break;
            };
            if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                break;
            }
            let Some(at) = AccessPathFacts::try_integer(&arguments[1]) else {
                break;
            };
            stripped_inserts = true;
            let inserted = Arc::new(arguments[2].clone());
            let width = if *access_width > 0 {
                *access_width
            } else if matches!(&inserted.kind, SemanticExpressionKind::RuntimeIntrinsic { access_width: aw, .. } if *aw > 0)
            {
                match &inserted.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        access_width: aw, ..
                    } => *aw,
                    _ => unreachable!(),
                }
            } else if matches!(&inserted.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, .. } if n.as_ref() == "load.compound_part")
            {
                0
            } else {
                self.resolver_slot_width(&inserted.ty).unwrap_or(0)
            };
            if !matches!(width, 4 | 8) {
                return None;
            }
            let begin = at * width as i64;
            if within + leaf.width as i64 <= begin || within >= begin + width as i64 {
                current = Arc::new(arguments[0].clone());
                continue;
            }
            if within < begin || within + leaf.width as i64 > begin + width as i64 {
                return None;
            }
            if width == 4 {
                if within != begin {
                    return None;
                }
                if leaf.width == 4 {
                    if matches!(&inserted.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, .. } if n.as_ref() == "load.compound_part" && matches!(inserted.ty, TypeConstraint::Float { .. }))
                        && matches!(leaf.ty, TypeConstraint::Float { .. })
                    {
                        let mut kind = inserted.kind.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic { .. } = &mut kind {}
                        return Some(Arc::new(SemanticExpression {
                            kind,
                            ty: leaf.ty.clone(),
                            evidence: inserted.evidence.clone(),
                        }));
                    }
                    return if self.resolver_slot_width(&inserted.ty) == Some(4)
                        && Self::interchangeable(&inserted.ty, &leaf.ty)
                    {
                        Some(AccessPathFolding::retarget(&inserted, &leaf.ty))
                    } else {
                        None
                    };
                }
                return if matches!(leaf.width, 1 | 2)
                    && matches!(
                        leaf.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                    )
                    && matches!(
                        inserted.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                    )
                    && self
                        .resolver_slot_width(&inserted.ty)
                        .is_some_and(|w| w > 0 && w <= 4)
                    && Self::interchangeable(&inserted.ty, &leaf.ty)
                {
                    Some(AccessPathFolding::retarget(&inserted, &leaf.ty))
                } else {
                    None
                };
            }
            if within == begin && leaf.width == 8 {
                return if self.resolver_slot_width(&inserted.ty) == Some(8)
                    && Self::interchangeable(&inserted.ty, &leaf.ty)
                {
                    Some(AccessPathFolding::retarget(&inserted, &leaf.ty))
                } else {
                    None
                };
            }
            current = inserted;
            within -= begin;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &current.kind
            && name.as_ref() == "arm64.lane_splat"
            && !arguments.is_empty()
        {
            let splat_scalar = Arc::new(arguments[0].clone());
            let elem_width = if *access_width > 0 {
                *access_width
            } else {
                self.resolver_slot_width(&splat_scalar.ty).unwrap_or(4)
            };
            if elem_width == leaf.width
                && within % elem_width as i64 == 0
                && Self::interchangeable(&splat_scalar.ty, &leaf.ty)
            {
                return Some(AccessPathFolding::retarget(&splat_scalar, &leaf.ty));
            }
        }
        if let SemanticExpressionKind::NewObject {
            arguments, members, ..
        } = &current.kind
            && arguments.len() == 2
            && members.is_empty()
            && leaf.width == 4
            && matches!(within, 0 | 4)
        {
            let part = Arc::new(arguments[(within / 4) as usize].clone());
            if self.resolver_slot_width(&part.ty) == Some(4)
                && Self::interchangeable(&part.ty, &leaf.ty)
            {
                return Some(AccessPathFolding::retarget(&part, &leaf.ty));
            }
        }
        if AccessPathFolding::is_zero_value(&current) {
            return Some(AccessPathFolding::typed_zero(
                &leaf.ty,
                evidence.clone(),
                Some(&self.resolver),
            ));
        }
        if let Some((image, image_bytes)) = ValueImageDecoding::try_image(&current) {
            let effective = if matches!(current.kind, SemanticExpressionKind::Constant { .. })
                && matches!(image_bytes, 4 | 8)
                && matches!(lane_width, 8 | 16)
                && image_bytes <= lane_width
            {
                lane_width
            } else {
                image_bytes
            };
            if within + leaf.width as i64 <= effective as i64 {
                let slice_bytes: Vec<u8> = if within + leaf.width as i64 <= image.len() as i64 {
                    image[within as usize..(within + leaf.width as i64) as usize].to_vec()
                } else {
                    let mut padded = vec![0u8; effective as usize];
                    let copy_len = image.len().min(effective as usize);
                    padded[..copy_len].copy_from_slice(&image[..copy_len]);
                    padded[within as usize..(within + leaf.width as i64) as usize].to_vec()
                };
                return self.literal(leaf, &slice_bytes, evidence);
            }
            return None;
        }
        if let TypeConstraint::ManagedValue { ty: value_type, .. } = &current.ty {
            let value_type = value_type.clone();
            return self
                .resolver
                .value_size(&value_type)
                .filter(|size| within + leaf.width as i64 <= *size as i64)
                .and_then(|_| self.sub_path(&value_type, within, leaf))
                .map(|path| self.component(&current, &path, evidence));
        }
        if stripped_inserts
            && within == 0
            && self.resolver_slot_width(&current.ty) == Some(leaf.width)
            && Self::interchangeable(&current.ty, &leaf.ty)
        {
            return Some(AccessPathFolding::retarget(&current, &leaf.ty));
        }
        if !matches!(leaf.width, 4 | 8) || within % leaf.width as i64 != 0 {
            return None;
        }
        if let SemanticExpressionKind::Local { id: defined_id, .. } = &current.kind
            && (self.definition)(*defined_id).is_some_and(|d| {
                matches!(d.kind, SemanticExpressionKind::Constant { .. })
                    || matches!(&d.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "arm64.lane_splat" | "load.compound" | "load.unknown"))
            })
        {
            return None;
        }
        if within >= 4
            && within + leaf.width as i64 <= lane_width as i64
            && matches!(leaf.ty, TypeConstraint::Float { .. })
            && self.is_scalar_float32_producer(&current)
        {
            return Some(AccessPathFolding::typed_zero(
                &leaf.ty,
                evidence.clone(),
                Some(&self.resolver),
            ));
        }
        let is_narrow_field = {
            let probe: Option<Arc<SemanticExpression>> = match &current.kind {
                SemanticExpressionKind::Local { id, .. } => (self.definition)(*id),
                _ => Some(current.clone()),
            };
            probe.is_some_and(|p| {
                matches!(&p.kind, SemanticExpressionKind::Field { .. })
                    && matches!(p.ty, TypeConstraint::Float { width: 32, .. })
                    && super::wide_access_evidence::WideAccessEvidence::read(&p.evidence).is_none()
            })
        };
        let opaque_unknown_local_id: Option<i32> = match &current.kind {
            SemanticExpressionKind::Local { id, .. }
                if matches!(current.ty, TypeConstraint::Unknown { .. }) =>
            {
                Some(*id)
            }
            _ => None,
        };
        let bits: i32 = match &current.ty {
            TypeConstraint::Float { width, .. } if *width >= 64 => *width,
            TypeConstraint::Float { width: 32, .. }
                if lane_width == 8
                    && !is_narrow_field
                    && !self.is_scalar_float32_producer(&current) =>
            {
                64
            }
            _ => {
                if !stripped_inserts
                    && lane_width == 16
                    && matches!(leaf.ty, TypeConstraint::Float { width: 64, .. })
                    && opaque_unknown_local_id.is_some_and(|oid| (self.definition)(oid).is_none())
                {
                    128
                } else if let SemanticExpressionKind::Local { id, .. } = &current.kind
                    && let Some(def) = (self.definition)(*id)
                    && matches!(&def.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part" && matches!(def.ty, TypeConstraint::Float { width, .. } if width >= 64))
                {
                    match &def.ty {
                        TypeConstraint::Float { width, .. } => *width,
                        _ => 0,
                    }
                } else {
                    0
                }
            }
        };
        if within + leaf.width as i64 <= (bits / 8) as i64
            && matches!(leaf.ty, TypeConstraint::Float { .. })
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("load.compound_part"),
                    arguments: Arc::from(vec![
                        (*current).clone(),
                        SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: khymics_core::ir::ConstValue::I32(
                                    (within / leaf.width as i64) as i32,
                                ),
                                written_to_register: false,
                            },
                            ty: int_ty(32, Signedness::Signed, evidence),
                            evidence: evidence.clone(),
                        },
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width: leaf.width,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                    argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: leaf.ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        None
    }

    fn is_scalar_float32_producer(&self, expr: &Arc<SemanticExpression>) -> bool {
        if !matches!(expr.ty, TypeConstraint::Float { width: 32, .. }) {
            return false;
        }
        let producer = match &expr.kind {
            SemanticExpressionKind::Local { id, .. } => {
                (self.definition)(*id).unwrap_or_else(|| expr.clone())
            }
            _ => expr.clone(),
        };
        match &producer.kind {
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => {
                matches!(producer.ty, TypeConstraint::Float { width: 32, .. })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, access_width, ..
            } => {
                (name.as_ref() == "load.unknown" && *access_width > 0 && *access_width < 8)
                    || (name.as_ref() == "load.compound_part"
                        && matches!(producer.ty, TypeConstraint::Float { width: 32, .. }))
            }
            _ => false,
        }
    }

    fn component(
        &self,
        value: &Arc<SemanticExpression>,
        path: &[InstanceFieldBinding],
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        // C# 的 IValueTypePartLookup 分支经 resolver.value_type_parts
        // (`Option<Arc<dyn IValueTypePartLookup>>` 槽，`AccessPathResolver::new`
        // 从同一适配器自动填充）；未注入时按 Chain（与 C# 转型失败同路）。
        if path.len() == 1
            && let SemanticExpressionKind::NewObject {
                object_type: built,
                arguments,
                members,
                parameter_types,
                ..
            } = &value.kind
            && members.is_empty()
            && parameter_types.is_empty()
            && let Some(parts) = &self.resolver.value_type_parts
        {
            let positions: Vec<usize> = (0..arguments.len())
                .filter(|index| {
                    parts
                        .find_instance_field_by_layout_index(
                            built,
                            *index as i32,
                            Some(&self.context),
                        )
                        .is_some_and(|f| f.key.name == path[0].key.name)
                        && Self::interchangeable(&arguments[*index].ty, &path[0].ty)
                })
                .collect();
            if positions.len() == 1
                && parts
                    .find_instance_field_by_layout_index(
                        built,
                        arguments.len() as i32,
                        Some(&self.context),
                    )
                    .is_none()
            {
                return Arc::new(arguments[positions[0]].clone());
            }
        }
        AccessPathFolding::chain(value, path, evidence)
    }

    pub fn coalesce(
        &mut self,
        container: &Arc<SemanticExpression>,
        owner: &TypeKey,
        start: i64,
        width: i32,
        lane: i32,
        pieces: &[(SliceLeaf, LaneSlice)],
        evidence: &EvidenceSet,
        lane_origin: Option<i64>,
        is_static: bool,
    ) -> Vec<SemanticStatement> {
        if is_static {
            return pieces
                .iter()
                .map(|(leaf, slice)| SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: chain_static(&leaf.path, evidence),
                        value: slice.value.clone(),
                    },
                    evidence: evidence.clone(),
                })
                .collect();
        }
        if self.is_scalar_container(container) {
            return pieces
                .iter()
                .map(|(_, slice)| SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: container.clone(),
                        value: slice.value.clone(),
                    },
                    evidence: evidence.clone(),
                })
                .collect();
        }
        if !matches!(container.ty, TypeConstraint::ManagedReference { .. })
            && start == 0
            && let Some(size) = self.resolver.value_size(owner)
            && width >= size
            && self
                .resolver
                .leaves_in_span(owner, 0, size)
                .is_some_and(|leaves| leaves.len() == pieces.len())
            && let Some(whole) = Self::common_source(pieces, 0)
            && matches!(&whole.ty, TypeConstraint::ManagedValue { ty: source_type, .. } if same_type(Some(source_type), Some(owner)))
        {
            self.fired.insert("coalesce:whole".to_string());
            return vec![SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: container.clone(),
                    value: whole,
                },
                evidence: evidence.clone(),
            }];
        }
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(pieces.len());
        let mut index = 0usize;
        while index < pieces.len() {
            let head = pieces[index].0.path[0].clone();
            let mut end = index + 1;
            while end < pieces.len()
                && pieces[end].0.path.len() > 1
                && pieces[end].0.path[0].key.name == head.key.name
            {
                end += 1;
            }
            let group = &pieces[index..end];
            let covers_whole_head = group.iter().all(|(leaf, _)| leaf.path.len() > 1)
                && matches!(&head.ty, TypeConstraint::ManagedValue { ty: field_type, .. } if {
                    let field_type = field_type.clone();
                    self.resolver.value_size(&field_type).is_some_and(|field_size| {
                        self.offset_of(owner, &head.key.name).is_some_and(|field_offset| {
                            self.leaves(&field_type, 0, field_size).is_some_and(|field_leaves| {
                                let shifted: Vec<SliceLeaf> = field_leaves
                                    .into_iter()
                                    .map(|leaf| {
                                        let mut path = vec![head.clone()];
                                        path.extend(leaf.path.iter().cloned());
                                        SliceLeaf {
                                            offset: field_offset + leaf.offset,
                                            width: leaf.width,
                                            ty: leaf.ty.clone(),
                                            path,
                                        }
                                    })
                                    .collect();
                                self.within_lanes(&shifted, lane_origin.unwrap_or(start), lane)
                                    .is_some_and(|within| within.len() == group.len())
                            })
                        })
                    })
                });
            if covers_whole_head
                && let TypeConstraint::ManagedValue { ty: coalesced_type, .. } = &head.ty
                && let Some(source) = Self::common_source(group, 1)
                && matches!(&source.ty, TypeConstraint::ManagedValue { ty: group_source, .. } if same_type(Some(group_source), Some(coalesced_type)))
            {
                self.fired.insert("coalesce:field".to_string());
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: AccessPathFolding::chain(container, &[head.clone()], evidence),
                        value: source,
                    },
                    evidence: evidence.clone(),
                });
            } else if covers_whole_head
                && group.iter().all(|(_, slice)| {
                    AccessPathFolding::is_zero_value(&slice.value)
                        || matches!(&slice.value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty())
                })
            {
                self.fired.insert("coalesce:zero-field".to_string());
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: AccessPathFolding::chain(container, &[head.clone()], evidence),
                        value: Arc::new(SemanticExpression {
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
                            ty: head.ty.clone(),
                            evidence: evidence.clone(),
                        }),
                    },
                    evidence: evidence.clone(),
                });
            } else {
                for (leaf, slice) in group {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: AccessPathFolding::chain(container, &leaf.path, evidence),
                            value: slice.value.clone(),
                        },
                        evidence: evidence.clone(),
                    });
                }
            }
            index = end;
        }
        statements
    }

    fn common_source(
        pieces: &[(SliceLeaf, LaneSlice)],
        skip: usize,
    ) -> Option<Arc<SemanticExpression>> {
        let mut root: Option<Arc<SemanticExpression>> = None;
        let mut prefix: Option<Vec<InstanceFieldBinding>> = None;
        for (leaf, slice) in pieces {
            let slice_root = slice.root.as_ref()?;
            let path = slice.path.as_ref()?;
            let tail = leaf.path.len().checked_sub(skip)?;
            if tail == 0 || path.len() < tail {
                return None;
            }
            for index in 0..tail {
                if path[path.len() - tail + index].key.name != leaf.path[skip + index].key.name {
                    return None;
                }
            }
            let head: Vec<InstanceFieldBinding> = path[..path.len() - tail].to_vec();
            match (&root, &prefix) {
                (None, None) => {
                    root = Some(slice_root.clone());
                    prefix = Some(head);
                }
                (Some(existing_root), Some(existing_prefix)) => {
                    if !Self::same_source(existing_root, slice_root)
                        || head.len() != existing_prefix.len()
                        || head
                            .iter()
                            .zip(existing_prefix.iter())
                            .any(|(a, b)| a.key.name != b.key.name)
                    {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        let root = root?;
        let prefix = prefix?;
        Some(AccessPathFolding::chain(
            &root,
            &prefix,
            &root.evidence.clone(),
        ))
    }

    fn same_source(left: &SemanticExpression, right: &SemanticExpression) -> bool {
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
                ka.name == kb.name
                    && sa == sb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::same_source(x, y),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ai,
                    second: sa,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: ba,
                    index: bi,
                    second: sb,
                    ..
                },
            ) => {
                Self::same_source(aa, ba)
                    && Self::same_source(ai, bi)
                    && match (sa, sb) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::same_source(x, y),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Constant { value: a, .. },
                SemanticExpressionKind::Constant { value: b, .. },
            ) => a == b,
            _ => std::ptr::eq(left, right),
        }
    }

    fn sub_path(
        &self,
        owner_in: &TypeKey,
        offset_in: i64,
        leaf: &SliceLeaf,
    ) -> Option<Vec<InstanceFieldBinding>> {
        let mut path: Vec<InstanceFieldBinding> = Vec::new();
        let mut owner = owner_in.clone();
        let mut offset = offset_in;
        for _depth in 0..SLICE_MAX_NESTING {
            let enum_leaf = offset == 0
                && matches!(
                    leaf.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                )
                && self
                    .lookup
                    .value_type_instance_fields(&owner, Some(&self.context))
                    .is_some_and(|layout| ValueImageDecoding::is_enum_layout(&layout))
                && self.resolver.value_size(&owner) == Some(leaf.width);
            let whole_value_leaf = offset == 0
                && matches!(&leaf.ty, TypeConstraint::ManagedValue { ty: leaf_type, .. } if same_type(Some(leaf_type), Some(&owner)));
            if whole_value_leaf || enum_leaf {
                return Some(path);
            }
            if let Some(binding) =
                self.lookup
                    .find_instance_field(&owner, offset, Some(&self.context))
            {
                path.push(binding.clone());
                if self.resolver_slot_width_of(&binding.ty) == Some(leaf.width)
                    && Self::interchangeable(&binding.ty, &leaf.ty)
                {
                    return Some(path);
                }
                let TypeConstraint::ManagedValue { ty: inner, .. } = &binding.ty else {
                    return None;
                };
                owner = inner.clone();
                offset = 0;
                continue;
            }
            let (enclosing_field, field_start) =
                self.lookup
                    .find_enclosing_value_field(&owner, offset, Some(&self.context))?;
            let TypeConstraint::ManagedValue { ty: enclosing, .. } = &enclosing_field.ty else {
                return None;
            };
            let enclosing = enclosing.clone();
            path.push(enclosing_field);
            owner = enclosing;
            offset -= field_start;
        }
        None
    }

    fn resolver_slot_width_of(&self, ty: &TypeConstraint) -> Option<i32> {
        self.resolver.slot_width(ty)
    }

    pub fn field_place(
        &self,
        landed: Option<&Arc<SemanticExpression>>,
        known_offset: Option<i64>,
    ) -> Option<(Arc<SemanticExpression>, TypeKey, i64)> {
        let landed = landed?;
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            key,
            ..
        } = &landed.kind
        {
            let mut current = receiver.clone();
            let mut total_offset = self
                .owner_of(&receiver.ty)
                .and_then(|first_owner| self.offset_of(&first_owner, &key.name));
            while let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(parent),
                key: parent_key,
                ..
            } = &current.kind
                && matches!(current.ty, TypeConstraint::ManagedValue { .. })
                && let Some(parent_owner) = self.owner_of(&parent.ty)
            {
                let parent_off = self.offset_of(&parent_owner, &parent_key.name);
                total_offset = match (total_offset, parent_off) {
                    (Some(acc), Some(p_off)) => Some(acc + p_off),
                    _ => None,
                };
                current = parent.clone();
            }
            let start = total_offset.or(known_offset)?;
            let root_owner = self.owner_of(&current.ty)?;
            return Some((current, root_owner, start));
        }
        if matches!(landed.kind, SemanticExpressionKind::ArrayElement { .. })
            && let Some(element_owner) = self.owner_of(&landed.ty)
        {
            return Some((landed.clone(), element_owner, 0));
        }
        if matches!(
            landed.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) && let Some(local_owner) = self.owner_of(&landed.ty)
        {
            return Some((landed.clone(), local_owner, known_offset.unwrap_or(0)));
        }
        None
    }

    pub fn snapshot(
        &mut self,
        wide: &Arc<SemanticExpression>,
        read: Arc<SemanticExpression>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let taken = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: self.next_local,
                preferred_name: None,
                ssa_identity: 0,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        });
        self.next_local += 1;
        let wide_id = match &wide.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => -1,
        };
        self.snapshots
            .entry(wide_id)
            .or_default()
            .push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: taken.clone(),
                    value: read,
                },
                evidence: evidence.clone(),
            });
        taken
    }

    fn wide_field_read(
        &self,
        wide: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, TypeKey, i64)> {
        let SemanticExpressionKind::Local { id, .. } = &wide.kind else {
            return None;
        };
        let defined = (self.definition)(*id)?;
        let (receiver0, key) = match &defined.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(r),
                key,
                ..
            } => (r.clone(), key.clone()),
            _ => return None,
        };
        let mut receiver = receiver0;
        let mut owner = self.owner_of(&receiver.ty)?;
        let mut start = self.offset_of(&owner, &key.name)?;
        while let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(parent),
            key: parent_key,
            ..
        } = &receiver.kind
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
        {
            let parent_owner = self.owner_of(&parent.ty)?;
            let parent_offset = self.offset_of(&parent_owner, &parent_key.name)?;
            receiver = parent.clone();
            owner = parent_owner;
            start += parent_offset;
        }
        Some((receiver.clone(), owner, start))
    }

    fn memory_source(
        &mut self,
        local: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, TypeKey, i64)> {
        let position = self.position.clone()?;
        let SemanticExpressionKind::Local { id: local_id, .. } = &local.kind else {
            return None;
        };
        let site = position.sites.get(local_id).copied()?;
        if site.0 != position.block.id || site.1 >= position.index {
            return None;
        }
        let (address, displacement) = match &position.block.statements[site.1 as usize].kind {
            SemanticStatementKind::Assign { value, .. } => {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &value.kind
                else {
                    return None;
                };
                if !matches!(name.as_ref(), "load.compound" | "load.unknown")
                    || *access_width < 8
                    || arguments.is_empty()
                    || arguments.len() > 2
                {
                    return None;
                }
                let disp = if arguments.len() == 2 {
                    AccessPathFacts::try_integer(&arguments[1])?
                } else {
                    0
                };
                (Arc::new(arguments[0].clone()), disp)
            }
            _ => return None,
        };
        for between in site.1 + 1..position.index {
            if Self::writes_memory(&position.block.statements[between as usize]) {
                return None;
            }
        }
        let saved = self.evaluator.as_mut().map(|e| e.use_site);
        if let Some(ev) = self.evaluator.as_mut() {
            ev.use_site = Some(site);
        }
        let evaluated = self
            .evaluator
            .as_mut()
            .and_then(|ev| ev.evaluate(&address).0);
        if let Some(ev) = self.evaluator.as_mut() {
            ev.use_site = saved.flatten();
        }
        let evaluated = evaluated?;
        if !evaluated.terms.is_empty() {
            return None;
        }
        let source = evaluated.base.clone()?;
        if !position.facts.is_stable(&source) {
            return None;
        }
        let owner = self.owner_of(&source.ty)?;
        Some((source, owner, evaluated.offset + displacement))
    }

    fn writes_memory(statement: &SemanticStatement) -> bool {
        matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if !matches!(target.kind, SemanticExpressionKind::Local { .. }))
            || SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
            })
    }

    fn backing_field_name(
        &self,
        receiver_type: &TypeConstraint,
        getter: &MethodKey,
    ) -> Option<String> {
        // C# `lookup is IInlinedGetterLookup`：Rust 经 resolver 注入字段承担，
        // 未注入（或无唯一命中）按 C# 转型失败路径返回 None。
        let getters = self.resolver.inlined_getters.as_ref()?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = receiver_type else {
            return None;
        };
        let fields = self
            .lookup
            .value_type_instance_fields(owner, Some(&self.context))?;
        let mut matches = fields
            .iter()
            .filter(|field| getters.find_getter(owner, &field.key.name) == Some(getter.clone()))
            .map(|field| field.key.name.to_string());
        match (matches.next(), matches.next()) {
            (Some(name), None) => Some(name),
            _ => None,
        }
    }

    fn owner_of(&self, ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. }
                if self.lookup.is_value_type(key, Some(&self.context)) != Some(false) =>
            {
                Some(key.clone())
            }
            TypeConstraint::ManagedByRef { ty: Some(key), .. }
                if self.lookup.is_value_type(key, Some(&self.context)) != Some(false) =>
            {
                Some(key.clone())
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                self.resolver.object_layout_owner(key).or_else(|| {
                    if self
                        .lookup
                        .is_value_type(key, Some(&self.context))
                        .is_none()
                        && !ManagedArrayType::is_array(ty)
                        && !is_open_type_parameter(ty)
                        && key.full_name() != "System.String"
                    {
                        Some(key.clone())
                    } else {
                        None
                    }
                })
            }
            _ => None,
        }
    }

    pub(crate) fn resolver_slot_width(&self, ty: &TypeConstraint) -> Option<i32> {
        self.resolver.slot_width(ty)
    }

    pub fn offset_of(&self, owner: &TypeKey, name: &str) -> Option<i64> {
        let key = (owner.clone(), name.to_string());
        if let Some(cached) = self.offsets.borrow().get(&key) {
            return *cached;
        }
        let offset = self.resolver.offset_of_name(owner, name);
        self.offsets.borrow_mut().insert(key, offset);
        offset
    }

    fn interchangeable(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (TypeConstraint::Float { .. }, TypeConstraint::Float { .. }) => true,
            (
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. },
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. },
            ) => true,
            (
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. },
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. },
            ) => true,
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => same_type(Some(a), Some(b)),
            _ => false,
        }
    }

    fn literal(
        &self,
        leaf: &SliceLeaf,
        bytes: &[u8],
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let mut literal = if let TypeConstraint::ManagedValue { ty: key, .. } = &leaf.ty {
            if ValueImageDecoding::is_aggregate(key, &*self.lookup, Some(&self.context)) {
                ValueImageDecoding::whole(key, bytes, &*self.lookup, Some(&self.context), evidence)
            } else {
                ValueImageDecoding::literal(
                    &leaf.ty,
                    bytes,
                    &*self.lookup,
                    Some(&self.context),
                    evidence,
                )
            }
        } else {
            ValueImageDecoding::literal(
                &leaf.ty,
                bytes,
                &*self.lookup,
                Some(&self.context),
                evidence,
            )
        };
        if literal.is_none()
            && let TypeConstraint::ManagedValue {
                ty: opaque_enum, ..
            } = &leaf.ty
            && matches!(leaf.width, 1 | 2 | 4 | 8)
            && self.lookup.is_value_type(opaque_enum, Some(&self.context)) != Some(false)
            && self
                .lookup
                .value_type_instance_fields(opaque_enum, Some(&self.context))
                .is_none()
            && self
                .lookup
                .find_instance_field(opaque_enum, 0, Some(&self.context))
                .is_none()
            && let Some(raw) = ValueImageDecoding::literal(
                &int_ty(leaf.width * 8, Signedness::Signed, evidence),
                bytes,
                &*self.lookup,
                Some(&self.context),
                evidence,
            )
            && matches!(raw.kind, SemanticExpressionKind::Constant { .. })
        {
            let mut typed = (*raw).clone();
            typed.ty = leaf.ty.clone();
            literal = Some(Arc::new(typed));
        }
        literal.or_else(|| {
            if bytes.iter().all(|b| *b == 0) {
                Some(AccessPathFolding::typed_zero(
                    &leaf.ty,
                    evidence.clone(),
                    Some(&self.resolver),
                ))
            } else {
                None
            }
        })
    }
}

fn chain_static(path: &[InstanceFieldBinding], evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    let mut target = field_arc(
        path[0].key.clone(),
        None,
        true,
        path[0].ty.clone(),
        evidence,
    );
    for binding in &path[1..] {
        target = field_arc(
            binding.key.clone(),
            Some(target),
            false,
            binding.ty.clone(),
            evidence,
        );
    }
    target
}

impl AccessPathFolding {
    #[allow(clippy::too_many_arguments)]
    pub fn try_slice_value_to_fields(
        owner: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        offset: i64,
        width: i32,
        value: &Arc<SemanticExpression>,
        lookup: Arc<dyn IInstanceFieldLookup>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)>> {
        if width <= 0 {
            return None;
        }
        let definition: Arc<dyn Fn(i32) -> Option<Arc<SemanticExpression>>> = {
            let defs: IndexMap<i32, Arc<SemanticExpression>> = definitions.clone();
            Arc::new(move |id| defs.get(&id).cloned())
        };
        let lookup_arc: Arc<dyn IInstanceFieldLookup> = lookup;
        let mut resolver = AccessPathResolver::new(lookup_arc.clone(), Some(context.clone()));
        resolver.definition = Some(definition.clone());
        let mut slicer = LaneSlicer::new(lookup_arc, resolver, context.clone(), definition);
        let raw_leaves = slicer.leaves(owner, offset, width)?;
        if raw_leaves.is_empty() {
            return None;
        }
        let mut leaves: Vec<SliceLeaf> = Vec::new();
        let mut pending: Vec<SliceLeaf> = raw_leaves.into_iter().rev().collect();
        while let Some(leaf) = pending.pop() {
            match slicer.inside(&leaf) {
                Some(inside) => {
                    for item in inside.into_iter().rev() {
                        pending.push(item);
                    }
                }
                None => leaves.push(leaf),
            }
        }
        if leaves.is_empty() {
            return None;
        }
        let mut results: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        for leaf in &leaves {
            let within = leaf.offset - offset;
            if within < 0 || within + leaf.width as i64 > width as i64 {
                return None;
            }
            let sliced = slicer.slice(value, within, leaf, width, evidence)?;
            let mut target = receiver.clone();
            for step in &leaf.path {
                target = field_arc(
                    step.key.clone(),
                    Some(target),
                    false,
                    step.ty.clone(),
                    evidence,
                );
            }
            if !matches!(target.kind, SemanticExpressionKind::Field { .. }) {
                return None;
            }
            results.push((target, sliced.value));
        }
        Some(results)
    }

    pub fn slice_leftover_stores(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
        memory: Option<Arc<dyn IConstantMemoryReader>>,
    ) -> AccessPathFoldingResult {
        let Some(lookup) = lookup else {
            return AccessPathFoldingResult { method, folded: 0 };
        };
        if !method.blocks.iter().any(|block| {
            block.statements.iter().any(|s| {
                matches!(&s.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if matches!(name.as_ref(), "store.compound" | "store.unknown"))
            })
        }) {
            return AccessPathFoldingResult { method, folded: 0 };
        }
        let original_method = method.clone();
        let mut folded = 0i32;
        let mut method = method;
        let mut split_resolver =
            AccessPathResolver::new(lookup.clone(), Some(method.method.declaring_type.clone()));
        method = Self::coalesce_split_copies(method, &mut split_resolver, &mut folded);
        if !method.blocks.iter().any(|block| {
            block.statements.iter().any(|s| {
                matches!(&s.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if matches!(name.as_ref(), "store.compound" | "store.unknown"))
            })
        }) {
            return AccessPathFoldingResult { method, folded };
        }
        let materialized = Self::materialize_packed_insert_lanes(method.clone(), true, false, true);
        let before_slice_folded = folded;
        let method = materialized;
        let facts = Arc::new(AccessPathFacts::new(&method, Some(lookup.clone())));
        let mut evaluator = AddressEvaluator::new(facts.clone());
        let context = method.method.declaring_type.clone();
        let mut resolver = AccessPathResolver::new(lookup.clone(), Some(context.clone()));
        resolver.definition = Some(Arc::new({
            let f = facts.clone();
            move |id| f.single_definition(id)
        }));
        let mut next_local: i32 = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        next_local = next_local.max(*id + 1);
                    }
                }
            }
        }
        let mut slicer = LaneSlicer::new(
            lookup.clone(),
            resolver,
            context.clone(),
            Arc::new({
                let f = facts.clone();
                move |id| f.single_definition(id)
            }),
        );
        slicer.memory = memory.clone();
        slicer.next_local = next_local;
        slicer.incoming_stack =
            super::incoming_stack_argument::IncomingStackArgumentFolding::try_incoming_stack_layout(
                &method,
                None,
                Some(&*lookup),
            );
        let mut containers: HashSet<i32> = HashSet::new();
        let mut sites: IndexMap<i32, (i32, i32)> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && facts.assign_count(*id) == 1
                {
                    sites.insert(*id, (block.id, index as i32));
                }
            }
        }
        // C# `cursorFacts ??= (SemanticDefinitions.Collect(method),
        // ArrayAddressing.CollectByteCursors(method))` 懒缓存。
        let mut cursor_facts: Option<(
            IndexMap<i32, Arc<SemanticExpression>>,
            std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        )> = None;
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                evaluator.use_site = Some((block.id, index as i32));
                evaluator.statement = Some(statement.clone());
                if matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if matches!(name.as_ref(), "store.compound" | "store.unknown"))
                {
                    slicer.position = Some(SlicePosition {
                        block: block.clone(),
                        index: index as i32,
                        sites: sites.clone(),
                        facts: facts.clone(),
                    });
                    slicer.evaluator = Some(AddressEvaluator::new(facts.clone()));
                    let mut sliced = Self::sliced_store(
                        statement,
                        &mut evaluator,
                        &mut slicer,
                        false,
                        None,
                        None,
                    );
                    if sliced.is_none()
                        && let Some(landed) = Self::cursor_landed(
                            statement,
                            &method,
                            &*lookup,
                            &context,
                            &mut cursor_facts,
                        )
                    {
                        slicer.fired.clear();
                        sliced = Self::sliced_store(
                            statement,
                            &mut evaluator,
                            &mut slicer,
                            false,
                            Some(landed),
                            None,
                        );
                        slicer.fired.insert("cursor".to_string());
                    }
                    if Self::trace_slice() {
                        eprintln!(
                            "[slice] {}::{}\t{}\t{}",
                            method.method.declaring_type.full_name(),
                            method.method.name,
                            match &statement.kind {
                                SemanticStatementKind::StoreIntrinsic { name, .. } => name.as_ref(),
                                _ => "?",
                            },
                            if sliced.is_some() {
                                format!(
                                    "ok:{}",
                                    slicer.fired.iter().cloned().collect::<Vec<_>>().join(",")
                                )
                            } else {
                                "fail".to_string()
                            }
                        );
                    }
                    slicer.fired.clear();
                    if let Some(assignments) = sliced.take() {
                        folded += 1;
                        for assignment in &assignments {
                            if let SemanticStatementKind::Assign { target, .. } = &assignment.kind
                                && let Some(root) = Self::root_local(target)
                                && let SemanticExpressionKind::Local { id, .. } = &root.kind
                            {
                                containers.insert(*id);
                            }
                        }
                        statements.extend(assignments);
                        continue;
                    }
                }
                statements.push(statement.clone());
            }
            evaluator.use_site = None;
            evaluator.statement = None;
            blocks.push(SemanticBlock {
                id: block.id,
                statements: statements.into(),
                exception_successors: block.exception_successors.clone(),
            });
        }
        if folded == before_slice_folded {
            return AccessPathFoldingResult {
                method: if before_slice_folded == 0 {
                    original_method
                } else {
                    method
                },
                folded: before_slice_folded,
            };
        }
        if !slicer.snapshots.is_empty() {
            let snapshots = slicer.snapshots.clone();
            for block in blocks.iter_mut() {
                let mut out: Vec<SemanticStatement> = Vec::new();
                for stmt in block.statements.iter() {
                    out.push(stmt.clone());
                    if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && let Some(taken) = snapshots.get(id)
                    {
                        out.extend(taken.iter().cloned());
                    }
                }
                block.statements = out.into();
            }
        }
        let rewritten: Vec<SemanticBlock> = blocks
            .iter()
            .map(|block| {
                let statements = block
                    .statements
                    .iter()
                    .map(|stmt| {
                        SemanticExpressionMap::map_statement(stmt, &|expr| {
                            Self::whole_container_read_pub(&expr, &containers, &slicer.resolver)
                                .unwrap_or(expr)
                        })
                    })
                    .collect();
                SemanticBlock {
                    id: block.id,
                    statements,
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        AccessPathFoldingResult {
            method: Self::with_blocks(&method, rewritten),
            folded,
        }
    }

    fn trace_slice() -> bool {
        crate::cached_env!("IL2CPP_TRACE_SLICE") == Some("1")
    }

    fn whole_container_read_pub(
        expression: &Arc<SemanticExpression>,
        containers: &HashSet<i32>,
        resolver: &AccessPathResolver,
    ) -> Option<Arc<SemanticExpression>> {
        Self::whole_container_read(expression, containers, resolver)
    }

    /// C# `CursorLanded` (AccessPathFolding.Slice.cs:249)：地址求值看不穿字节游标时，
    /// 按 `ArrayAddressing` 登记的游标（与循环下标同步）解出这条写落在哪一格。
    fn cursor_landed(
        store: &SemanticStatement,
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        facts: &mut Option<(
            IndexMap<i32, Arc<SemanticExpression>>,
            std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        )>,
    ) -> Option<Arc<SemanticExpression>> {
        let (_, target, offset) = Self::span_store_parts(store)?;
        if facts.is_none() {
            *facts = Some((
                super::semantic_definitions::SemanticDefinitions::collect(method),
                ArrayAddressing::collect_byte_cursors(method),
            ));
        }
        let (definitions, cursors) = facts.as_ref()?;
        if cursors.is_empty() {
            return None;
        }
        let (array, index, field_offset, element_type) = ArrayAddressing::try_slot(
            &target,
            offset,
            definitions,
            Some(lookup),
            Some(context),
            Some(cursors),
        )?;
        let element = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: Arc::new(array),
                index: Arc::new(index),
                second: None,
                extra_indices: Arc::from(Vec::new()),
            },
            ty: element_type.clone(),
            evidence: store.evidence.clone(),
        });
        if field_offset == 0 {
            return Some(element);
        }
        let key = ArrayAddressing::element_key(&element_type)?;
        let field = lookup.find_instance_field(&key, field_offset, Some(context))?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(element),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: store.evidence.clone(),
        }))
    }

    pub(crate) fn sliced_store(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        slicer: &mut LaneSlicer,
        computed_lanes_only: bool,
        landed: Option<Arc<SemanticExpression>>,
        landed_offset: Option<i64>,
    ) -> Option<Vec<SemanticStatement>> {
        let (assignments, _all_zero, _width) = Self::sliced_store_full(
            statement,
            evaluator,
            slicer,
            computed_lanes_only,
            landed,
            landed_offset,
        );
        assignments
    }

    pub(crate) fn sliced_store_full(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        slicer: &mut LaneSlicer,
        computed_lanes_only: bool,
        landed: Option<Arc<SemanticExpression>>,
        landed_offset: Option<i64>,
    ) -> (Option<Vec<SemanticStatement>>, bool, i32) {
        let (values, target, offset) = match Self::span_store_parts(statement) {
            Some(parts) if !parts.0.is_empty() => parts,
            _ => return (None, false, 0),
        };
        let Some((width, lane)) = Self::try_infer_store_span(statement, &values, slicer) else {
            return (None, false, 0);
        };
        let (address, _address_failure) = evaluator.evaluate_with_displacement(&target, offset);
        let mut segments = address
            .as_ref()
            .and_then(|evaluated| slicer.segments(evaluated, width, &statement.evidence, true));
        if segments.is_none()
            && let Some((landed_container, landed_owner, landed_start)) =
                slicer.field_place(landed.as_ref(), landed_offset)
            && slicer
                .resolver
                .value_size(&landed_owner)
                .is_none_or(|landed_size| landed_start + width as i64 <= landed_size as i64)
        {
            segments = Some(vec![(
                landed_container,
                landed_owner,
                landed_start,
                0,
                width,
                false,
            )]);
        }
        let Some(segments) = segments else {
            return (None, false, width);
        };
        struct SegmentPieces {
            container: Arc<SemanticExpression>,
            owner: TypeKey,
            start: i64,
            origin: i64,
            width: i32,
            is_static: bool,
            pieces: Vec<(SliceLeaf, LaneSlice)>,
        }
        let mut sliced: Vec<SegmentPieces> = Vec::new();
        let mut multi_leaf_lane = false;
        for (container, owner, start, skip, segment_width, is_static) in segments.clone() {
            let origin = start - skip;
            let mut effective_container = container.clone();
            let mut effective_owner = owner.clone();
            let mut leaves = slicer.leaves_of(
                &effective_container,
                &effective_owner,
                start,
                segment_width,
                is_static,
            );
            if leaves.as_ref().is_none_or(|l| l.is_empty())
                && !is_static
                && let Some((narrowed_container, narrowed_owner)) =
                    Self::try_narrow_allocated_container(
                        &effective_container,
                        &effective_owner,
                        slicer,
                    )
            {
                effective_container = narrowed_container;
                effective_owner = narrowed_owner;
                leaves = slicer.leaves_of(
                    &effective_container,
                    &effective_owner,
                    start,
                    segment_width,
                    is_static,
                );
            }
            let Some(leaves) = leaves.filter(|l| !l.is_empty()) else {
                return (None, false, width);
            };
            let Some(split) = slicer.within_lanes(&leaves, origin, lane) else {
                return (None, false, width);
            };
            if !slicer.check_constant_padding(&values, lane, origin, start, segment_width, &split) {
                return (None, false, width);
            }
            {
                let mut groups: IndexMap<i64, i32> = IndexMap::new();
                for leaf in &split {
                    *groups
                        .entry((leaf.offset - origin) / lane as i64)
                        .or_insert(0) += 1;
                }
                multi_leaf_lane |= groups.values().any(|c| *c >= 2);
            }
            let mut pieces: Vec<(SliceLeaf, LaneSlice)> = Vec::new();
            let mut pending: Vec<SliceLeaf> = split.into_iter().rev().collect();
            while let Some(leaf) = pending.pop() {
                let relative = leaf.offset - origin;
                let lane_index = (relative / lane as i64) as i32;
                if relative < 0 || lane_index < 0 || (lane_index as usize) >= values.len() {
                    return (None, false, width);
                }
                let within = relative % lane as i64;
                let value = values[lane_index as usize].clone();
                if let Some(slice) = slicer.slice(&value, within, &leaf, lane, &statement.evidence)
                {
                    pieces.push((leaf, slice));
                    continue;
                }
                let Some(inside) = slicer.inside(&leaf) else {
                    return (None, false, width);
                };
                slicer.fired.insert("split".to_string());
                for item in inside.into_iter().rev() {
                    pending.push(item);
                }
            }
            sliced.push(SegmentPieces {
                container: effective_container,
                owner: effective_owner,
                start,
                origin,
                width: segment_width,
                is_static,
                pieces,
            });
        }
        if computed_lanes_only && !multi_leaf_lane && segments.len() == 1 {
            return (None, false, width);
        }
        if computed_lanes_only {
            let has_other_rule = slicer.fired.iter().any(|rule| {
                !matches!(
                    rule.as_str(),
                    "zero" | "constant" | "local-constant" | "vector-lane" | "split"
                ) && !rule.starts_with("container:")
            });
            let has_literal_rule = slicer.fired.contains("constant")
                || slicer.fired.contains("local-constant")
                || slicer.fired.contains("vector-lane");
            if has_other_rule || !has_literal_rule {
                return (None, false, width);
            }
        }
        let all_zero = slicer.fired.contains("zero")
            && slicer.fired.iter().all(|r| {
                matches!(r.as_str(), "zero" | "split" | "local-constant")
                    || r.starts_with("container:")
            });
        let mut out: Vec<SemanticStatement> = Vec::new();
        let mut segments_iter = sliced.into_iter();
        while let Some(segment) = segments_iter.next() {
            out.extend(slicer.coalesce(
                &segment.container,
                &segment.owner,
                segment.start,
                segment.width,
                lane,
                &segment.pieces,
                &statement.evidence,
                Some(segment.origin),
                segment.is_static,
            ));
        }
        (Some(out), all_zero, width)
    }

    fn try_narrow_allocated_container(
        container: &Arc<SemanticExpression>,
        owner: &TypeKey,
        slicer: &LaneSlicer,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        if !matches!(container.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        let position = slicer.position.as_ref()?;
        let SemanticExpressionKind::Local { id: base_id, .. } = &container.kind else {
            return None;
        };
        let mut reaching: Option<Arc<SemanticExpression>> = None;
        for index in (0..position.index).rev() {
            if let SemanticStatementKind::Assign { target, value } =
                &position.block.statements[index as usize].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if id == base_id)
            {
                reaching = Some(value.clone());
                break;
            }
        }
        let reaching = reaching?;
        let subtype = Self::allocated_subtype_of(&reaching, slicer, 0)?;
        if subtype == *owner {
            return None;
        }
        if slicer
            .lookup
            .is_assignable_to(&subtype, owner, Some(&slicer.context))
            != Some(true)
        {
            return None;
        }
        Some((
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: container.clone(),
                },
                ty: TypeConstraint::ManagedReference {
                    ty: Some(subtype.clone()),
                    evidence: container.evidence.clone(),
                },
                evidence: container.evidence.clone(),
            }),
            subtype,
        ))
    }

    fn allocated_subtype_of(
        expr: &Arc<SemanticExpression>,
        slicer: &LaneSlicer,
        depth: i32,
    ) -> Option<TypeKey> {
        if depth > 6 {
            return None;
        }
        match &expr.kind {
            SemanticExpressionKind::NewObject { object_type, .. } => Some(object_type.clone()),
            SemanticExpressionKind::Call {
                display_name,
                method,
                arguments,
                ..
            } if display_name.as_ref() == "GetUninitializedObject"
                && method
                    .as_ref()
                    .is_some_and(|m| m.name.as_ref() == "GetUninitializedObject")
                && !arguments.is_empty() =>
            {
                let arg = slicer.deref_local(&Arc::new(arguments[0].clone()));
                Self::metadata_type_from_usage(&arg)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "object_new" && !arguments.is_empty() => {
                let arg = slicer.deref_local(&Arc::new(arguments[0].clone()));
                Self::metadata_type_from_usage(&arg)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(operator.as_ref(), "cast" | "as" | "copy") => {
                Self::allocated_subtype_of(operand, slicer, depth + 1).or_else(|| match &expr.ty {
                    TypeConstraint::ManagedReference {
                        ty: Some(cast_type),
                        ..
                    } => Some(cast_type.clone()),
                    _ => None,
                })
            }
            SemanticExpressionKind::Local { .. } => {
                let def = slicer.deref_local(expr);
                if Arc::ptr_eq(&def, expr) {
                    None
                } else {
                    Self::allocated_subtype_of(&def, slicer, depth + 1)
                }
            }
            _ => None,
        }
    }

    fn metadata_type_from_usage(expr: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expr.kind else {
            return None;
        };
        if let Some((asm, full_name)) = parse_type_usage_name(name) {
            return match full_name.rfind('.') {
                Some(dot) if dot > 0 => {
                    Some(TypeKey::new(asm, &full_name[..dot], &full_name[dot + 1..]))
                }
                _ => Some(TypeKey::new(asm, "", full_name.as_str())),
            };
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(type_key), ..
        } = &expr.ty
            && !(type_key.namespace.as_ref() == "System" && type_key.name.as_ref() == "Type")
            && (name.starts_with("metadata.type:") || name.starts_with("typeof:"))
        {
            return Some(type_key.clone());
        }
        None
    }

    fn try_infer_store_span(
        statement: &SemanticStatement,
        values: &[Arc<SemanticExpression>],
        slicer: &mut LaneSlicer,
    ) -> Option<(i32, i32)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
        else {
            return None;
        };
        if *access_width > 0 {
            if access_width % values.len() as i32 != 0 {
                return None;
            }
            return Some((*access_width, access_width / values.len() as i32));
        }
        if values.len() == 1 {
            let single = slicer.deref_local(&values[0]);
            let width = if matches!(&single.kind, SemanticExpressionKind::RuntimeIntrinsic { name, access_width: lw, .. } if name.as_ref() == "load.compound")
            {
                match &single.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        access_width: lw, ..
                    } => {
                        if *lw > 0 {
                            *lw
                        } else {
                            16
                        }
                    }
                    _ => unreachable!(),
                }
            } else if let Some((_, img_bytes)) = ValueImageDecoding::try_image(&single) {
                img_bytes
            } else {
                let value_width = Self::value_width(&single, &slicer.resolver);
                if value_width > 0 {
                    value_width
                } else if name.as_ref() == "store.compound" {
                    16
                } else {
                    0
                }
            };
            return if width > 0 {
                Some((width, width))
            } else {
                None
            };
        }
        for item in statement.evidence.items() {
            if item.rule_id.as_ref() == "abi.pair-stride"
                && let Ok(stride) = item.note.trim().parse::<i32>()
                && matches!(stride, 4 | 8 | 16)
            {
                return Some((stride * values.len() as i32, stride));
            }
        }
        if values.len() == 2 {
            let v0 = slicer.deref_local(&values[0]);
            let v1 = slicer.deref_local(&values[1]);
            let is_narrow = |e: &SemanticExpression| matches!(e.ty, TypeConstraint::Integer { width, .. } if width <= 32);
            let is_ref = |e: &SemanticExpression| {
                matches!(
                    e.ty,
                    TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
                )
            };
            if (is_narrow(&v0) && is_ref(&v1) || is_ref(&v0) && is_narrow(&v1))
                && !(matches!(&v0.kind, SemanticExpressionKind::Field { receiver: Some(r0), .. } if matches!(&v1.kind, SemanticExpressionKind::Field { receiver: Some(r1), .. } if super::semantic_definitions::SemanticDefinitions::structurally_equal(r0, r1))))
            {
                return None;
            }
        }
        let mut lane_widths: Vec<i32> = Vec::with_capacity(values.len());
        let mut max_lane = 0i32;
        for value in values {
            let v = slicer.deref_local(value);
            let lane_width = match &v.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    access_width: lw,
                    arguments,
                    ..
                } => {
                    if name.as_ref() == "load.compound" {
                        if *lw > 0 { *lw } else { 16 }
                    } else if name.as_ref() == "insert.compound_part" {
                        if matches!(
                            v.ty,
                            TypeConstraint::Float { width: 128, .. }
                                | TypeConstraint::Integer { width: 128, .. }
                        ) {
                            16
                        } else {
                            8
                        }
                    } else if name.as_ref() == "arm64.lane_splat" {
                        let _ = arguments;
                        if matches!(
                            v.ty,
                            TypeConstraint::Float { width: 128, .. }
                                | TypeConstraint::Integer { width: 128, .. }
                        ) {
                            16
                        } else {
                            8
                        }
                    } else if name.as_ref() == "load.compound_part"
                        && arguments.len() == 2
                        && matches!(&arguments[0].kind, SemanticExpressionKind::NewObject { arguments: na, members, .. } if na.len() == 2 && members.is_empty())
                        && AccessPathFacts::try_integer(&arguments[1]) == Some(0)
                    {
                        8
                    } else {
                        ValueImageDecoding::try_image(&v)
                            .map(|(_, img)| img)
                            .unwrap_or_else(|| Self::value_width(&v, &slicer.resolver))
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments: na,
                    members,
                    ..
                } if na.len() == 2 && members.is_empty() => 8,
                SemanticExpressionKind::Constant { .. } => Self::value_width(&v, &slicer.resolver),
                _ => ValueImageDecoding::try_image(&v)
                    .map(|(_, img)| img)
                    .unwrap_or_else(|| Self::value_width(&v, &slicer.resolver)),
            };
            lane_widths.push(lane_width);
            max_lane = max_lane.max(lane_width);
        }
        if !matches!(max_lane, 4 | 8 | 16) {
            return None;
        }
        let width =
            if values.len() == 2 && max_lane == 8 && lane_widths[0] == 8 && lane_widths[1] == 4 {
                12
            } else {
                max_lane * values.len() as i32
            };
        Some((width, max_lane))
    }

    pub(crate) fn materialize_packed_insert_lanes(
        method: SemanticMethod,
        include_stores: bool,
        include_lane_reads: bool,
        hoist_host: bool,
    ) -> SemanticMethod {
        let mut assign_counts: IndexMap<i32, i32> = IndexMap::new();
        let mut single_defs: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut assigned_params: HashSet<i32> = HashSet::new();
        let mut disqualified: HashSet<i32> = HashSet::new();
        let mut next_local: i32 = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value: val } = &statement.kind {
                    match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            *assign_counts.entry(*id).or_insert(0) += 1;
                            single_defs.insert(*id, val.clone());
                        }
                        SemanticExpressionKind::Parameter { index, .. } => {
                            assigned_params.insert(*index);
                        }
                        _ => {}
                    }
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && *id < semantic_local_renumbering_base_slice()
                    {
                        next_local = next_local.max(*id + 1);
                    }
                    if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                        for captured in SemanticExpressionWalk::all(Some(&node)) {
                            if let SemanticExpressionKind::Local { id, .. } = &captured.kind {
                                disqualified.insert(*id);
                            }
                        }
                    } else if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
                        && matches!(&operand.kind, SemanticExpressionKind::Local { id: _, .. })
                        && (operator.to_ascii_lowercase().contains("addr")
                            || matches!(operator.as_ref(), "&" | "ref" | "out"))
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                            disqualified.insert(*id);
                        }
                    } else if let SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } = &node.kind
                        && !parameter_types.is_empty()
                    {
                        for (i, arg) in arguments.iter().enumerate() {
                            if i < parameter_types.len()
                                && matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                && let SemanticExpressionKind::Local { id, .. } = &arg.kind
                            {
                                disqualified.insert(*id);
                            }
                        }
                    }
                }
            }
        }
        let uncovered = super::definition_coverage::DefinitionCoverage::uncovered(&method);
        let mut pack_locals: HashSet<i32> = HashSet::new();
        for (id, count) in &assign_counts {
            if *count == 1
                && !uncovered.contains(id)
                && !disqualified.contains(id)
                && single_defs.get(id).is_some_and(|def| {
                    matches!(&def.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat"))
                })
            {
                pack_locals.insert(*id);
            }
        }
        if pack_locals.is_empty() {
            return method;
        }
        let mut referenced: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if include_stores
                    && matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if matches!(name.as_ref(), "store.compound" | "store.unknown"))
                    && let Some((store_values, _, _)) = Self::span_store_parts(statement)
                {
                    for store_val in &store_values {
                        if let SemanticExpressionKind::Local { id, .. } = &store_val.kind
                            && pack_locals.contains(id)
                        {
                            referenced.insert(*id);
                        }
                    }
                }
                if include_lane_reads {
                    for node in SemanticExpressionWalk::all_statement(statement) {
                        let is_lane_use = matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane") && arguments.len() == 2 && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if pack_locals.contains(id)) && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }));
                        let is_packed_use = matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "load.unknown" && arguments.len() == 2 && matches!(&arguments[0].ty, TypeConstraint::Float { width, .. } if *width >= 64) && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if pack_locals.contains(id)) && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }));
                        if is_lane_use || is_packed_use {
                            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                                &node.kind
                                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                            {
                                referenced.insert(*id);
                            }
                        }
                    }
                }
            }
        }
        if referenced.is_empty() {
            return method;
        }
        fn is_trivial_stable(
            expr: &Arc<SemanticExpression>,
            assign_counts: &IndexMap<i32, i32>,
            uncovered: &HashSet<i32>,
            disqualified: &HashSet<i32>,
            assigned_params: &HashSet<i32>,
        ) -> bool {
            match &expr.kind {
                SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } => name.as_ref() == "Default" && arguments.is_empty(),
                SemanticExpressionKind::Local { id, .. } => {
                    assign_counts.get(id).copied().unwrap_or(0) <= 1
                        && !uncovered.contains(id)
                        && !disqualified.contains(id)
                }
                SemanticExpressionKind::Parameter { index, .. } => !assigned_params.contains(index),
                _ => false,
            }
        }
        fn hoist_if_needed(
            expr: &Arc<SemanticExpression>,
            evidence: &EvidenceSet,
            hoisted: &mut Vec<SemanticStatement>,
            next_local: &mut i32,
            assign_counts: &IndexMap<i32, i32>,
            uncovered: &HashSet<i32>,
            disqualified: &HashSet<i32>,
            assigned_params: &HashSet<i32>,
        ) -> Arc<SemanticExpression> {
            if is_trivial_stable(
                expr,
                assign_counts,
                uncovered,
                disqualified,
                assigned_params,
            ) {
                return expr.clone();
            }
            let temp = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *next_local,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: expr.ty.clone(),
                evidence: expr.evidence.clone(),
            });
            *next_local += 1;
            hoisted.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: temp.clone(),
                    value: expr.clone(),
                },
                evidence: evidence.clone(),
            });
            temp
        }
        fn materialize_insert_tree(
            expr: &Arc<SemanticExpression>,
            evidence: &EvidenceSet,
            hoisted: &mut Vec<SemanticStatement>,
            next_local: &mut i32,
            hoist_host: bool,
            assign_counts: &IndexMap<i32, i32>,
            uncovered: &HashSet<i32>,
            disqualified: &HashSet<i32>,
            assigned_params: &HashSet<i32>,
        ) -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expr.kind
                && name.as_ref() == "insert.compound_part"
                && arguments.len() == 3
                && AccessPathFacts::try_integer(&arguments[1]).is_some()
            {
                let host = Arc::new(arguments[0].clone());
                let next_host = if matches!(&host.kind, SemanticExpressionKind::RuntimeIntrinsic { name: hn, .. } if matches!(hn.as_ref(), "insert.compound_part" | "arm64.lane_splat"))
                {
                    materialize_insert_tree(
                        &host,
                        evidence,
                        hoisted,
                        next_local,
                        hoist_host,
                        assign_counts,
                        uncovered,
                        disqualified,
                        assigned_params,
                    )
                } else if hoist_host {
                    hoist_if_needed(
                        &host,
                        evidence,
                        hoisted,
                        next_local,
                        assign_counts,
                        uncovered,
                        disqualified,
                        assigned_params,
                    )
                } else {
                    host.clone()
                };
                let inserted = Arc::new(arguments[2].clone());
                let next_inserted = hoist_if_needed(
                    &inserted,
                    evidence,
                    hoisted,
                    next_local,
                    assign_counts,
                    uncovered,
                    disqualified,
                    assigned_params,
                );
                if Arc::ptr_eq(&next_host, &host) && Arc::ptr_eq(&next_inserted, &inserted) {
                    return expr.clone();
                }
                let mut kind = expr.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind {
                    *a = Arc::from(vec![
                        (*next_host).clone(),
                        arguments[1].clone(),
                        (*next_inserted).clone(),
                    ]);
                }
                return Arc::new(SemanticExpression {
                    kind,
                    ty: expr.ty.clone(),
                    evidence: expr.evidence.clone(),
                });
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expr.kind
                && name.as_ref() == "arm64.lane_splat"
                && arguments.len() == 1
            {
                let scalar = Arc::new(arguments[0].clone());
                let next_scalar = hoist_if_needed(
                    &scalar,
                    evidence,
                    hoisted,
                    next_local,
                    assign_counts,
                    uncovered,
                    disqualified,
                    assigned_params,
                );
                if Arc::ptr_eq(&next_scalar, &scalar) {
                    return expr.clone();
                }
                let mut kind = expr.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind {
                    *a = Arc::from(vec![(*next_scalar).clone()]);
                }
                return Arc::new(SemanticExpression {
                    kind,
                    ty: expr.ty.clone(),
                    evidence: expr.evidence.clone(),
                });
            }
            expr.clone()
        }

        let mut any_changed = false;
        let mut new_blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut out_stmts: Vec<SemanticStatement> = Vec::new();
            let mut block_changed = false;
            for statement in block.statements.iter() {
                let mut handled = false;
                if let SemanticStatementKind::Assign { target, value: rhs } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && referenced.contains(id)
                {
                    let mut hoisted: Vec<SemanticStatement> = Vec::new();
                    let rewritten_rhs = materialize_insert_tree(
                        rhs,
                        &statement.evidence,
                        &mut hoisted,
                        &mut next_local,
                        hoist_host,
                        &assign_counts,
                        &uncovered,
                        &disqualified,
                        &assigned_params,
                    );
                    if !hoisted.is_empty() {
                        out_stmts.extend(hoisted);
                        out_stmts.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: rewritten_rhs,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        block_changed = true;
                        any_changed = true;
                        handled = true;
                    }
                }
                if !handled {
                    out_stmts.push(statement.clone());
                }
            }
            new_blocks.push(SemanticBlock {
                id: block.id,
                statements: if block_changed {
                    out_stmts.into()
                } else {
                    block.statements.clone()
                },
                exception_successors: block.exception_successors.clone(),
            });
        }
        if any_changed {
            Self::with_blocks(&method, new_blocks)
        } else {
            method
        }
    }

    pub(crate) fn container_of(target: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = target.clone();
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            current = receiver.clone();
        }
        current
    }

    pub(crate) fn root_local(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => Some(expression.clone()),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::root_local(receiver),
            _ => None,
        }
    }

    pub(crate) fn whole_container_read(
        expression: &Arc<SemanticExpression>,
        containers: &HashSet<i32>,
        resolver: &AccessPathResolver,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound" || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &arguments[0].ty else {
            return None;
        };
        if !containers.contains(id) {
            return None;
        }
        let offset_ok = arguments.len() == 1
            || (arguments.len() == 2 && AccessPathFacts::try_integer(&arguments[1]) == Some(0));
        if !offset_ok {
            return None;
        }
        let size = resolver.value_size(owner)?;
        let width = if *access_width == 0 {
            16
        } else {
            *access_width
        };
        if width < size {
            return None;
        }
        if !matches!(
            expression.ty,
            TypeConstraint::Unknown { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedValue { .. }
        ) {
            return None;
        }
        if let TypeConstraint::ManagedValue { ty: typed, .. } = &expression.ty
            && !same_type(Some(typed), Some(owner))
        {
            return None;
        }
        Some(Arc::new(arguments[0].clone()))
    }
}

fn parse_type_usage_name(name: &str) -> Option<(String, String)> {
    for prefix in ["metadata.type:", "typeof:"] {
        if let Some(payload) = name.strip_prefix(prefix) {
            if let Some(colon) = payload.find(':') {
                return Some((
                    payload[..colon].to_string(),
                    payload[colon + 1..].to_string(),
                ));
            }
            return None;
        }
    }
    None
}

fn semantic_local_renumbering_base_slice() -> i32 {
    khymics_core::ir::SemanticLocalRenumbering::NESTED_BASE
}

/// C# `ComputedStoreSlicer`（internal sealed class）。
pub struct ComputedStoreSlicer {
    facts: Arc<AccessPathFacts>,
    evaluator: AddressEvaluator,
    slicer: LaneSlicer,
    sites: IndexMap<i32, (i32, i32)>,
    blocks_by_id: IndexMap<i32, SemanticBlock>,
}

impl ComputedStoreSlicer {
    pub fn new(
        method: &SemanticMethod,
        lookup: Arc<dyn IInstanceFieldLookup>,
        memory: Option<Arc<dyn IConstantMemoryReader>>,
        outer_definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Self {
        let facts = Arc::new(AccessPathFacts::with_outer_definitions(
            method,
            Some(lookup.clone()),
            outer_definitions.cloned(),
        ));
        let evaluator = AddressEvaluator::new(facts.clone());
        let mut resolver =
            AccessPathResolver::new(lookup.clone(), Some(method.method.declaring_type.clone()));
        resolver.definition = Some(Arc::new({
            let f = facts.clone();
            move |id| f.single_definition(id)
        }));
        let mut slicer = LaneSlicer::new(
            lookup.clone(),
            resolver,
            method.method.declaring_type.clone(),
            Arc::new({
                let f = facts.clone();
                move |id| f.single_definition(id)
            }),
        );
        slicer.memory = memory;
        slicer.incoming_stack =
            super::incoming_stack_argument::IncomingStackArgumentFolding::try_incoming_stack_layout(
                method,
                None,
                Some(&*lookup),
            );
        let mut sites: IndexMap<i32, (i32, i32)> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && facts.assign_count(*id) == 1
                {
                    sites.insert(*id, (block.id, index as i32));
                }
            }
        }
        Self {
            facts,
            evaluator,
            slicer,
            sites,
            blocks_by_id: method.blocks.iter().map(|b| (b.id, b.clone())).collect(),
        }
    }

    pub fn unwritten(
        &mut self,
        store: &SemanticStatement,
        block: &SemanticBlock,
        index: i32,
        folded: &[SemanticStatement],
    ) -> Vec<String> {
        let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &store.kind else {
            return Vec::new();
        };
        if *access_width <= 0 {
            return Vec::new();
        }
        let Some((values, target, offset)) = AccessPathFolding::span_store_parts(store) else {
            return Vec::new();
        };
        if values.is_empty() {
            return Vec::new();
        }
        self.evaluator.use_site = Some((block.id, index));
        self.evaluator.statement = Some(store.clone());
        let result = (|| {
            let (address, _) = self.evaluator.evaluate_with_displacement(&target, offset);
            let Some(address) = address else {
                return self.from_target(store, block, index, folded);
            };
            let Some(segments) =
                self.slicer
                    .segments(&address, *access_width, &store.evidence, false)
            else {
                return self.from_target(store, block, index, folded);
            };
            let assigns: Vec<SemanticStatement> = folded
                .iter()
                .filter(|s| matches!(s.kind, SemanticStatementKind::Assign { .. }))
                .cloned()
                .collect();
            let mut missing: Vec<String> = Vec::new();
            let mut matched = false;
            for (container, owner, start, _skip, segment_width, is_static) in &segments {
                if *is_static {
                    return Vec::new();
                }
                if self.slicer.is_scalar_container(container) {
                    if assigns.iter().any(|assign| {
                        matches!(&assign.kind, SemanticStatementKind::Assign { target, .. } if super::semantic_definitions::SemanticDefinitions::structurally_equal(target, container))
                    }) {
                        matched = true;
                    } else {
                        missing.push(super::semantic_dump::SemanticDump::expression(
                            container,
                        ));
                    }
                    continue;
                }
                let Some(leaves) = self.slicer.leaves(owner, *start, *segment_width) else {
                    return Vec::new();
                };
                if leaves.is_empty() {
                    return Vec::new();
                }
                let written: Vec<String> = assigns
                    .iter()
                    .filter(|assign| {
                        segments.len() == 1
                            || matches!(&assign.kind, SemanticStatementKind::Assign { target, .. } if super::semantic_definitions::SemanticDefinitions::structurally_equal(&AccessPathFolding::container_of(target), container))
                    })
                    .filter_map(|assign| match &assign.kind {
                        SemanticStatementKind::Assign { target, .. } => {
                            let names = field_names(target);
                            if names.is_empty() { None } else { Some(names) }
                        }
                        _ => None,
                    })
                    .collect();
                for leaf in &leaves {
                    let name = leaf
                        .path
                        .iter()
                        .map(|b| b.key.name.as_ref())
                        .collect::<Vec<_>>()
                        .join(".");
                    if written.iter().any(|w| {
                        w == &name
                            || name.starts_with(&format!("{w}."))
                            || w.starts_with(&format!("{name}."))
                    }) {
                        matched = true;
                    } else if !self.overwritten(block, index, container, leaf, &name) {
                        missing.push(if segments.len() == 1 {
                            name
                        } else {
                            format!(
                                "{}.{}",
                                super::semantic_dump::SemanticDump::expression(container),
                                name
                            )
                        });
                    }
                }
            }
            if matched { missing } else { Vec::new() }
        })();
        self.slicer.fired.clear();
        self.evaluator.use_site = None;
        self.evaluator.statement = None;
        result
    }

    fn from_target(
        &mut self,
        store: &SemanticStatement,
        block: &SemanticBlock,
        index: i32,
        folded: &[SemanticStatement],
    ) -> Vec<String> {
        let targets: Vec<Option<Arc<SemanticExpression>>> = folded
            .iter()
            .map(|stmt| match &stmt.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Field { .. } => Some(target.clone()),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        if targets.is_empty() || targets.iter().any(|t| t.is_none()) {
            return Vec::new();
        }
        let mut container: Option<Arc<SemanticExpression>> = None;
        let mut owner: Option<TypeKey> = None;
        let mut start: Option<i64> = None;
        for written in targets.iter().flatten() {
            let Some((at, holder, held)) = self.start_in_container(written) else {
                return Vec::new();
            };
            if container.is_some_and(|c| {
                !super::semantic_definitions::SemanticDefinitions::structurally_equal(&c, &at)
            }) {
                return Vec::new();
            }
            container = Some(at);
            owner = Some(held);
            start = Some(start.map_or(holder, |earlier| earlier.min(holder)));
        }
        let (Some(container), Some(owner), Some(first)) = (container, owner, start) else {
            return Vec::new();
        };
        let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &store.kind else {
            return Vec::new();
        };
        let Some(leaves) = self
            .slicer
            .leaves(&owner, first, *access_width)
            .filter(|l| !l.is_empty())
        else {
            return Vec::new();
        };
        let names: Vec<String> = targets.iter().flatten().map(|w| field_names(w)).collect();
        let mut missing = Vec::new();
        for leaf in &leaves {
            let name = leaf
                .path
                .iter()
                .map(|b| b.key.name.as_ref())
                .collect::<Vec<_>>()
                .join(".");
            if !names.iter().any(|w| {
                w == &name
                    || name.starts_with(&format!("{w}."))
                    || w.starts_with(&format!("{name}."))
            }) && !self.overwritten(block, index, &container, leaf, &name)
            {
                missing.push(name);
            }
        }
        missing
    }

    fn start_in_container(
        &self,
        written: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64, TypeKey)> {
        let mut chain: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut current = Some(written.clone());
        while let Some(expr) = current {
            if let SemanticExpressionKind::Field { receiver, .. } = &expr.kind {
                chain.insert(0, expr.clone());
                current = receiver.clone();
            } else {
                current = Some(expr.clone());
                break;
            }
        }
        let container = current?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = &container.ty else {
            return None;
        };
        let owner = owner.clone();
        let mut start: i64 = 0;
        let mut parent = owner.clone();
        for field in &chain {
            let SemanticExpressionKind::Field { key, .. } = &field.kind else {
                return None;
            };
            let Some(step) = self.slicer.offset_of(&parent, &key.name) else {
                return None;
            };
            start += step;
            if let TypeConstraint::ManagedValue { ty: inner, .. } = &field.ty {
                parent = inner.clone();
            }
        }
        Some((container, start, owner))
    }

    fn overwritten(
        &mut self,
        block_in: &SemanticBlock,
        index_in: i32,
        container: &Arc<SemanticExpression>,
        leaf: &SliceLeaf,
        name: &str,
    ) -> bool {
        let local = matches!(&container.kind, SemanticExpressionKind::Local { .. })
            && matches!(container.ty, TypeConstraint::ManagedValue { .. });
        let first = leaf.path.first().map(|b| b.key.clone());
        let mut visited: HashSet<i32> = HashSet::from([block_in.id]);
        let mut block = block_in.clone();
        let mut next = index_in + 1;
        loop {
            if next as usize >= block.statements.len() {
                return false;
            }
            if let SemanticStatementKind::Branch { target_block: goes } =
                &block.statements[next as usize].kind
            {
                if !visited.insert(*goes) {
                    return false;
                }
                let Some(following) = self.blocks_by_id.get(goes).cloned() else {
                    return false;
                };
                block = following;
                next = 0;
                continue;
            }
            let shared = !local || !block.exception_successors.is_empty();
            let statement = block.statements[next as usize].clone();
            if let SemanticStatementKind::Expression { value } = &statement.kind
                && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "il2cpp.write_barrier" | "il2cpp.memory_barrier"))
            {
                next += 1;
                continue;
            }
            let read_exprs: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::StoreIntrinsic { access_width, .. } if *access_width > 0 => {
                    match AccessPathFolding::span_store_parts(&statement) {
                        Some((values, target, offset)) if !values.is_empty() => {
                            self.evaluator.use_site = Some((block.id, next));
                            self.evaluator.statement = Some(statement.clone());
                            let evaluated =
                                self.evaluator.evaluate_with_displacement(&target, offset).0;
                            let covered = evaluated.is_some_and(|addr| {
                                self.slicer
                                    .container(&addr, *access_width, &statement.evidence, false)
                                    .is_some_and(|(other, _, seg_start)| {
                                        super::semantic_definitions::SemanticDefinitions::structurally_equal(&other, container)
                                            && seg_start <= leaf.offset
                                            && leaf.offset + leaf.width as i64
                                                <= seg_start + *access_width as i64
                                    })
                            });
                            if covered {
                                return true;
                            }
                            values
                        }
                        _ => SemanticExpressionWalk::roots(&statement),
                    }
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Field { .. })
                        && field_root(target).is_some_and(|root| {
                            super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                &root, container,
                            )
                        }) =>
                {
                    let names = field_names(target);
                    if names == name || name.starts_with(&format!("{names}.")) {
                        return true;
                    }
                    vec![value.clone()]
                }
                _ => SemanticExpressionWalk::roots(&statement),
            };
            for expression in read_exprs
                .iter()
                .flat_map(|e| SemanticExpressionWalk::all(Some(e)))
            {
                if super::semantic_definitions::SemanticDefinitions::structurally_equal(
                    &expression,
                    container,
                ) || (shared
                    && (matches!(&expression.kind, SemanticExpressionKind::Call { inlined_accessor, .. } if *inlined_accessor == khymics_core::ir::InlinedAccessorKind::None)
                        || matches!(
                            expression.kind,
                            SemanticExpressionKind::NewObject { .. }
                                | SemanticExpressionKind::Await { .. }
                        )
                        || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call.") || matches!(name.as_ref(), "load.unknown" | "load.compound"))))
                    || (!local
                        && matches!(&expression.kind, SemanticExpressionKind::Field { key, .. } if Some(key) == first.as_ref()))
                {
                    return false;
                }
            }
            next += 1;
        }
    }

    pub fn slice(
        &mut self,
        store: &SemanticStatement,
        block: &SemanticBlock,
        index: i32,
        landed: Option<Arc<SemanticExpression>>,
    ) -> Option<Vec<SemanticStatement>> {
        self.evaluator.use_site = Some((block.id, index));
        self.evaluator.statement = Some(store.clone());
        self.slicer.position = Some(SlicePosition {
            block: block.clone(),
            index,
            sites: self.sites.clone(),
            facts: self.facts.clone(),
        });
        self.slicer.evaluator = Some(AddressEvaluator::new(self.facts.clone()));
        let result = AccessPathFolding::sliced_store(
            store,
            &mut self.evaluator,
            &mut self.slicer,
            true,
            landed,
            None,
        );
        self.slicer.fired.clear();
        self.evaluator.use_site = None;
        self.evaluator.statement = None;
        result
    }

    pub fn whole(
        &mut self,
        store: &SemanticStatement,
        block: &SemanticBlock,
        index: i32,
        landed: Option<Arc<SemanticExpression>>,
        landed_offset: Option<i64>,
    ) -> (Option<Vec<SemanticStatement>>, bool, i32) {
        self.evaluator.use_site = Some((block.id, index));
        self.evaluator.statement = Some(store.clone());
        self.slicer.position = Some(SlicePosition {
            block: block.clone(),
            index,
            sites: self.sites.clone(),
            facts: self.facts.clone(),
        });
        self.slicer.evaluator = Some(AddressEvaluator::new(self.facts.clone()));
        let (sliced, all_zero, resolved_width) = AccessPathFolding::sliced_store_full(
            store,
            &mut self.evaluator,
            &mut self.slicer,
            false,
            landed,
            landed_offset,
        );
        let result = if self.slicer.snapshots.is_empty() {
            sliced
        } else {
            self.slicer.snapshots.clear();
            None
        };
        self.slicer.fired.clear();
        self.evaluator.use_site = None;
        self.evaluator.statement = None;
        (result, all_zero, resolved_width)
    }
}

fn field_root(field: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let mut current = field.clone();
    loop {
        match &current.kind {
            SemanticExpressionKind::Field {
                receiver: Some(r), ..
            } => current = r.clone(),
            SemanticExpressionKind::Field { receiver: None, .. } => return Some(current),
            _ => return Some(current),
        }
    }
}

fn field_names(expression: &Arc<SemanticExpression>) -> String {
    match &expression.kind {
        SemanticExpressionKind::Field {
            receiver: Some(parent),
            key,
            ..
        } => {
            let parent_names = field_names(parent);
            if parent_names.is_empty() {
                key.name.to_string()
            } else {
                format!("{parent_names}.{}", key.name)
            }
        }
        SemanticExpressionKind::Field { key, .. } => key.name.to_string(),
        _ => String::new(),
    }
}
