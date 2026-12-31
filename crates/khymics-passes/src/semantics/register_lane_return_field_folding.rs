//! Port of `Khymics.Decompiler/Semantics/RegisterLaneReturnFieldFolding.cs`.
//!
//! 两寄存器值（9–16 字节非 HFA 值类型）的 lane 链
//! `insert.register_lane(insert.register_lane(Default(T), 0, a), 1, b)`：
//! return 处、按值交出的实参/赋值处都按字段拆回 `t = default; t.f = …` 的构造
//! （`construct_from_lanes`），两格正好是同一颗 T 的两个寄存器字时直接还原为那颗值
//! （`RegisterValueConstructionFolding::whole_of_lane_pair`）。
//!
//! `FoldConstructedLanes`（PackProof 家族）、`FoldSingleRegisterBitfields`（位域返回）、
//! return 两格、字节字段抽取与内嵌 lane 链均已移植。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::aapcs64_models::Aapcs64Type;

use super::hfa_return_use_folding::HfaReturnUseFolding;
use super::register_lanes::{INSERT, LANE_BYTES, LOAD};
use super::register_value_construction_folding::RegisterValueConstructionFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, IInstanceFieldLookup, InstanceFieldBinding, is_two_register_aggregate,
};
use super::semantic_value_stability::SemanticValueStability;
use super::value_type_reconstruct_folding::ValueTypeReconstructFolding;

const BITFIELD_INSERT: &str = "arm64.bfi";

#[derive(Debug)]
pub struct RegisterLaneReturnFieldFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct RegisterLaneReturnFieldFolding;

/// 判一条 lane 链是不是某颗值的两寄存器打包要用到的事实：布局、ABI、所在方法、单赋值定义表。
struct PackProof<'a> {
    lookup: &'a dyn IInstanceFieldLookup,
    abi: &'a dyn AbiLayoutClassifier,
    context: TypeKey,
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
}

impl PackProof<'_> {
    /// `chain` 的两格就是 `candidate` 的字节。
    fn holds(
        &self,
        chain: &Arc<SemanticExpression>,
        candidate: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        constructed_by: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        let declared = TypeConstraint::ManagedValue {
            ty: type_key.clone(),
            evidence: chain.evidence.clone(),
        };
        let Some(lanes) = RegisterLaneReturnFieldFolding::try_lanes(chain, &declared) else {
            return false;
        };
        if let (Some(low), Some(high)) = (&lanes[0], &lanes[1])
            && let Some(whole) = RegisterValueConstructionFolding::whole_of_lane_pair(
                low,
                high,
                type_key,
                self.lookup,
                &self.context,
            )
            && RegisterLaneReturnFieldFolding::same_receiver(&whole, candidate)
        {
            return true;
        }
        let Some(mut pieces) = RegisterLaneReturnFieldFolding::try_field_assignments(
            &lanes,
            type_key,
            &self.context,
            &self.definitions,
            self.lookup,
            self.abi,
        ) else {
            return false;
        };
        if let Some(source) =
            RegisterLaneReturnFieldFolding::try_copy_through(&pieces, &self.definitions)
            && RegisterLaneReturnFieldFolding::same_receiver(&source, candidate)
        {
            return true;
        }
        let Some(created) = constructed_by else {
            return false;
        };
        let SemanticExpressionKind::NewObject {
            arguments: created_args,
            members,
            collection_items,
            ..
        } = &created.kind
        else {
            return false;
        };
        if !members.is_empty() || !collection_items.is_empty() || created_args.len() != pieces.len()
        {
            return false;
        }
        pieces.sort_by_key(|piece| piece.offset);
        pieces
            .iter()
            .zip(created_args.iter())
            .all(|(piece, argument)| {
                SemanticDefinitions::structurally_equal(&piece.value, &Arc::new(argument.clone()))
            })
    }
}

#[derive(Clone)]
struct Piece {
    offset: i32,
    width: Option<i32>,
    value: Arc<SemanticExpression>,
}

#[derive(Clone)]
struct FieldPiece {
    offset: i32,
    field: InstanceFieldBinding,
    value: Arc<SemanticExpression>,
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

impl RegisterLaneReturnFieldFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> RegisterLaneReturnFieldFoldingResult {
        let (Some(lookup), Some(abi)) = (lookup, abi) else {
            return RegisterLaneReturnFieldFoldingResult { method, folded: 0 };
        };
        let folded = Cell::new(0i32);
        let proof = PackProof {
            lookup,
            abi,
            context: method.method.declaring_type.clone(),
            definitions: SemanticDefinitions::collect(&method),
        };
        let mut next = Self::fold_constructed_lanes(method.clone(), &proof, &folded);
        if let Some((owner, return_type)) = Self::try_value_return_owner(&next.return_type) {
            let layout = abi.try_classify_value_type_return(&return_type);
            if is_two_register_aggregate(layout.as_ref()) {
                next = Self::fold_return_lanes(next, &owner, &return_type, lookup, abi, &folded);
            } else if Self::is_single_register_integer(layout.as_ref()) {
                next = Self::fold_byte_field_extracts(next, lookup, abi, &folded);
                next = Self::fold_single_register_bitfields(
                    next,
                    &owner,
                    &return_type,
                    lookup,
                    abi,
                    &folded,
                );
            }
        }
        next = Self::fold_embedded_lanes(next, lookup, abi, &folded);

        if folded.get() == 0 {
            RegisterLaneReturnFieldFoldingResult { method, folded: 0 }
        } else {
            RegisterLaneReturnFieldFoldingResult {
                method: next,
                folded: folded.get(),
            }
        }
    }

    /// 两格的值按字段偏移拆成对 `target` 的构造（`t = default; t.a = …; t.b = …`）。
    /// 两格都是 0 就是 `default(T)`；有一段字节对不上字段就给不出（null）。
    #[allow(clippy::too_many_arguments)]
    pub fn construct_from_lanes(
        low: &SemanticExpression,
        high: &SemanticExpression,
        target: &SemanticExpression,
        type_constraint: &TypeConstraint,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        abi: &dyn AbiLayoutClassifier,
        evidence: &EvidenceSet,
    ) -> Option<Arc<[SemanticStatement]>> {
        let TypeConstraint::ManagedValue { ty: owner, .. } = type_constraint else {
            return None;
        };
        let target_arc = Arc::new(target.clone());
        let cleared = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target_arc.clone(),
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
                    ty: type_constraint.clone(),
                    evidence: evidence.clone(),
                }),
            },
            evidence: evidence.clone(),
        };
        if SemanticConstants::try_int64(low) == Some(0)
            && SemanticConstants::try_int64(high) == Some(0)
        {
            return Some(Arc::from(vec![cleared]));
        }

        let lanes = [Some(Arc::new(low.clone())), Some(Arc::new(high.clone()))];
        let mut pieces =
            Self::try_field_assignments(&lanes, owner, context, definitions, lookup, abi)?;

        let mut out: Vec<SemanticStatement> = vec![cleared];
        pieces.sort_by_key(|piece| piece.offset);
        for piece in &pieces {
            out.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: piece.field.key.clone(),
                            receiver: Some(target_arc.clone()),
                            is_static: false,
                        },
                        ty: piece.field.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                    value: piece.value.clone(),
                },
                evidence: evidence.clone(),
            });
        }
        Some(Arc::from(out))
    }

    fn is_single_register_integer(layout: Option<&Aapcs64Type>) -> bool {
        // Delegates to the canonical frontend port (see khymics-frontend).
        khymics_frontend::metadata::value_type_abi_layout::is_single_register_integer(layout)
    }

    fn try_value_return_owner(ty: &TypeConstraint) -> Option<(TypeKey, TypeConstraint)> {
        match ty {
            TypeConstraint::ManagedValue { .. } => {
                let TypeConstraint::ManagedValue { ty: owner, .. } = ty else {
                    unreachable!()
                };
                Some((owner.clone(), ty.clone()))
            }
            TypeConstraint::Enum {
                ty: key, evidence, ..
            } => Some((
                key.clone(),
                TypeConstraint::ManagedValue {
                    ty: key.clone(),
                    evidence: evidence.clone(),
                },
            )),
            _ => None,
        }
    }

    fn try_value_type_key(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::Enum { ty: key, .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// `insert.register_lane` 链，种子必须是 T 的 Default / Uninitialized；后插覆盖先插。
    /// 返回 [lane0, lane1]（槽可缺）。
    fn try_lanes(
        expression: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
    ) -> Option<[Option<Arc<SemanticExpression>>; 2]> {
        let TypeConstraint::ManagedValue { ty: return_key, .. } = return_type else {
            return None;
        };
        let mut lanes: [Option<Arc<SemanticExpression>>; 2] = [None, None];
        let mut seen = [false; 2];
        let mut inserted = 0;
        let mut current = expression.clone();
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        {
            if name.as_ref() != INSERT || arguments.len() != 3 {
                break;
            }
            let Some(lane) =
                SemanticConstants::try_int64(&arguments[1]).filter(|l| matches!(l, 0 | 1))
            else {
                break;
            };
            if !seen[lane as usize] {
                lanes[lane as usize] = Some(Arc::new(arguments[2].clone()));
                seen[lane as usize] = true;
            }
            inserted += 1;
            current = Arc::new(arguments[0].clone());
        }
        if inserted == 0 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "Default" | "Uninitialized") || !arguments.is_empty() {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: seed_type, .. } = &current.ty else {
            return None;
        };
        TypeKey::same_definition(seed_type, return_key).then_some(lanes)
    }

    fn lane_seed_type(chain: &Arc<SemanticExpression>) -> Option<TypeConstraint> {
        let mut current = chain.clone();
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        {
            if name.as_ref() != INSERT || arguments.is_empty() {
                break;
            }
            current = Arc::new(arguments[0].clone());
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "Default" | "Uninitialized") || !arguments.is_empty() {
            return None;
        }
        matches!(&current.ty, TypeConstraint::ManagedValue { .. }).then(|| current.ty.clone())
    }

    fn try_field_assignments(
        lanes: &[Option<Arc<SemanticExpression>>; 2],
        owner: &TypeKey,
        context: &TypeKey,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<Vec<FieldPiece>> {
        let mut pieces: Vec<Piece> = Vec::new();
        for (lane, value) in lanes.iter().enumerate() {
            let Some(value) = value else {
                continue;
            };
            if matches!(&value.kind, SemanticExpressionKind::Unknown { .. })
                || !Self::try_pieces(
                    value,
                    (lane * LANE_BYTES as usize) as i32,
                    0,
                    LANE_BYTES,
                    owner,
                    context,
                    definitions,
                    lookup,
                    abi,
                    &mut pieces,
                )
            {
                return None;
            }
        }
        if pieces.is_empty() {
            return None;
        }

        let mut assignments: Vec<FieldPiece> = Vec::new();
        for piece in &pieces {
            let Some(binding) =
                lookup.find_instance_field(owner, piece.offset as i64, Some(context))
            else {
                // 这段字节没有字段：只有写进去的是零才是 padding。
                if SemanticConstants::try_int64(&piece.value) == Some(0) {
                    continue;
                }
                return None;
            };
            let Some(field_bytes) = Self::field_bytes(&binding.ty, abi) else {
                return None;
            };
            // 整格寄存器值落在比它窄的整数字段上、字段后到格尾都是填充：字段就是低几个字节。
            let narrowed = piece.width.is_some_and(|width| width > field_bytes);
            if narrowed {
                let width = piece.width.expect("checked above");
                let type_ok =
                    (matches!(&piece.value.ty, TypeConstraint::Integer { width: 64, .. })
                        || matches!(&piece.value.ty, TypeConstraint::Unknown { .. }))
                        && matches!(
                            &binding.ty,
                            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                        )
                        && Self::spare_bytes(
                            owner,
                            piece.offset + field_bytes,
                            piece.offset + width,
                            context,
                            lookup,
                        );
                if !type_ok {
                    return None;
                }
            }
            // 取低几个字节写成到字段类型的转换。
            let value = if narrowed {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: piece.value.clone(),
                    },
                    ty: binding.ty.clone(),
                    evidence: piece.value.evidence.clone(),
                })
            } else {
                piece.value.clone()
            };
            assignments.push(FieldPiece {
                offset: piece.offset,
                field: binding,
                value,
            });
        }

        let mut offsets: HashSet<i32> = HashSet::new();
        let distinct = assignments.iter().all(|item| offsets.insert(item.offset));
        (distinct && !assignments.is_empty()).then_some(assignments)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_pieces(
        value: &Arc<SemanticExpression>,
        lane_offset: i32,
        start: i32,
        length: i32,
        owner: &TypeKey,
        context: &TypeKey,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        abi: &dyn AbiLayoutClassifier,
        pieces: &mut Vec<Piece>,
    ) -> bool {
        let current = if matches!(&value.kind, SemanticExpressionKind::Local { .. }) {
            SemanticDefinitions::deref(value, definitions)
        } else {
            value.clone()
        };
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == BITFIELD_INSERT
            && arguments.len() == 4
        {
            if let (Some(lsb), Some(width)) = (
                SemanticConstants::try_int64(&arguments[2]),
                SemanticConstants::try_int64(&arguments[3]),
            ) && lsb % 8 == 0
                && width % 8 == 0
                && width > 0
                && lsb + width <= LANE_BYTES as i64 * 8
            {
                let insert_start = (lsb / 8) as i32;
                let insert_length = (width / 8) as i32;
                // 只认「插在拥有区间尾部」的形状。
                if insert_start < start || insert_start + insert_length != start + length {
                    return false;
                }
                pieces.push(Piece {
                    offset: lane_offset + insert_start,
                    width: Some(insert_length),
                    value: Arc::new(arguments[1].clone()),
                });
                return insert_start == start
                    || Self::try_pieces(
                        &Arc::new(arguments[0].clone()),
                        lane_offset,
                        start,
                        insert_start - start,
                        owner,
                        context,
                        definitions,
                        lookup,
                        abi,
                        pieces,
                    );
            }
            return false;
        }

        if start != 0 {
            return false;
        }

        if matches!(&current.kind, SemanticExpressionKind::Constant { .. })
            && let Some(packed) = Self::try_lane_bits(&current)
            && Self::try_split_packed_constant(
                packed,
                length,
                lane_offset,
                owner,
                context,
                &current,
                lookup,
                abi,
                pieces,
            )
        {
            return true;
        }

        let bytes = Self::value_bytes(&current.ty, abi);
        // 整颗 T 被 mov 进一个 8 字节 lane：逐字段读出来。
        if let Some(whole) = bytes
            && whole > length
            && let TypeConstraint::ManagedValue { ty: value_type, .. } = &current.ty
            && TypeKey::same_definition(value_type, owner)
        {
            // 从前一格伸进来的字段：这一格开头说不清。
            let mut probe = lane_offset - 1;
            while probe >= 0 && probe > lane_offset - LANE_BYTES {
                if let Some(before) = lookup.find_instance_field(owner, probe as i64, Some(context))
                {
                    match Self::field_bytes(&before.ty, abi) {
                        Some(before_bytes) if probe + before_bytes <= lane_offset => {}
                        _ => return false,
                    }
                    break;
                }
                probe -= 1;
            }

            let end = lane_offset + length;
            let mut found: Vec<Piece> = Vec::new();
            let mut cursor = lane_offset;
            while cursor < end {
                let Some(member) = lookup.find_instance_field(owner, cursor as i64, Some(context))
                else {
                    cursor += 1;
                    continue;
                };
                let Some(size) = Self::field_bytes(&member.ty, abi) else {
                    return false;
                };
                if size <= 0 || cursor + size > end {
                    return false;
                }
                found.push(Piece {
                    offset: cursor,
                    width: Some(size),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: member.key.clone(),
                            receiver: Some(value.clone()),
                            is_static: false,
                        },
                        ty: member.ty.clone(),
                        evidence: value.evidence.clone(),
                    }),
                });
                cursor += size;
            }
            if found.is_empty() {
                return false;
            }
            pieces.extend(found);
            return true;
        }

        if let Some(known) = bytes
            && known > length
        {
            return false;
        }

        pieces.push(Piece {
            offset: lane_offset,
            width: Some(bytes.unwrap_or(length)),
            value: value.clone(),
        });
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn try_split_packed_constant(
        bits: i64,
        length: i32,
        lane_offset: i32,
        owner: &TypeKey,
        context: &TypeKey,
        seed: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        abi: &dyn AbiLayoutClassifier,
        pieces: &mut Vec<Piece>,
    ) -> bool {
        if !matches!(length, 4 | 8) {
            return false;
        }
        let mut cursor = 0;
        let mut produced = 0;
        while cursor < length {
            let binding =
                lookup.find_instance_field(owner, (lane_offset + cursor) as i64, Some(context));
            let size = binding
                .as_ref()
                .and_then(|binding| Self::field_bytes(&binding.ty, abi))
                .filter(|size| *size > 0);
            let Some(size) = size else {
                if ((bits >> (cursor * 8)) & 0xFF) != 0 {
                    return false;
                }
                cursor += 1;
                continue;
            };
            if cursor + size > length {
                return false;
            }
            let binding = binding.expect("checked above");
            let slice = if size >= 8 {
                bits
            } else {
                (bits >> (cursor * 8)) & ((1i64 << (size * 8)) - 1)
            };
            if slice != 0 {
                let Some(constant) =
                    Self::try_packed_field_constant(&binding.ty, slice, &seed.evidence)
                else {
                    return false;
                };
                pieces.push(Piece {
                    offset: lane_offset + cursor,
                    width: Some(size),
                    value: constant,
                });
                produced += 1;
            }
            cursor += size;
        }
        if produced > 0 {
            return true;
        }
        bits == 0
    }

    fn try_lane_bits(constant: &Arc<SemanticExpression>) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return None;
        };
        match value {
            ConstValue::F32(single) => Some(single.to_bits() as i64),
            ConstValue::F64(real) => Some(real.to_bits() as i64),
            _ => SemanticConstants::try_int64(constant),
        }
    }

    fn try_packed_field_constant(
        ty: &TypeConstraint,
        bits: i64,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let is_bool = matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Boolean");
        if is_bool {
            if !matches!(bits, 0 | 1) {
                return None;
            }
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(bits != 0),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        let is_single = matches!(ty, TypeConstraint::Float { width: 32, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Single");
        if is_single {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(f32::from_bits(bits as i32 as u32)),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        let is_double = matches!(ty, TypeConstraint::Float { width: 64, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Double");
        if is_double {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F64(f64::from_bits(bits as u64)),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        if matches!(
            ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(bits),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        None
    }

    fn spare_bytes(
        owner: &TypeKey,
        start: i32,
        end: i32,
        context: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        let size = lookup.unboxed_instance_size(owner, Some(context));
        let mut offset = start;
        while offset < end {
            if size.is_some_and(|total| offset >= total) {
                return true;
            }
            if lookup
                .find_instance_field(owner, offset as i64, Some(context))
                .is_some()
            {
                return false;
            }
            offset += 1;
        }
        true
    }

    fn field_bytes(ty: &TypeConstraint, abi: &dyn AbiLayoutClassifier) -> Option<i32> {
        Self::storage_bytes(ty)
            .or_else(|| Self::value_bytes(ty, abi))
            .or_else(|| matches!(ty, TypeConstraint::NativePointer { .. }).then_some(LANE_BYTES))
    }

    fn value_bytes(ty: &TypeConstraint, abi: &dyn AbiLayoutClassifier) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
            TypeConstraint::Float { width, .. } if *width > 0 => Some((*width / 8).max(1)),
            TypeConstraint::ManagedReference { .. } => Some(LANE_BYTES),
            TypeConstraint::ManagedValue { .. } => abi
                .try_classify_value_type_return(ty)
                .map(|layout| layout.size),
            _ => None,
        }
    }

    fn storage_bytes(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
            TypeConstraint::Float { width, .. } if *width > 0 => Some((*width / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => Self::storage_bytes(underlying),
            TypeConstraint::ManagedValue { ty: key, .. } if key.namespace.as_ref() == "System" => {
                match key.name.as_ref() {
                    "Boolean" | "Byte" | "SByte" => Some(1),
                    "Int16" | "UInt16" | "Char" => Some(2),
                    "Int32" | "UInt32" | "Single" => Some(4),
                    "Int64" | "UInt64" | "Double" | "IntPtr" | "UIntPtr" => Some(8),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn fold_return_lanes(
        method: SemanticMethod,
        owner: &TypeKey,
        return_type: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        abi: &dyn AbiLayoutClassifier,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let stability = SemanticValueStability::new(&method);
        let next_local = Cell::new(HfaReturnUseFolding::next_local_id(&method));
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut output: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (position, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Return {
                    value: Some(returned),
                } = &statement.kind
                else {
                    output.push(statement.clone());
                    continue;
                };

                // 两格正好是同一颗 T 的第 0、1 个寄存器字：返回的就是那颗 T。
                if let Some(lanes) = Self::try_lanes(returned, return_type)
                    && let (Some(pair_low), Some(pair_high)) = (&lanes[0], &lanes[1])
                {
                    let snapshot: Definitions = {
                        let stable = stability.copyable_definitions_at(
                            &definitions,
                            block.id,
                            position as i32,
                        );
                        stable
                            .keys()
                            .iter()
                            .filter_map(|id| stable.get(*id).map(|value| (*id, value)))
                            .collect()
                    };
                    if let Some(whole) =
                        RegisterValueConstructionFolding::whole_of_lane_pair_with_definitions(
                            pair_low,
                            pair_high,
                            owner,
                            lookup,
                            &method.method.declaring_type,
                            &snapshot,
                        )
                    {
                        output.push(SemanticStatement {
                            kind: SemanticStatementKind::Return { value: Some(whole) },
                            evidence: statement.evidence.clone(),
                        });
                        changed = true;
                        folded.set(folded.get() + 1);
                        continue;
                    }
                }

                // `ldp x0, x1, [&X]` 把一颗 T 的两个寄存器字原样搬进返回寄存器。
                if let Some(lanes) = Self::try_lanes(returned, return_type)
                    && let Some(source) = Self::word_copy_source(&lanes, &definitions, owner)
                {
                    output.push(SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(source),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    folded.set(folded.get() + 1);
                    continue;
                }

                // 两个寄存器字都是 0：返回全零的 T。
                if let Some(lanes) = Self::try_lanes(returned, return_type)
                    && lanes.iter().all(|lane| {
                        lane.as_ref()
                            .is_some_and(|lane| SemanticConstants::try_int64(lane) == Some(0))
                    })
                {
                    output.push(SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(Arc::new(SemanticExpression {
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
                                ty: return_type.clone(),
                                evidence: statement.evidence.clone(),
                            })),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    folded.set(folded.get() + 1);
                    continue;
                }

                if let Some(lanes) = Self::try_lanes(returned, return_type)
                    && let Some(mut pieces) = Self::try_field_assignments(
                        &lanes,
                        owner,
                        &method.method.declaring_type,
                        &definitions,
                        lookup,
                        abi,
                    )
                {
                    // 两个 lane 都是同一颗 T 的字段：源码就是 return 那颗值。
                    if let Some(source) = Self::try_copy_through(&pieces, &definitions) {
                        output.push(SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(source),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        changed = true;
                        folded.set(folded.get() + 1);
                        continue;
                    }

                    let temporary = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next_local.get(),
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: return_type.clone(),
                        evidence: statement.evidence.clone(),
                    });
                    next_local.set(next_local.get() + 1);
                    output.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: temporary.clone(),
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
                                ty: return_type.clone(),
                                evidence: statement.evidence.clone(),
                            }),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    pieces.sort_by_key(|piece| piece.offset);
                    for piece in &pieces {
                        output.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Field {
                                        key: piece.field.key.clone(),
                                        receiver: Some(temporary.clone()),
                                        is_static: false,
                                    },
                                    ty: piece.field.ty.clone(),
                                    evidence: statement.evidence.clone(),
                                }),
                                value: piece.value.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    output.push(SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(temporary),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    folded.set(folded.get() + 1);
                    continue;
                }

                output.push(statement.clone());
            }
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
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn fold_byte_field_extracts(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        abi: &dyn AbiLayoutClassifier,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let context = method.method.declaring_type.clone();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    let Some((packed, offset)) = Self::try_byte_field_shift(&expression) else {
                        return expression.clone();
                    };
                    let Some(owner) = Self::try_value_type_key(&packed.ty) else {
                        return expression.clone();
                    };
                    let Some(field) =
                        lookup.find_instance_field(&owner, offset as i64, Some(&context))
                    else {
                        return expression.clone();
                    };
                    let Some(field_bytes) = Self::field_bytes(&field.ty, abi) else {
                        return expression.clone();
                    };
                    if field_bytes < 1 {
                        return expression.clone();
                    }
                    folded.set(folded.get() + 1);
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: field.key.clone(),
                            receiver: Some(packed),
                            is_static: false,
                        },
                        ty: field.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                });
                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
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
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn try_byte_field_shift(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">>u" | ">>") {
            return None;
        }
        let bits = SemanticConstants::try_int64(right)?;
        if bits < 8 || bits % 8 != 0 {
            return None;
        }
        Some((left.clone(), (bits / 8) as i32))
    }

    fn fold_embedded_lanes(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        abi: &dyn AbiLayoutClassifier,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let stability = SemanticValueStability::new(&method);
        let next_local = Cell::new(HfaReturnUseFolding::next_local_id(&method));
        let context = method.method.declaring_type.clone();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut output: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let mut current = statement.clone();
                let chains: Vec<Arc<SemanticExpression>> =
                    SemanticExpressionWalk::all_statement(&current)
                        .into_iter()
                        .filter(|item| {
                            matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == INSERT)
                        })
                        .collect();
                for chain in &chains {
                    // 只收最外层那一节；return 的整颗由 FoldReturnLanes 收。
                    let still_present =
                        SemanticExpressionWalk::all_statement(&current)
                            .iter()
                            .any(|item| {
                                Arc::ptr_eq(item, chain)
                                    || SemanticDefinitions::structurally_equal(item, chain)
                            });
                    if !still_present {
                        continue;
                    }
                    if matches!(&current.kind, SemanticStatementKind::Return { value: Some(returned) } if SemanticDefinitions::structurally_equal(returned, chain))
                    {
                        continue;
                    }
                    let wrapped_by_outer = SemanticExpressionWalk::all_statement(&current)
                        .iter()
                        .any(|item| {
                            matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                                if name.as_ref() == INSERT
                                    && !arguments.is_empty()
                                    && SemanticDefinitions::structurally_equal(&Arc::new(arguments[0].clone()), chain))
                        });
                    if wrapped_by_outer {
                        continue;
                    }
                    let Some(lane_type) = Self::lane_seed_type(chain) else {
                        continue;
                    };
                    let TypeConstraint::ManagedValue { ty: type_key, .. } = &lane_type else {
                        continue;
                    };
                    let layout = abi.try_classify_value_type_return(&lane_type);
                    if !is_two_register_aggregate(layout.as_ref()) {
                        continue;
                    }
                    let Some(lanes) = Self::try_lanes(chain, &lane_type) else {
                        continue;
                    };

                    let snapshot: Definitions = {
                        let stable =
                            stability.copyable_definitions_at(&definitions, block.id, index as i32);
                        stable
                            .keys()
                            .iter()
                            .filter_map(|id| stable.get(*id).map(|value| (*id, value)))
                            .collect()
                    };
                    if let (Some(low), Some(high)) = (&lanes[0], &lanes[1])
                        && let Some(whole) =
                            RegisterValueConstructionFolding::whole_of_lane_pair_with_definitions(
                                low, high, type_key, lookup, &context, &snapshot,
                            )
                        && let Some(value) = Self::as_whole(&whole, &lane_type, &snapshot)
                    {
                        current = SemanticExpressionMap::map_statement(&current, &|node| {
                            if SemanticDefinitions::structurally_equal(&node, chain) {
                                value.clone()
                            } else {
                                node.clone()
                            }
                        });
                        changed = true;
                        folded.set(folded.get() + 1);
                        continue;
                    }

                    if Self::holds_interior_reference(type_key, lookup, &context)
                        || lanes.iter().flatten().any(|lane| {
                            !matches!(
                                &lane.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                                    | SemanticExpressionKind::Constant { .. }
                            )
                        })
                        || lanes
                            .iter()
                            .flatten()
                            .any(|lane| matches!(&lane.ty, TypeConstraint::ManagedValue { .. }))
                    {
                        continue;
                    }

                    let temporary = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next_local.get(),
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: lane_type.clone(),
                        evidence: chain.evidence.clone(),
                    });
                    next_local.set(next_local.get() + 1);
                    let zero = SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Unknown,
                            evidence: chain.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: chain.evidence.clone(),
                    };
                    let low = lanes[0].clone().unwrap_or_else(|| Arc::new(zero.clone()));
                    let high = lanes[1].clone().unwrap_or_else(|| Arc::new(zero));
                    let Some(construction) = Self::construct_from_lanes(
                        &low,
                        &high,
                        &temporary,
                        &lane_type,
                        &context,
                        &definitions,
                        lookup,
                        abi,
                        &chain.evidence,
                    ) else {
                        continue;
                    };
                    output.extend(construction.iter().cloned());
                    current = SemanticExpressionMap::map_statement(&current, &|node| {
                        if SemanticDefinitions::structurally_equal(&node, chain) {
                            temporary.clone()
                        } else {
                            node.clone()
                        }
                    });
                    changed = true;
                    folded.set(folded.get() + 1);
                }
                output.push(current);
            }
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
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn as_whole(
        whole: &Arc<SemanticExpression>,
        lane_type: &TypeConstraint,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty: wanted, .. } = lane_type else {
            return None;
        };
        if let TypeConstraint::ManagedValue { ty: held, .. } = &whole.ty {
            return TypeKey::same_definition(held, wanted).then(|| whole.clone());
        }
        if let SemanticExpressionKind::Local { id, .. } = &whole.kind
            && let Some(defined) = definitions.get(id)
            && let TypeConstraint::ManagedValue { ty: defined_as, .. } = &defined.ty
            && TypeKey::same_definition(defined_as, wanted)
        {
            return Some(Arc::new(SemanticExpression {
                kind: whole.kind.clone(),
                ty: lane_type.clone(),
                evidence: whole.evidence.clone(),
            }));
        }
        None
    }

    fn holds_interior_reference(
        type_key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        lookup
            .value_type_instance_fields(type_key, Some(context))
            .is_some_and(|fields| {
                fields.iter().any(|field| {
                    matches!(
                        &field.ty,
                        TypeConstraint::NativePointer { .. } | TypeConstraint::ManagedByRef { .. }
                    ) || matches!(&field.ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "ByReference`1")
                })
            })
    }

    fn word_copy_source(
        lanes: &[Option<Arc<SemanticExpression>>; 2],
        definitions: &Definitions,
        owner: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut source: Option<Arc<SemanticExpression>> = None;
        for (lane_index, lane) in lanes.iter().enumerate() {
            let value = lane.as_ref()?;
            let derefed = SemanticDefinitions::deref(value, definitions);
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &derefed.kind
            else {
                return None;
            };
            if !matches!(name.as_ref(), "load.compound_part" | LOAD) || arguments.len() != 2 {
                return None;
            }
            let word = SemanticConstants::try_int64(&arguments[1])?;
            if word != lane_index as i64 {
                return None;
            }
            let TypeConstraint::ManagedValue { ty: carried, .. } = &arguments[0].ty else {
                return None;
            };
            if !TypeKey::same_definition(carried, owner) {
                return None;
            }
            let aggregate = Arc::new(arguments[0].clone());
            if source.is_some_and(|existing| {
                !SemanticDefinitions::structurally_equal(&existing, &aggregate)
            }) {
                return None;
            }
            source = Some(aggregate);
        }
        source
    }

    fn try_copy_through(
        pieces: &[FieldPiece],
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut receiver: Option<Arc<SemanticExpression>> = None;
        let mut offsets: HashSet<i32> = HashSet::new();
        for piece in pieces {
            let field_receiver =
                Self::try_source_member(&piece.value, &piece.field.key.name, definitions)?;
            match &receiver {
                None => receiver = Some(field_receiver),
                Some(existing) if Self::same_receiver(existing, &field_receiver) => {}
                Some(_) => return None,
            }
            offsets.insert(piece.offset);
        }
        (receiver.is_some() && offsets.len() == pieces.len())
            .then(|| receiver.expect("checked above"))
    }

    fn try_source_member(
        value: &Arc<SemanticExpression>,
        field_name: &str,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(value, definitions);
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &current.kind
            && ValueTypeReconstructFolding::same_member_name(Some(&key.name), Some(field_name))
        {
            return Some(receiver.clone());
        }
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &current.kind
            && arguments.is_empty()
        {
            let call_name = method
                .as_ref()
                .map(|method| method.name.as_ref())
                .unwrap_or(display_name.as_ref());
            if ValueTypeReconstructFolding::same_member_name(Some(call_name), Some(field_name)) {
                return Some(receiver.clone());
            }
        }
        None
    }

    fn same_receiver(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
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
                        (Some(ra), Some(rb)) => Self::same_receiver(ra, rb),
                        (None, None) => true,
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    fn fold_constructed_lanes(
        method: SemanticMethod,
        proof: &PackProof,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let lane_locals = Self::lane_read_locals(
            method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter()),
        );
        let proof = PackProof {
            lookup: proof.lookup,
            abi: proof.abi,
            context: proof.context.clone(),
            definitions: SemanticDefinitions::collect(&method),
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let statements =
                Self::rewrite_statement_list(&block.statements, &lane_locals, &proof, folded);
            if statements != block.statements {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements,
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn lane_read_locals<'a>(
        statements: impl Iterator<Item = &'a SemanticStatement>,
    ) -> HashSet<i32> {
        let mut locals: HashSet<i32> = HashSet::new();
        for statement in statements {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && (Self::is_lane_read(value) || Self::is_reference_of_another_type(statement))
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                locals.insert(*id);
            }
        }
        locals
    }

    fn is_reference_of_another_type(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        Self::try_managed_value(&target.ty).is_some_and(|own| {
            matches!(&value.ty, TypeConstraint::ManagedReference { ty: Some(assigned), .. }
                if !TypeKey::same_definition(assigned, &own))
        })
    }

    fn is_lane_read(value: &Arc<SemanticExpression>) -> bool {
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "load.compound_part" || name.as_ref() == LOAD)
    }

    fn rewrite_statement_list(
        statements: &Arc<[SemanticStatement]>,
        lane_locals: &HashSet<i32>,
        proof: &PackProof,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticStatement]> {
        let mut constructed: Option<Arc<SemanticExpression>> = None;
        let mut constructed_type: Option<TypeKey> = None;
        let mut constructed_by: Option<Arc<SemanticExpression>> = None;
        let mut output: Vec<SemanticStatement> = Vec::with_capacity(statements.len());
        let mut changed = false;
        for statement in statements.iter() {
            let current = Self::rewrite_nested_lambdas(statement, proof, folded);
            if current != *statement {
                changed = true;
            }
            if let Some(replaced) = Self::try_replace_packed_return(
                &current,
                constructed.as_ref(),
                constructed_type.as_ref(),
                constructed_by.as_ref(),
                lane_locals,
                proof,
            ) {
                output.push(replaced);
                constructed = None;
                constructed_type = None;
                constructed_by = None;
                changed = true;
                folded.set(folded.get() + 1);
                continue;
            }
            if let Some((written, written_type)) = Self::try_remember_written_value(&current) {
                constructed = Some(written.clone());
                constructed_type = Some(written_type);
                constructed_by = match &current.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && matches!(&value.kind, SemanticExpressionKind::NewObject { .. }) =>
                    {
                        Some(value.clone())
                    }
                    _ => None,
                };
            }
            output.push(current);
        }
        if changed {
            Arc::from(output)
        } else {
            statements.clone()
        }
    }

    fn rewrite_nested_lambdas(
        statement: &SemanticStatement,
        proof: &PackProof,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        SemanticExpressionMap::map_statement(statement, &|expression| {
            if let SemanticExpressionKind::Lambda { .. } = &expression.kind {
                Self::rewrite_lambda(&expression, proof, folded)
            } else {
                expression.clone()
            }
        })
    }

    fn rewrite_lambda(
        lambda: &Arc<SemanticExpression>,
        proof: &PackProof,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Lambda {
            delegate_type,
            parameters,
            body,
            graph,
            type_parameters,
            structured_body,
        } = &lambda.kind
        else {
            return lambda.clone();
        };
        let mut changed = false;
        let mut new_body = body.clone();
        if !body.is_empty() {
            let straight_proof = PackProof {
                lookup: proof.lookup,
                abi: proof.abi,
                context: proof.context.clone(),
                definitions: Self::straight_line_definitions(body),
            };
            let rewritten = Self::rewrite_statement_list(
                body,
                &Self::lane_read_locals(body.iter()),
                &straight_proof,
                folded,
            );
            if rewritten != *body {
                new_body = rewritten;
                changed = true;
            }
        }
        let mut new_graph = graph.clone();
        if let Some(graph_method) = graph {
            let before = folded.get();
            let next = Self::fold_constructed_lanes((**graph_method).clone(), proof, folded);
            if folded.get() != before {
                new_graph = Some(Arc::new(next));
                changed = true;
            }
        }
        if !changed {
            return lambda.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Lambda {
                delegate_type: delegate_type.clone(),
                parameters: parameters.clone(),
                body: new_body,
                graph: new_graph,
                type_parameters: type_parameters.clone(),
                structured_body: structured_body.clone(),
            },
            ty: lambda.ty.clone(),
            evidence: lambda.evidence.clone(),
        })
    }

    fn straight_line_definitions(
        statements: &[SemanticStatement],
    ) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in statements {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                values.insert(*id, value.clone());
            }
        }
        values.retain(|id, _| counts.get(id).copied().unwrap_or(0) == 1);
        values
    }

    fn try_replace_packed_return(
        statement: &SemanticStatement,
        constructed: Option<&Arc<SemanticExpression>>,
        constructed_type: Option<&TypeKey>,
        constructed_by: Option<&Arc<SemanticExpression>>,
        lane_locals: &HashSet<i32>,
        proof: &PackProof,
    ) -> Option<SemanticStatement> {
        let insert = Self::try_insert_expression(statement)?;
        if let (Some(constructed), Some(written_type)) = (constructed, constructed_type)
            && let Some(nest_type) = Self::try_default_insert_nest(&insert)
            && TypeKey::same_definition(&nest_type, written_type)
            && proof.holds(&insert, constructed, written_type, constructed_by)
        {
            return Self::try_replace_insert_with_constructed(statement, constructed, written_type);
        }
        let (packed, packed_type) = Self::try_unique_packed_local(&insert)?;
        (!lane_locals.contains(&clobbered_id(&packed))
            && proof.holds(&insert, &packed, &packed_type, None))
        .then(|| Self::try_replace_insert_with_constructed(statement, &packed, &packed_type))
        .flatten()
    }

    fn try_insert_expression(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Return { value: Some(value) } => Some(value.clone()),
            SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            _ => None,
        }
    }

    fn try_replace_insert_with_constructed(
        statement: &SemanticStatement,
        constructed: &Arc<SemanticExpression>,
        constructed_type: &TypeKey,
    ) -> Option<SemanticStatement> {
        let value = Self::try_insert_expression(statement)?;
        let nest_type = Self::try_default_insert_nest(&value)?;
        if !TypeKey::same_definition(&nest_type, constructed_type) {
            return None;
        }
        Some(match &statement.kind {
            SemanticStatementKind::Return { .. } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(constructed.clone()),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Assign { target, .. } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: constructed.clone(),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { .. } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: constructed.clone(),
                },
                evidence: statement.evidence.clone(),
            },
            _ => return None,
        })
    }

    fn try_remember_written_value(
        statement: &SemanticStatement,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { .. } = &target.kind
            && !Self::is_lane_read(value)
            && !Self::is_reference_of_another_type(statement)
        {
            if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind {
                return Some((target.clone(), object_type.clone()));
            }
            if let Some(ty) =
                Self::try_managed_value(&target.ty).or_else(|| Self::try_managed_value(&value.ty))
            {
                return Some((target.clone(), ty));
            }
            return None;
        }
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &target.kind
            && matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
            && let Some(ty) = Self::try_managed_value(&receiver.ty)
        {
            return Some((receiver.clone(), ty));
        }
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Call { .. } = &expression.kind
                && let Some(found) = Self::try_by_ref_value_local(&expression)
            {
                return Some(found);
            }
        }
        None
    }

    fn try_by_ref_value_local(
        call: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let SemanticExpressionKind::Call {
            parameter_types,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        for (index, argument) in arguments.iter().enumerate() {
            if !matches!(&argument.kind, SemanticExpressionKind::Local { .. }) {
                continue;
            }
            let argument_arc = Arc::new(argument.clone());
            let declared = parameter_types.get(index);
            if let Some(TypeConstraint::ManagedByRef {
                ty: Some(declared_type),
                ..
            }) = declared
            {
                return Some((argument_arc, declared_type.clone()));
            }
            if let TypeConstraint::ManagedByRef {
                ty: Some(by_ref_type),
                ..
            } = &argument.ty
            {
                return Some((argument_arc, by_ref_type.clone()));
            }
            if matches!(declared, Some(TypeConstraint::ManagedByRef { .. }))
                && let Some(ty) = Self::try_managed_value(&argument.ty)
            {
                return Some((argument_arc, ty));
            }
        }
        None
    }

    fn try_unique_packed_local(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let packed_type = Self::try_default_insert_nest(expression)?;
        let mut found: Option<Arc<SemanticExpression>> = None;
        for node in SemanticExpressionWalk::all(Some(expression)) {
            let candidate: Option<Arc<SemanticExpression>> = match &node.kind {
                SemanticExpressionKind::Local { id: _, .. } => Self::try_managed_value(&node.ty)
                    .filter(|named_type| TypeKey::same_definition(named_type, &packed_type))
                    .map(|_| node.clone()),
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(&receiver.kind, SemanticExpressionKind::Local { .. }) => {
                    Self::try_managed_value(&receiver.ty)
                        .filter(|receiver_type| {
                            TypeKey::same_definition(receiver_type, &packed_type)
                        })
                        .map(|_| receiver.clone())
                }
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } if matches!(&receiver.kind, SemanticExpressionKind::Local { .. }) => {
                    Self::try_managed_value(&receiver.ty)
                        .filter(|receiver_type| {
                            TypeKey::same_definition(receiver_type, &packed_type)
                        })
                        .map(|_| receiver.clone())
                }
                _ => None,
            };
            let Some(candidate) = candidate else {
                continue;
            };
            match &found {
                None => found = Some(candidate),
                Some(existing) if clobbered_id(existing) != clobbered_id(&candidate) => {
                    return None;
                }
                _ => {}
            }
        }
        found.map(|local| (local, packed_type))
    }

    fn try_managed_value(ty: &TypeConstraint) -> Option<TypeKey> {
        Self::try_value_type_key(ty)
    }

    fn try_default_insert_nest(expression: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let mut current = expression.clone();
        let mut inserted = 0;
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        {
            if name.as_ref() != INSERT || arguments.len() != 3 {
                break;
            }
            let lane = SemanticConstants::try_int64(&arguments[1])?;
            if !matches!(lane, 0 | 1) {
                break;
            }
            inserted += 1;
            current = Arc::new(arguments[0].clone());
        }
        if inserted == 0 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "Default" | "Uninitialized") || !arguments.is_empty() {
            return None;
        }
        match &current.ty {
            TypeConstraint::ManagedValue { ty: owner, .. } => Some(owner.clone()),
            _ => None,
        }
    }

    fn fold_single_register_bitfields(
        method: SemanticMethod,
        owner: &TypeKey,
        return_type: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        abi: &dyn AbiLayoutClassifier,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let all_writes = Self::collect_all_local_writes(&method);
        let next_local = Cell::new(HfaReturnUseFolding::next_local_id(&method));
        let register_bytes = abi
            .try_classify_value_type_return(return_type)
            .map(|layout| layout.size)
            .unwrap_or(0);
        if !(1..=8).contains(&register_bytes) {
            return method;
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut output: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let SemanticStatementKind::Return {
                    value: Some(returned),
                } = &statement.kind
                else {
                    output.push(statement.clone());
                    continue;
                };
                let peeled = Self::peel_return_cast(returned);
                let derefed = SemanticDefinitions::deref(&peeled, &definitions);
                let candidate = Self::peel_return_cast(&derefed);
                let pieces = Self::try_bitfield_pieces(
                    &candidate,
                    register_bytes,
                    &definitions,
                    &all_writes,
                );
                let assignments = pieces.and_then(|pieces| {
                    Self::try_map_bitfield_fields(
                        &pieces,
                        owner,
                        &method.method.declaring_type,
                        lookup,
                        abi,
                    )
                });
                let Some(mut assignments) = assignments else {
                    output.push(statement.clone());
                    continue;
                };
                if let Some(source) = Self::try_copy_through(&assignments, &definitions) {
                    output.push(SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(source),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    folded.set(folded.get() + 1);
                    continue;
                }
                let temporary = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: next_local.get(),
                        preferred_name: None,
                        ssa_identity: 0,
                    },
                    ty: return_type.clone(),
                    evidence: statement.evidence.clone(),
                });
                next_local.set(next_local.get() + 1);
                output.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: temporary.clone(),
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
                            ty: return_type.clone(),
                            evidence: statement.evidence.clone(),
                        }),
                    },
                    evidence: statement.evidence.clone(),
                });
                assignments.sort_by_key(|piece| piece.offset);
                for piece in &assignments {
                    output.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Field {
                                    key: piece.field.key.clone(),
                                    receiver: Some(temporary.clone()),
                                    is_static: false,
                                },
                                ty: piece.field.ty.clone(),
                                evidence: statement.evidence.clone(),
                            }),
                            value: Self::coerce_bitfield_piece_value(
                                &piece.value,
                                &piece.field.ty,
                                &statement.evidence,
                            ),
                        },
                        evidence: statement.evidence.clone(),
                    });
                }
                output.push(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(temporary),
                    },
                    evidence: statement.evidence.clone(),
                });
                changed = true;
                folded.set(folded.get() + 1);
            }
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
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn collect_all_local_writes(
        method: &SemanticMethod,
    ) -> HashMap<i32, Vec<Arc<SemanticExpression>>> {
        let mut writes: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                writes.entry(*id).or_default().push(value.clone());
            }
        }
        writes
    }

    fn peel_return_cast(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
        {
            return Arc::new(arguments[0].clone());
        }
        expression.clone()
    }

    fn coerce_bitfield_piece_value(
        value: &Arc<SemanticExpression>,
        field_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let bool_field = matches!(field_type, TypeConstraint::Integer { width: 1, .. })
            || matches!(field_type, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Boolean");
        if bool_field {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &value.kind
                && matches!(operator.as_ref(), ">>u" | ">>")
                && SemanticConstants::try_int64(right).is_some_and(|bits| bits > 0)
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("!="),
                        left: left.clone(),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(0),
                                written_to_register: false,
                            },
                            ty: TypeConstraint::Integer {
                                width: 64,
                                signedness: Signedness::Signed,
                                evidence: evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: TypeConstraint::Integer {
                        width: 1,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: evidence.clone(),
                });
            }
            let already_bool = matches!(&value.ty, TypeConstraint::Integer { width: 1, .. })
                || matches!(&value.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Boolean")
                || matches!(
                    &value.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Bool(_),
                        ..
                    }
                );
            if !already_bool {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("!="),
                        left: value.clone(),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(0),
                                written_to_register: false,
                            },
                            ty: TypeConstraint::Integer {
                                width: 64,
                                signedness: Signedness::Signed,
                                evidence: evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: TypeConstraint::Integer {
                        width: 1,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: evidence.clone(),
                });
            }
        }
        value.clone()
    }

    fn try_bitfield_pieces(
        expression: &Arc<SemanticExpression>,
        register_bytes: i32,
        definitions: &Definitions,
        all_writes: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
    ) -> Option<Vec<Piece>> {
        struct WalkState<'a> {
            definitions: &'a Definitions,
            all_writes: &'a HashMap<i32, Vec<Arc<SemanticExpression>>>,
            register_bytes: i32,
            covered: Vec<bool>,
            collected: Vec<Piece>,
            saw_bitfield: bool,
        }
        impl WalkState<'_> {
            fn walk(&mut self, current_in: &Arc<SemanticExpression>) -> bool {
                let written = current_in.clone();
                let current = SemanticDefinitions::deref(&written, self.definitions);
                if let Some((dest_offset, dest_width, source, old)) =
                    RegisterLaneReturnFieldFolding::try_bitfield_insert(&current, self.definitions)
                {
                    if dest_offset < 0 || dest_width < 1 || dest_offset >= self.register_bytes {
                        return self.walk(&old);
                    }
                    let dest_width = dest_width.min(self.register_bytes - dest_offset);
                    let mut claimed = 0;
                    for index in dest_offset..dest_offset + dest_width {
                        if !self.covered[index as usize] {
                            self.covered[index as usize] = true;
                            claimed += 1;
                        }
                    }
                    if claimed > 0 {
                        self.collected.push(Piece {
                            offset: dest_offset,
                            width: Some(dest_width),
                            value: source,
                        });
                    }
                    self.saw_bitfield = true;
                    return self.walk(&old);
                }
                if let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &current.kind
                    && operator.as_ref() == "|"
                {
                    let left_mask = RegisterLaneReturnFieldFolding::try_known_bit_mask(
                        left,
                        self.definitions,
                        self.all_writes,
                        &mut HashSet::new(),
                        None,
                        0,
                    );
                    let right_mask = RegisterLaneReturnFieldFolding::try_known_bit_mask(
                        right,
                        self.definitions,
                        self.all_writes,
                        &mut HashSet::new(),
                        None,
                        0,
                    );
                    if let (Some(left_mask), Some(right_mask)) = (left_mask, right_mask)
                        && left_mask & right_mask == 0
                        && (left_mask != 0 || right_mask != 0)
                        && ((left_mask >> 8) != 0 || (right_mask >> 8) != 0)
                    {
                        self.saw_bitfield = true;
                        return self.walk_disjoint_or_operand(left, left_mask)
                            && self.walk_disjoint_or_operand(right, right_mask);
                    }
                }
                if let Some((shift_offset, shifted)) =
                    RegisterLaneReturnFieldFolding::try_left_shift_bytes(&current)
                    && (0..self.register_bytes).contains(&shift_offset)
                {
                    let value_bytes = match &shifted.ty {
                        TypeConstraint::Integer { width, .. } if *width > 0 => (*width / 8).max(1),
                        _ => 1,
                    };
                    let width = value_bytes.min(self.register_bytes - shift_offset);
                    let mut claimed = 0;
                    for index in shift_offset..shift_offset + width {
                        if !self.covered[index as usize] {
                            self.covered[index as usize] = true;
                            claimed += 1;
                        }
                    }
                    if claimed > 0 {
                        self.collected.push(Piece {
                            offset: shift_offset,
                            width: Some(claimed),
                            value: shifted,
                        });
                        if shift_offset > 0 {
                            self.saw_bitfield = true;
                        }
                    }
                    return true;
                }
                let mut low = 0;
                while low < self.register_bytes && self.covered[low as usize] {
                    low += 1;
                }
                if self.saw_bitfield
                    && low > 0
                    && low < self.register_bytes
                    && SemanticConstants::try_int64(&current) != Some(0)
                {
                    let base_bytes = RegisterLaneReturnFieldFolding::storage_bytes(&current.ty)
                        .or_else(|| RegisterLaneReturnFieldFolding::storage_bytes(&written.ty));
                    if let Some(base_bytes) = base_bytes {
                        self.collected.push(Piece {
                            offset: 0,
                            width: Some(low.max(base_bytes.min(self.register_bytes))),
                            value: RegisterLaneReturnFieldFolding::settled(
                                &written,
                                self.definitions,
                            ),
                        });
                    }
                }
                true
            }

            fn walk_disjoint_or_operand(
                &mut self,
                operand: &Arc<SemanticExpression>,
                mask: u64,
            ) -> bool {
                if mask == 0 {
                    return true;
                }
                let resolved = SemanticDefinitions::deref(operand, self.definitions);
                if matches!(&resolved.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "|")
                    || RegisterLaneReturnFieldFolding::try_bitfield_insert(
                        &resolved,
                        self.definitions,
                    )
                    .is_some()
                    || RegisterLaneReturnFieldFolding::try_left_shift_bytes(&resolved).is_some()
                {
                    return self.walk(operand);
                }
                let mut start_byte = 0;
                while start_byte < self.register_bytes && ((mask >> (start_byte * 8)) & 0xFF) == 0 {
                    start_byte += 1;
                }
                let mut end_byte = self.register_bytes - 1;
                while end_byte > start_byte && ((mask >> (end_byte * 8)) & 0xFF) == 0 {
                    end_byte -= 1;
                }
                if start_byte >= self.register_bytes || end_byte < start_byte {
                    return false;
                }
                let byte_width = end_byte - start_byte + 1;
                let mut claimed = 0;
                for index in start_byte..start_byte + byte_width {
                    if !self.covered[index as usize] {
                        self.covered[index as usize] = true;
                        claimed += 1;
                    }
                }
                if claimed == 0 {
                    return true;
                }
                let settled = RegisterLaneReturnFieldFolding::settled(operand, self.definitions);
                let piece_value = if start_byte == 0 {
                    settled
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from(">>u"),
                            left: settled.clone(),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64((start_byte * 8) as i64),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Signed,
                                    evidence: operand.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: operand.evidence.clone(),
                            }),
                        },
                        ty: TypeConstraint::Integer {
                            width: byte_width * 8,
                            signedness: Signedness::Unsigned,
                            evidence: operand.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: operand.evidence.clone(),
                    })
                };
                self.collected.push(Piece {
                    offset: start_byte,
                    width: Some(byte_width),
                    value: piece_value,
                });
                true
            }
        }

        let mut state = WalkState {
            definitions,
            all_writes,
            register_bytes,
            covered: vec![false; register_bytes as usize],
            collected: Vec::new(),
            saw_bitfield: false,
        };
        if !state.walk(expression) || !state.saw_bitfield || state.collected.is_empty() {
            return None;
        }
        Some(state.collected)
    }

    fn try_known_bit_mask(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        all_writes: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
        visiting: &mut HashSet<i32>,
        memo: Option<&mut HashMap<i32, (bool, u64)>>,
        depth: i32,
    ) -> Option<u64> {
        if depth >= 32 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => {
                if let ConstValue::Bool(b) = value {
                    return Some(if *b { 1 } else { 0 });
                }
                SemanticConstants::try_int64_value(value).map(|v| v as u64)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let recurse = |expr: &Arc<SemanticExpression>,
                               visiting: &mut HashSet<i32>,
                               memo: &mut Option<&mut HashMap<i32, (bool, u64)>>|
                 -> Option<u64> {
                    Self::try_known_bit_mask(
                        expr,
                        definitions,
                        all_writes,
                        visiting,
                        memo.as_deref_mut(),
                        depth + 1,
                    )
                };
                let mut memo_holder: Option<&mut HashMap<i32, (bool, u64)>> = memo;
                match operator.as_ref() {
                    "&" => {
                        let has_l = recurse(left, visiting, &mut memo_holder);
                        let has_r = recurse(right, visiting, &mut memo_holder);
                        match (has_l, has_r) {
                            (Some(lm), Some(rm)) => Some(lm & rm),
                            (Some(lm), None) => Some(lm),
                            (None, Some(rm)) => Some(rm),
                            (None, None) => None,
                        }
                    }
                    "|" => {
                        let ol = recurse(left, visiting, &mut memo_holder)?;
                        let orr = recurse(right, visiting, &mut memo_holder)?;
                        Some(ol | orr)
                    }
                    "<<" => {
                        let shift = SemanticConstants::try_int64(right)?;
                        if !(0..64).contains(&shift) {
                            return None;
                        }
                        if let Some(base_mask) = recurse(left, visiting, &mut memo_holder) {
                            return Some(base_mask << (shift as u32));
                        }
                        if let Some(sb) = Self::storage_bytes(&left.ty)
                            && (1..=4).contains(&sb)
                        {
                            let width_mask = if sb == 4 {
                                0xFFFF_FFFF
                            } else {
                                (1u64 << (sb * 8)) - 1
                            };
                            return Some(width_mask << (shift as u32));
                        }
                        None
                    }
                    ">>u" => {
                        let shift = SemanticConstants::try_int64(right)?;
                        if !(0..64).contains(&shift) {
                            return None;
                        }
                        recurse(left, visiting, &mut memo_holder).map(|m| m >> (shift as u32))
                    }
                    "==" | "!=" | "<" | "<=" | ">" | ">=" => Some(1),
                    _ => None,
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let mut memo_holder = memo;
                let tm = Self::try_known_bit_mask(
                    &Arc::new(arguments[1].clone()),
                    definitions,
                    all_writes,
                    visiting,
                    memo_holder.as_deref_mut(),
                    depth + 1,
                )?;
                let fm = Self::try_known_bit_mask(
                    &Arc::new(arguments[2].clone()),
                    definitions,
                    all_writes,
                    visiting,
                    memo_holder.as_deref_mut(),
                    depth + 1,
                )?;
                Some(tm | fm)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "zext" | "zero_extend" | "truncate" | "cast"
                ) =>
            {
                let mut memo_holder = memo;
                let um = Self::try_known_bit_mask(
                    operand,
                    definitions,
                    all_writes,
                    visiting,
                    memo_holder.as_deref_mut(),
                    depth + 1,
                )?;
                Some(
                    if let TypeConstraint::Integer { width, .. } = &expression.ty
                        && *width > 0
                        && *width < 64
                    {
                        um & ((1u64 << width) - 1)
                    } else {
                        um
                    },
                )
            }
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(memo) = &memo
                    && let Some((known, mask)) = memo.get(id)
                {
                    return known.then_some(*mask);
                }
                if !visiting.insert(*id) {
                    return None;
                }
                let mut memo_holder = memo;
                let result = (|| {
                    if let Some(single) = definitions.get(id) {
                        if let Some(mask) = Self::try_known_bit_mask(
                            single,
                            definitions,
                            all_writes,
                            visiting,
                            memo_holder.as_deref_mut(),
                            depth + 1,
                        ) {
                            if let Some(memo) = memo_holder.as_deref_mut() {
                                memo.insert(*id, (true, mask));
                            }
                            return Some(mask);
                        }
                        return None;
                    }
                    if let Some(multi) = all_writes.get(id)
                        && !multi.is_empty()
                    {
                        let mut union: u64 = 0;
                        for write in multi {
                            if matches!(&write.kind, SemanticExpressionKind::Local { id: same, .. } if same.clone() == id.clone())
                            {
                                continue;
                            }
                            let arm_mask = Self::try_known_bit_mask(
                                write,
                                definitions,
                                all_writes,
                                visiting,
                                memo_holder.as_deref_mut(),
                                depth + 1,
                            )?;
                            union |= arm_mask;
                        }
                        if let Some(memo) = memo_holder.as_deref_mut() {
                            memo.insert(*id, (true, union));
                        }
                        return Some(union);
                    }
                    None
                })();
                visiting.remove(id);
                result
            }
            _ => {
                if matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. })
                    || matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Boolean")
                {
                    return Some(1);
                }
                if let TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Unsigned,
                    ..
                } = &expression.ty
                    && (1..=32).contains(width)
                {
                    return Some(if *width == 32 {
                        0xFFFF_FFFF
                    } else {
                        (1u64 << width) - 1
                    });
                }
                None
            }
        }
    }

    fn try_bitfield_insert(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(i32, i32, Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "arm64.bfi" | "arm64.bfxil") || arguments.len() != 4 {
            return None;
        }
        let lsb = SemanticConstants::try_int64(&arguments[2])?;
        let width = SemanticConstants::try_int64(&arguments[3])?;
        if lsb < 0 || width < 8 || lsb % 8 != 0 || width % 8 != 0 {
            return None;
        }
        let destination = Arc::new(arguments[0].clone());
        let inserted = Arc::new(arguments[1].clone());
        let dest_width = (width / 8) as i32;
        if name.as_ref() == "arm64.bfxil" {
            let source = if lsb == 0 {
                inserted.clone()
            } else {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(">>u"),
                        left: inserted.clone(),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::I64(lsb),
                                written_to_register: false,
                            },
                            ty: arguments[2].ty.clone(),
                            evidence: expression.evidence.clone(),
                        }),
                    },
                    ty: inserted.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            };
            return Some((0, dest_width, source, destination));
        }
        Some((
            (lsb / 8) as i32,
            dest_width,
            Self::settled(&inserted, definitions),
            destination,
        ))
    }

    fn settled(
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let defined = SemanticDefinitions::deref(value, definitions);
        let has_impure = SemanticExpressionWalk::all(Some(&defined))
            .iter()
            .any(|node| {
                matches!(
                    &node.kind,
                    SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Await { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::Call { .. }
                if !super::inlined_accessors::InlinedAccessorPurity::is_pure_load(node))
            });
        if has_impure { value.clone() } else { defined }
    }

    fn try_left_shift_bytes(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(i32, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "<<" {
            return None;
        }
        let bits = SemanticConstants::try_int64(right)?;
        if bits < 0 || bits % 8 != 0 {
            return None;
        }
        Some(((bits / 8) as i32, left.clone()))
    }

    fn try_map_bitfield_fields(
        pieces: &[Piece],
        owner: &TypeKey,
        context: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        _abi: &dyn AbiLayoutClassifier,
    ) -> Option<Vec<FieldPiece>> {
        let mut assignments: Vec<FieldPiece> = Vec::new();
        for piece in pieces {
            let members = lookup.instance_fields_at(owner, piece.offset as i64, Some(context));
            let binding = lookup
                .find_instance_field(owner, piece.offset as i64, Some(context))
                .or_else(|| {
                    let of_width: Vec<super::semantic_resolvers::InstanceFieldBinding> = members
                        .iter()
                        .filter(|member| Self::storage_bytes(&member.ty) == piece.width)
                        .cloned()
                        .collect();
                    (of_width.len() == 1).then(|| of_width[0].clone())
                });
            let Some(binding) = binding else {
                if !members.is_empty() {
                    return None;
                }
                continue;
            };
            if let (Some(storage), Some(width)) = (Self::storage_bytes(&binding.ty), piece.width)
                && width < storage
            {
                return None;
            }
            if let (Some(own), Some(span)) = (Self::storage_bytes(&binding.ty), piece.width)
                && (piece.offset + own..piece.offset + span.max(own)).any(|inner| {
                    !pieces.iter().any(|other| other.offset == inner)
                        && (lookup
                            .find_instance_field(owner, inner as i64, Some(context))
                            .is_some()
                            || !lookup
                                .instance_fields_at(owner, inner as i64, Some(context))
                                .is_empty())
                })
            {
                return None;
            }
            assignments.push(FieldPiece {
                offset: piece.offset,
                field: binding,
                value: piece.value.clone(),
            });
        }
        let mut offsets: HashSet<i32> = HashSet::new();
        let distinct = assignments.iter().all(|item| offsets.insert(item.offset));
        (distinct && !assignments.is_empty()).then_some(assignments)
    }
}

fn clobbered_id(local: &Arc<SemanticExpression>) -> i32 {
    match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => unreachable!(),
    }
}
