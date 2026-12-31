//! Port of `Khymics.Decompiler/Semantics/SimdByteShuffleFolding.cs`
//! (including `VectorFormatEvidence`).
//!
//! clang 的 SLP 向量化把几次相邻字段的拷贝并成一次宽读 + 一串重排 + 一次宽写。这串指令不做算术，只搬字节：
//! 逐字节求出结果的每条 lane 来自那次读的哪个字节，lane 是读里连续的一段时，它就是对那个位置的一次窄读。
//! 窄读放在原来那次宽读的位置（读的时机不变），之后按字段照常折。逐字节的按位运算（`eor / and / orr` 与一个
//! 每条 lane 都相同的常数）每个结果字节只取决于两个操作数同一位置的字节，同样逐字节跟：异或的常数记在字节上，窄读之后再异或回去。
//! 只要有一个字节说不清，这条 lane 不动。整颗写回内存的按目标对象的字段布局切成逐字段的写。

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::wide_access_evidence::WideAccessEvidence;

/// 向量指令的排布（`v1.4h` 是 4 条 2 字节的元素），降层时从操作数文本取，记在证据上。
pub struct VectorFormatEvidence;

const RULE: &str = "lowering.vector-format";

impl VectorFormatEvidence {
    pub fn tag(evidence: &EvidenceSet, element_bytes: i32, count: i32) -> EvidenceSet {
        evidence.union(&EvidenceSet::new([EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            RULE,
            format!("{element_bytes}x{count}"),
        )]))
    }

    pub fn read(evidence: &EvidenceSet) -> Option<(i32, i32)> {
        for item in evidence.items() {
            if item.rule_id.as_ref() != RULE {
                continue;
            }
            let Some(at) = item.note.find('x') else {
                continue;
            };
            if at == 0 {
                continue;
            }
            if let (Ok(element), Ok(count)) = (
                item.note[..at].trim().parse::<i32>(),
                item.note[at + 1..].trim().parse::<i32>(),
            ) {
                return Some((element, count));
            }
        }
        None
    }

    /// 操作数文本打头的目的寄存器的排布：`v0.8h, v0.8b, #0` → (2, 8)。
    pub fn parse(operand_text: &str) -> Option<(i32, i32)> {
        let dot = operand_text.find('.')?;
        let mut end = dot + 1;
        let bytes = operand_text.as_bytes();
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end >= bytes.len() {
            return None;
        }
        let count: i32 = operand_text[dot + 1..end].parse().ok()?;
        match bytes[end] {
            b'b' => Some((1, count)),
            b'h' => Some((2, count)),
            b's' => Some((4, count)),
            b'd' => Some((8, count)),
            _ => None,
        }
    }
}

/// 字节的来历：`leaf` 是那次宽读的第 `offset` 个字节再异或 `mask`；`leaf` 为 null 是常数字节 `mask`。
#[derive(Clone, Copy, PartialEq, Eq)]
struct Piece {
    leaf: Option<i32>,
    offset: i32,
    mask: u8,
}

const REGISTER_BYTES: usize = 16;

type ByteProvenance = Vec<Option<Piece>>;

pub struct SimdByteShuffleFolding;

impl SimdByteShuffleFolding {
    pub fn apply(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let has_shuffle = method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                SemanticExpressionWalk::roots(statement).iter().any(|root| {
                    SemanticExpressionWalk::all(Some(root)).iter().any(|expression| {
                        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, access_width, .. }
                            if Self::is_shuffle(name)
                                || name.as_ref() == "arm64.lane_splat"
                                || (name.as_ref() == "load.compound_part" && matches!(access_width, 1 | 2)))
                    })
                })
            })
        });
        if !has_shuffle {
            return method;
        }

        let definitions = SemanticDefinitions::collect(&method);
        let mut next = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::roots)
            .flat_map(|root| SemanticExpressionWalk::all(Some(&root)))
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        let mut reads: HashMap<(i32, i32, i32), Arc<SemanticExpression>> = HashMap::new();
        let constants = std::cell::Cell::new(0i32);

        let _read_local = |reads: &mut HashMap<(i32, i32, i32), Arc<SemanticExpression>>,
                           next: &mut i32,
                           leaf: i32,
                           offset: i32,
                           width: i32,
                           ty: &TypeConstraint,
                           evidence: &EvidenceSet|
         -> Arc<SemanticExpression> {
            if let Some(existing) = reads.get(&(leaf, offset, width)) {
                return existing.clone();
            }
            let local = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *next,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            });
            *next += 1;
            reads.insert((leaf, offset, width), local.clone());
            local
        };

        Self::apply_mapped(
            method,
            fields,
            &definitions,
            &mut next,
            &mut reads,
            &constants,
        )
    }

    fn apply_mapped(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        next: &mut i32,
        reads: &mut HashMap<(i32, i32, i32), Arc<SemanticExpression>>,
        constants: &std::cell::Cell<i32>,
    ) -> SemanticMethod {
        // 先做 lane 映射（逐语句、后序由 map_statement 保证子先父后）。
        let mut mapped_blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let local_reads: RefCell<HashMap<(i32, i32, i32), Arc<SemanticExpression>>> =
                    RefCell::new(HashMap::new());
                let local_next = RefCell::new(*next);
                let mapped_statement =
                    SemanticExpressionMap::map_statement(statement, &|expression| {
                        Self::rewrite_lane_read(
                            expression,
                            definitions,
                            &mut *local_reads.borrow_mut(),
                            &mut *local_next.borrow_mut(),
                            constants,
                        )
                    });
                *next = *local_next.borrow();
                for (key, local) in local_reads.into_inner() {
                    reads.entry(key).or_insert(local);
                }
                statements.push(mapped_statement);
            }
            mapped_blocks.push(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }

        // 整颗写回内存的切分（用 mapped 后的语句与原 definitions 判定，与 C# 一致）。
        let split: HashMap<usize, Vec<SemanticStatement>> = HashMap::new();
        // 用 (block, index) 键定位 mapped 语句。
        let mut split_by_pos: HashMap<(i32, usize), Vec<SemanticStatement>> = HashMap::new();
        if let Some(fields) = fields {
            for block in &mapped_blocks {
                for (index, statement) in block.statements.iter().enumerate() {
                    if let Some(assignments) = Self::whole_store_fields(
                        statement,
                        definitions,
                        fields,
                        &method.method.declaring_type,
                        reads,
                        next,
                    ) {
                        split_by_pos.insert((block.id, index), assignments);
                    }
                }
            }
        }
        let _ = &split;

        if reads.is_empty() && constants.get() == 0 {
            return method;
        }

        let blocks: Vec<SemanticBlock> = mapped_blocks
            .iter()
            .map(|block| {
                let mut statements: Vec<SemanticStatement> = Vec::new();
                for (index, statement) in block.statements.iter().enumerate() {
                    if let Some(assignments) = split_by_pos.get(&(block.id, index)) {
                        statements.extend(assignments.iter().cloned());
                        continue;
                    }
                    statements.push(statement.clone());
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                        && reads.keys().any(|key| key.0 == *target_id)
                    {
                        let mut keys: Vec<(i32, i32, i32)> = reads
                            .keys()
                            .filter(|key| key.0 == *target_id)
                            .copied()
                            .collect();
                        keys.sort();
                        for key in keys {
                            let read = reads[&key].clone();
                            let leaf_value = definitions[&key.0].clone();
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: read.clone(),
                                    value: Self::narrow_read(&leaf_value, key.1, key.2, &read),
                                },
                                evidence: read.evidence.clone(),
                            });
                        }
                    }
                }
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        AccessPathFolding::with_blocks(&method, blocks)
    }

    fn rewrite_lane_read(
        expression: Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        reads: &mut HashMap<(i32, i32, i32), Arc<SemanticExpression>>,
        next: &mut i32,
        constants: &std::cell::Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return expression;
        }
        let SemanticExpressionKind::Local { id: vector_id, .. } = &arguments[0].kind else {
            return expression;
        };
        let Some(definition) = definitions.get(vector_id) else {
            return expression;
        };
        let Some(lane) = SemanticConstants::try_int64(&arguments[1]) else {
            return expression;
        };
        if lane < 0 {
            return expression;
        }
        let Some(width) = Self::lane_width(&expression) else {
            return expression;
        };
        let definition_ok = match &definition.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name: def_name, .. } => {
                (Self::is_shuffle(def_name) || def_name.as_ref() == "arm64.lane_splat")
                    || Self::is_bytewise(definition)
                    || (matches!(width, 1 | 2) && Self::is_wide_read(definition).is_some())
            }
            _ => Self::is_bytewise(definition),
        };
        if !definition_ok
            || lane > REGISTER_BYTES as i64
            || (lane + 1) * width as i64 > REGISTER_BYTES as i64
        {
            return expression;
        }
        let Some(bytes) = Self::evaluate(definition, definitions, 0) else {
            return expression;
        };
        let start = lane as usize * width as usize;
        let pieces = &bytes[start..start + width as usize];
        if let Some(bits) = Self::constant_lane(pieces) {
            constants.set(constants.get() + 1);
            let ty = if matches!(&expression.ty, TypeConstraint::Integer { .. }) {
                expression.ty.clone()
            } else {
                TypeConstraint::Integer {
                    width: width * 8,
                    signedness: Signedness::Unknown,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::U64(bits),
                    written_to_register: false,
                },
                ty,
                evidence: expression.evidence.clone(),
            });
        }
        let Some(first) = pieces[0] else {
            return expression;
        };
        let Some(leaf) = first.leaf else {
            return expression;
        };
        let offset = first.offset;
        let mut mask: u64 = 0;
        for (index, piece) in pieces.iter().enumerate() {
            match piece {
                Some(piece)
                    if piece.leaf == Some(leaf) && piece.offset == offset + index as i32 =>
                {
                    mask |= (piece.mask as u64) << (index * 8);
                }
                _ => return expression,
            }
        }
        let read = Self::get_read(
            reads,
            next,
            leaf,
            offset,
            width,
            &expression.ty,
            &expression.evidence,
        );
        if mask == 0 {
            read
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("^"),
                    left: read,
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::U64(mask),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: width * 8,
                            signedness: Signedness::Unknown,
                            evidence: expression.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: expression.evidence.clone(),
                    }),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            })
        }
    }

    fn get_read(
        reads: &mut HashMap<(i32, i32, i32), Arc<SemanticExpression>>,
        next: &mut i32,
        leaf: i32,
        offset: i32,
        width: i32,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if let Some(existing) = reads.get(&(leaf, offset, width)) {
            return existing.clone();
        }
        let local = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: *next,
                preferred_name: None,
                ssa_identity: 0,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        });
        *next += 1;
        reads.insert((leaf, offset, width), local.clone());
        local
    }

    /// 整颗写回对象的 8 / 16 字节：每个字节都来自同一次宽读的连续一段时，按布局逐个字段切开。
    /// NOTE(port): `next` 以引用传入并推进（C# 的 Read 闭包同效）。
    fn whole_store_fields(
        statement: &SemanticStatement,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        fields: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        reads: &mut HashMap<(i32, i32, i32), Arc<SemanticExpression>>,
        next: &mut i32,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width: total,
            ..
        } = &statement.kind
        else {
            return None;
        };
        let evidence = &statement.evidence;
        if !matches!(name.as_ref(), "store.compound" | "store.unknown")
            || !matches!(total, 8 | 16)
            || arguments.len() != 3
        {
            return None;
        }
        let SemanticExpressionKind::Local { id: vector_id, .. } = &arguments[0].kind else {
            return None;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } = &arguments[1].ty
        else {
            return None;
        };
        let start = SemanticConstants::try_int64(&arguments[2])?;
        let definition = definitions.get(vector_id)?;
        let definition_ok = match &definition.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name: def_name, .. } => {
                Self::is_shuffle(def_name) || Self::is_bytewise(definition)
            }
            _ => Self::is_bytewise(definition),
        };
        if !definition_ok {
            return None;
        }
        let bytes = Self::evaluate(definition, definitions, 0)?;
        let first = bytes[0]?;
        let leaf = first.leaf?;
        let origin = first.offset;
        for index in 0..*total as usize {
            match bytes[index] {
                Some(piece)
                    if piece.leaf == Some(leaf) && piece.offset == origin + index as i32 => {}
                _ => return None,
            }
        }

        let container = Arc::new(arguments[1].clone());
        let mut assignments: Vec<SemanticStatement> = Vec::new();
        let mut at: i64 = 0;
        while at < *total as i64 {
            let field = fields.find_instance_field(owner, start + at, Some(context))?;
            let width = Self::field_bytes(&field.ty)?;
            if !matches!(width, 1 | 2 | 4 | 8) || at + width as i64 > *total as i64 {
                return None;
            }
            let mut mask: u64 = 0;
            for index in 0..width as usize {
                mask |=
                    (bytes[at as usize + index].expect("checked above").mask as u64) << (index * 8);
            }
            let value = Self::get_read(
                reads,
                next,
                leaf,
                origin + at as i32,
                width,
                &field.ty,
                evidence,
            );
            let value = if mask != 0 {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("^"),
                        left: value,
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::U64(mask),
                                written_to_register: false,
                            },
                            ty: TypeConstraint::Integer {
                                width: width * 8,
                                signedness: Signedness::Unknown,
                                evidence: evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: evidence.clone(),
                        }),
                    },
                    ty: field.ty.clone(),
                    evidence: evidence.clone(),
                })
            } else {
                value
            };
            assignments.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: field.key.clone(),
                            receiver: Some(container.clone()),
                            is_static: false,
                        },
                        ty: field.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                    value,
                },
                evidence: evidence.clone(),
            });
            at += width as i64;
        }
        Some(assignments)
    }

    /// 标量字段占几个字节；值类型、引用说不清（不在这里切）。
    fn field_bytes(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
                _ => None,
            },
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            _ => None,
        }
    }

    /// 一段字节全是常数时按小端拼成的数；有一个不是常数（或说不清）就是 null。
    fn constant_lane(pieces: &[Option<Piece>]) -> Option<u64> {
        let mut bits: u64 = 0;
        for (index, piece) in pieces.iter().enumerate() {
            match piece {
                Some(Piece {
                    leaf: None, mask, ..
                }) => {
                    bits |= (*mask as u64) << (index * 8);
                }
                _ => return None,
            }
        }
        Some(bits)
    }

    /// 逐字节的按位运算：结果的每个字节只取决于两个操作数同一位置的字节。
    fn is_bytewise(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "^" | "&" | "|"))
    }

    fn is_shuffle(name: &str) -> bool {
        matches!(
            name,
            "arm64.ushll"
                | "arm64.uxtl"
                | "arm64.xtn"
                | "arm64.ext"
                | "arm64.rev16"
                | "arm64.rev32"
                | "arm64.rev64"
                | "arm64.zip1"
                | "arm64.zip2"
                | "arm64.uzp1"
                | "arm64.uzp2"
                | "arm64.trn1"
                | "arm64.trn2"
        )
    }

    fn lane_width(part: &Arc<SemanticExpression>) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &part.kind else {
            return None;
        };
        if *access_width > 0 {
            return Some(*access_width);
        }
        match &part.ty {
            TypeConstraint::Integer { width: 1 | 8, .. } => Some(1),
            TypeConstraint::Integer { width: 16, .. } => Some(2),
            TypeConstraint::Integer { width: 32, .. } | TypeConstraint::Float { width: 32, .. } => {
                Some(4)
            }
            TypeConstraint::Integer { width: 64, .. } | TypeConstraint::Float { width: 64, .. } => {
                Some(8)
            }
            _ => None,
        }
    }

    /// 那次宽读上偏移 `offset` 处的一次窄读。
    fn narrow_read(
        leaf: &Arc<SemanticExpression>,
        offset: i32,
        width: i32,
        read: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let evidence = &read.evidence;
        let (basis, start) = match &leaf.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let at = WideAccessEvidence::read(&leaf.evidence)
                    .map(|(_, offset)| offset)
                    .unwrap_or(0);
                (receiver.clone(), at)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if arguments.len() == 2 => {
                let known = SemanticConstants::try_int64(&arguments[1]).unwrap_or(0);
                (Arc::new(arguments[0].clone()), known)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if arguments.len() == 1 => {
                (Arc::new(arguments[0].clone()), 0)
            }
            _ => panic!("不是宽读"),
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.unknown"),
                arguments: Arc::from([
                    (*basis).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(start + offset as i64),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Unknown,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: evidence.clone(),
                    },
                ]),
                access: None,
                is_slot_address: false,
                access_width: width,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: read.ty.clone(),
            evidence: evidence.clone(),
        })
    }

    /// 一颗 16 字节寄存器逐字节的来历；数组里 null 是说不清的字节。整颗都不认识就是 null。
    fn evaluate(
        expression: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<ByteProvenance> {
        if depth > 16 {
            return None;
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            let definition = definitions.get(id)?;
            return match Self::is_wide_read(definition) {
                Some(width) => Some(Self::leaf_bytes(*id, width)),
                None => Self::evaluate(definition, definitions, depth + 1),
            };
        }

        // 降层把整格搬运写成 lane 的插入 / 取出：同样只搬字节。
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "Default" && arguments.is_empty() => {
                return Some(vec![
                    Some(Piece {
                        leaf: None,
                        offset: 0,
                        mask: 0
                    });
                    REGISTER_BYTES
                ]);
            }
            SemanticExpressionKind::Constant { .. } if Self::is_zero_bits(expression) => {
                return Some(vec![
                    Some(Piece {
                        leaf: None,
                        offset: 0,
                        mask: 0
                    });
                    REGISTER_BYTES
                ]);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "insert.compound_part" && arguments.len() == 3 => {
                let inserted_lane = SemanticConstants::try_int64(&arguments[1])?;
                let unit = Self::insert_unit(expression, &arguments[2])?;
                if inserted_lane < 0 || (inserted_lane + 1) * unit as i64 > REGISTER_BYTES as i64 {
                    return None;
                }
                let host = Self::evaluate(&Arc::new(arguments[0].clone()), definitions, depth + 1)?;
                let value =
                    Self::evaluate(&Arc::new(arguments[2].clone()), definitions, depth + 1)?;
                let mut merged = host.clone();
                let start = inserted_lane as usize * unit as usize;
                merged[start..start + unit as usize].copy_from_slice(&value[..unit as usize]);
                return Some(merged);
            }
            // 每条 lane 都是同一个整数常数（movi）：寄存器总宽内逐元素铺开，之上是 0。
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width: element_bytes,
                ..
            } if name.as_ref() == "arm64.lane_splat"
                && arguments.len() == 1
                && matches!(element_bytes, 1 | 2 | 4 | 8)
                && !matches!(
                    &arguments[0].kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F32(_) | ConstValue::F64(_),
                        ..
                    }
                )
                && SemanticConstants::try_int64(&Arc::new(arguments[0].clone())).is_some() =>
            {
                let splat_type = &expression.ty;
                let element_value = SemanticConstants::try_int64(&Arc::new(arguments[0].clone()))?;
                let splat_bits = match splat_type {
                    TypeConstraint::Float { width, .. } => *width,
                    TypeConstraint::Integer { width, .. } => *width,
                    _ => 0,
                };
                if !matches!(splat_bits, 64 | 128) {
                    return None;
                }
                let mut splatted: ByteProvenance = vec![None; REGISTER_BYTES];
                for index in 0..REGISTER_BYTES {
                    let mask = if (index as i32) < splat_bits / 8 {
                        ((element_value as u64 >> ((index % *element_bytes as usize) * 8)) & 0xFF)
                            as u8
                    } else {
                        0
                    };
                    splatted[index] = Some(Piece {
                        leaf: None,
                        offset: 0,
                        mask,
                    });
                }
                return Some(splatted);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if Self::is_bytewise(expression) => {
                let left_bytes = Self::evaluate(left, definitions, depth + 1)?;
                let right_bytes = Self::evaluate(right, definitions, depth + 1)?;
                let mut combined: ByteProvenance = vec![None; REGISTER_BYTES];
                for index in 0..REGISTER_BYTES {
                    combined[index] =
                        Self::combine(operator, left_bytes[index], right_bytes[index]);
                }
                return Some(combined);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width: part_width,
                ..
            } if name.as_ref() == "load.compound_part"
                && *part_width > 0
                && arguments.len() == 2 =>
            {
                let taken = SemanticConstants::try_int64(&arguments[1])?;
                if taken < 0 || (taken + 1) * *part_width as i64 > REGISTER_BYTES as i64 {
                    return None;
                }
                let source =
                    Self::evaluate(&Arc::new(arguments[0].clone()), definitions, depth + 1)?;
                let mut lowered: ByteProvenance = vec![
                    Some(Piece {
                        leaf: None,
                        offset: 0,
                        mask: 0
                    });
                    REGISTER_BYTES
                ];
                let start = taken as usize * *part_width as usize;
                lowered[..*part_width as usize]
                    .copy_from_slice(&source[start..start + *part_width as usize]);
                return Some(lowered);
            }
            _ => {}
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !Self::is_shuffle(name) || arguments.is_empty() {
            return None;
        }
        let (element, count) = VectorFormatEvidence::read(&expression.evidence)?;
        let element = element as usize;
        let count = count as usize;
        let total = element * count;
        let first = Self::evaluate(&Arc::new(arguments[0].clone()), definitions, depth + 1)?;
        if total > REGISTER_BYTES {
            return None;
        }
        let mut result: ByteProvenance = vec![
            Some(Piece {
                leaf: None,
                offset: 0,
                mask: 0
            });
            REGISTER_BYTES
        ];

        match name.as_ref() {
            "arm64.ushll" | "arm64.uxtl" => {
                if arguments.len() >= 2 && !(SemanticConstants::try_int64(&arguments[1]) == Some(0))
                {
                    return None;
                }
                for index in 0..count {
                    let src_start = index * element / 2;
                    let dst_start = index * element;
                    result[dst_start..dst_start + element / 2]
                        .copy_from_slice(&first[src_start..src_start + element / 2]);
                }
            }
            "arm64.xtn" => {
                for index in 0..count {
                    let src_start = index * element * 2;
                    let dst_start = index * element;
                    result[dst_start..dst_start + element]
                        .copy_from_slice(&first[src_start..src_start + element]);
                }
            }
            "arm64.rev16" | "arm64.rev32" | "arm64.rev64" => {
                let group = match name.as_ref() {
                    "arm64.rev16" => 2,
                    "arm64.rev32" => 4,
                    _ => 8,
                };
                let mut start = 0usize;
                while start < total {
                    for index in 0..group / element {
                        let src_start = start + group - (index + 1) * element;
                        let dst_start = start + index * element;
                        result[dst_start..dst_start + element]
                            .copy_from_slice(&first[src_start..src_start + element]);
                    }
                    start += group;
                }
            }
            "arm64.ext" => {
                if arguments.len() != 3 {
                    return None;
                }
                let from = SemanticConstants::try_int64(&arguments[2])?;
                if from < 0 || from as usize > total {
                    return None;
                }
                let second =
                    Self::evaluate(&Arc::new(arguments[1].clone()), definitions, depth + 1)?;
                for index in 0..total {
                    let at = from as usize + index;
                    result[index] = if at < total {
                        first[at]
                    } else {
                        second[at - total]
                    };
                }
            }
            _ => {
                if arguments.len() < 2 {
                    return None;
                }
                let second =
                    Self::evaluate(&Arc::new(arguments[1].clone()), definitions, depth + 1)?;
                let put =
                    |result: &mut ByteProvenance, to: usize, source: &ByteProvenance, at: usize| {
                        result[to * element..to * element + element]
                            .copy_from_slice(&source[at * element..at * element + element]);
                    };
                for index in 0..count / 2 {
                    match name.as_ref() {
                        "arm64.zip1" => {
                            put(&mut result, 2 * index, &first, index);
                            put(&mut result, 2 * index + 1, &second, index);
                        }
                        "arm64.zip2" => {
                            put(&mut result, 2 * index, &first, count / 2 + index);
                            put(&mut result, 2 * index + 1, &second, count / 2 + index);
                        }
                        "arm64.uzp1" => {
                            put(&mut result, index, &first, 2 * index);
                            put(&mut result, count / 2 + index, &second, 2 * index);
                        }
                        "arm64.uzp2" => {
                            put(&mut result, index, &first, 2 * index + 1);
                            put(&mut result, count / 2 + index, &second, 2 * index + 1);
                        }
                        "arm64.trn1" => {
                            put(&mut result, 2 * index, &first, 2 * index);
                            put(&mut result, 2 * index + 1, &second, 2 * index);
                        }
                        "arm64.trn2" => {
                            put(&mut result, 2 * index, &first, 2 * index + 1);
                            put(&mut result, 2 * index + 1, &second, 2 * index + 1);
                        }
                        _ => {}
                    }
                }
            }
        }
        Some(result)
    }

    /// 一个字节上的按位运算：常数与常数直接算；读来的字节异或常数把常数并进异或掩码，与 0xFF / 或 0 不变，与 0 / 或 0xFF 是常数；其余说不清。
    fn combine(bitwise: &str, left: Option<Piece>, right: Option<Piece>) -> Option<Piece> {
        let a = left?;
        let b = right?;
        if a.leaf.is_none() && b.leaf.is_none() {
            let mask = match bitwise {
                "^" => a.mask ^ b.mask,
                "&" => a.mask & b.mask,
                _ => a.mask | b.mask,
            };
            return Some(Piece {
                leaf: None,
                offset: 0,
                mask,
            });
        }
        if a.leaf.is_some() && b.leaf.is_some() {
            return None;
        }
        let (read, constant) = if a.leaf.is_some() {
            (a, b.mask)
        } else {
            (b, a.mask)
        };
        match bitwise {
            "^" => Some(Piece {
                mask: read.mask ^ constant,
                ..read
            }),
            "&" if constant == 0xFF => Some(read),
            "&" if constant == 0 => Some(Piece {
                leaf: None,
                offset: 0,
                mask: 0,
            }),
            "|" if constant == 0 => Some(read),
            "|" if constant == 0xFF => Some(Piece {
                leaf: None,
                offset: 0,
                mask: 0xFF,
            }),
            _ => None,
        }
    }

    /// 插入的一格多宽：记在插入上的听它；没记的按插进来的值。
    fn insert_unit(insert: &Arc<SemanticExpression>, inserted: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &insert.kind else {
            return None;
        };
        if *access_width > 0 {
            return Some(*access_width);
        }
        match &inserted.kind {
            SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } if *access_width > 0 => {
                Some(*access_width)
            }
            _ if matches!(&inserted.ty, TypeConstraint::Float { width: 32, .. }) => Some(4),
            _ if matches!(&inserted.ty, TypeConstraint::Float { width: 64, .. }) => Some(8),
            _ => None,
        }
    }

    fn is_zero_bits(constant: &Arc<SemanticExpression>) -> bool {
        if SemanticConstants::try_int64(constant) == Some(0) {
            return true;
        }
        match &constant.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(v),
                ..
            } => v.to_bits() == 0,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(v),
                ..
            } => v.to_bits() == 0,
            _ => false,
        }
    }

    /// 一次记着宽度的读：比字段宽的字段读（宽度在证据上），或还没解析的 `ldr s / d / q`。
    fn is_wide_read(definition: &Arc<SemanticExpression>) -> Option<i32> {
        match &definition.kind {
            SemanticExpressionKind::Field {
                receiver: Some(_), ..
            } => WideAccessEvidence::read(&definition.evidence).map(|(width, _)| width),
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && *access_width > 0
                && (arguments.len() == 1
                    || (arguments.len() == 2
                        && matches!(
                            &arguments[1].kind,
                            SemanticExpressionKind::Constant { .. }
                        ))) =>
            {
                Some(*access_width)
            }
            _ => None,
        }
    }

    fn leaf_bytes(leaf: i32, width: i32) -> ByteProvenance {
        (0..REGISTER_BYTES)
            .map(|index| {
                if (index as i32) < width {
                    Some(Piece {
                        leaf: Some(leaf),
                        offset: index as i32,
                        mask: 0,
                    })
                } else {
                    Some(Piece {
                        leaf: None,
                        offset: 0,
                        mask: 0,
                    })
                }
            })
            .collect()
    }
}
