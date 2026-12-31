//! Port of `Khymics.Decompiler/Semantics/LaneInserts.cs`.
//!
//! 按 lane 拼出来的向量值（`insert.compound_part(底座, k, x)` 一层套一层）上按字节位置取一段。
//! 插入的下标 k 以那次插入自己的 lane 宽为单位（ARM ARM：`INS Vd.Ts[i], …` 的 i 数的是 Ts 宽的元素——
//! `mov v4.d[1], v0.d[0]` 写的是字节 8..16，`mov v4.s[1], v1.s[0]` 写的是字节 4..8），降层把这个宽度记在插入上。
//! 按「第几个 4 字节格」来问的趟（宽写按字段切、HFA 打包）拿自己的格号直接去比 k，8 字节的插入就错位：
//! Cinemachine `CameraState.Default` 把 `(zero.y, zero.z | identity.x, identity.y)` 拼进 q4 再一次写 16 字节，
//! 第 1 格（zero.z）读成了 d 插入的那一格（identity.x），第 2、3 格解不出。这里一律换算成字节区间。
//!
//! NOTE(port): `InstanceOffsetFields.Float32Stride` (= 4 in C#) is inlined as
//! `4` until that F2 file lands its constants; `out SemanticExpression? piece`
//! maps to the second element of the returned tuple.

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;

pub const WRITE: &str = "insert.compound_part";
pub const READ: &str = "load.compound_part";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    /// 这串插入没碰这一段：值在底座里。
    Untouched,
    /// 这一段正好是一次插入的值，或它里面对齐的一截。
    Piece,
    /// 被插入盖住了一部分，或对不齐：说不出是哪颗值。
    Mixed,
}

pub struct LaneInserts;

impl LaneInserts {
    /// 一次插入的 lane 字节宽：降层按目的寄存器的元素记在插入上；没记时按插入值的宽度，但从别的寄存器取出来的 lane
    /// （`load.compound_part`）类型照抄那颗寄存器整体，不可信。不知道为 0。
    pub fn unit_bytes(insert: &SemanticExpression) -> i32 {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            access_width,
            ..
        } = &insert.kind
        else {
            return 0;
        };
        if *access_width > 0 {
            return *access_width;
        }
        if arguments.len() == 3 {
            let value = &arguments[2];
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                access_width: 0,
                ..
            } = &value.kind
                && name.as_ref() == READ
            {
                return 0;
            }
            return Self::value_bytes(value);
        }
        0
    }

    /// 值的字节宽：访存带宽度时按它，否则按标量类型。不知道为 0。
    pub fn value_bytes(value: &SemanticExpression) -> i32 {
        if let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &value.kind
            && *access_width > 0
        {
            return *access_width;
        }
        match &value.ty {
            TypeConstraint::Float { width, .. } => width / 8,
            TypeConstraint::Integer { width, .. } if matches!(width, 32 | 64) => width / 8,
            _ => 0,
        }
    }

    /// 一次按 lane 取值（`load.compound_part(v, k)`）的 lane 字节宽：降层记在读上的按它（`mov v6.d[1], v3.d[1]` 取的是 8 字节一格），
    /// 没记的一律按 4 字节一格数（降层的口径；类型常照抄源寄存器整体，不能拿来量）。
    pub fn read_unit_bytes(read: &SemanticExpression) -> i32 {
        if let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &read.kind
            && *access_width > 0
        {
            return *access_width;
        }
        4 // InstanceOffsetFields.Float32Stride
    }

    /// 插入链 `chain` 上字节 `[offset, offset + width)` 的值。只看 `chain` 本身这一串嵌套的插入，
    /// 不顺着局部往下追。单位不明的插入按提问的宽度当单位（与旧口径一致）。
    pub fn at(
        chain: &Arc<SemanticExpression>,
        offset: i32,
        width: i32,
        evidence: &EvidenceSet,
    ) -> (Reach, Option<Arc<SemanticExpression>>) {
        let mut current = chain.clone();
        for _depth in 0..16 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            else {
                return (Reach::Untouched, None);
            };
            if name.as_ref() != WRITE || arguments.len() != 3 {
                return (Reach::Untouched, None);
            }
            let Some(lane) = SemanticConstants::try_int64(&arguments[1]) else {
                return (Reach::Untouched, None);
            };
            if lane < 0 {
                return (Reach::Untouched, None);
            }
            let host = Arc::new(arguments[0].clone());
            let inserted = Arc::new(arguments[2].clone());
            let unit = match Self::unit_bytes(&current) {
                u if u > 0 => u,
                _ => width,
            };
            let start = lane as i32 * unit;
            if start + unit <= offset || offset + width <= start {
                current = host;
                continue;
            }
            if start == offset && unit == width {
                return (Reach::Piece, Some(inserted));
            }
            if start <= offset && offset + width <= start + unit && (offset - start) % width == 0 {
                let piece = Self::part(
                    &inserted,
                    unit,
                    ((offset - start) / width) as i64,
                    width,
                    evidence,
                );
                return (Reach::Piece, Some(piece));
            }
            return (Reach::Mixed, None);
        }
        (Reach::Mixed, None)
    }

    /// 一颗 `unit` 字节的值里第 `part` 段 `width` 字节。那颗值本身是从别的寄存器按
    /// `unit` 字节一格取的第 k 格（`mov v6.d[1], v3.d[1]`）时，直接写成那颗寄存器按 `width` 字节数的格：
    /// 套着写的话，只按一种宽度数下标的趟会把里面那层的格号读错。
    pub fn part(
        whole: &Arc<SemanticExpression>,
        unit: i32,
        part: i64,
        width: i32,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let mut whole = whole.clone();
        let mut part = part;
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width: element,
            ..
        } = &whole.kind
            && name.as_ref() == READ
            && *element == unit
            && arguments.len() == 2
            && let Some(wide) = SemanticConstants::try_int64(&arguments[1])
            && wide >= 0
        {
            whole = Arc::new(arguments[0].clone());
            part = wide * (unit / width) as i64 + part;
        }

        let ty = if matches!(width, 4 | 8) {
            TypeConstraint::Float {
                width: width * 8,
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::Integer {
                width: width * 8,
                signedness: Signedness::Unknown,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(READ),
                arguments: Arc::from([
                    (*whole).clone(),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(part),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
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
            ty,
            evidence: evidence.clone(),
        })
    }
}
