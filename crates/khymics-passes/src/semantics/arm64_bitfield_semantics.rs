//! Port of `Khymics.Decompiler/Semantics/Arm64BitfieldSemantics.cs` (166 lines).

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;

/// ARM64 位域指令按 ARM 架构手册的定义写成移位与掩码（R 是寄存器宽度，M = 2^w - 1）。
pub struct Arm64BitfieldSemantics;

impl Arm64BitfieldSemantics {
    pub fn lower(intrinsic: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        let evidence = intrinsic.evidence.clone();

        let mut owned: Vec<SemanticExpression> = arguments.to_vec();
        if owned
            .iter()
            .any(|argument| !matches!(argument.kind, SemanticExpressionKind::Constant { .. }))
            && matches!(
                name.as_ref(),
                "arm64.ubfx"
                    | "arm64.sbfx"
                    | "arm64.ubfiz"
                    | "arm64.sbfiz"
                    | "arm64.bfi"
                    | "arm64.bfxil"
                    | "arm64.bfc"
            )
        {
            owned = owned
                .iter()
                .cloned()
                .map(|argument| Self::as_integer(&argument, &evidence))
                .collect();
        }
        let args: Vec<Arc<SemanticExpression>> =
            owned.iter().map(|a| Arc::new(a.clone())).collect();

        match name.as_ref() {
            "arm64.ubfx" | "arm64.sbfx" | "arm64.ubfiz" | "arm64.sbfiz" if args.len() == 3 => {
                let (source, lsb_argument, width_argument) = (&args[0], &args[1], &args[2]);
                let (lsb, width, register) = Self::field(
                    lsb_argument,
                    width_argument,
                    Self::register_width(intrinsic, source),
                )?;
                let ty = TypeConstraint::Integer {
                    width: register,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                Some(match name.as_ref() {
                    "arm64.ubfx" => Self::and(
                        Self::shift(">>u", source.clone(), lsb, &ty, &evidence),
                        Self::mask(width, register, &evidence),
                        &ty,
                        &evidence,
                    ),
                    "arm64.sbfx" => Self::shift(
                        ">>",
                        Self::shift(
                            "<<",
                            if register == 32 {
                                Self::narrow_to_32(source, &evidence)
                            } else {
                                source.clone()
                            },
                            register - lsb - width,
                            &ty,
                            &evidence,
                        ),
                        register - width,
                        &ty,
                        &evidence,
                    ),
                    "arm64.ubfiz" => Self::shift(
                        "<<",
                        Self::and(
                            source.clone(),
                            Self::mask(width, register, &evidence),
                            &ty,
                            &evidence,
                        ),
                        lsb,
                        &ty,
                        &evidence,
                    ),
                    _ => Self::shift(
                        "<<",
                        Self::sign_extend_low(source, width, register, &ty, &evidence),
                        lsb,
                        &ty,
                        &evidence,
                    ),
                })
            }
            "arm64.bfc" if args.len() == 3 => {
                let (dest, bfc_lsb, bfc_width) = (&args[0], &args[1], &args[2]);
                let (lsb, width, register) =
                    Self::field(bfc_lsb, bfc_width, Self::register_width(intrinsic, dest))?;
                let ty = TypeConstraint::Integer {
                    width: register,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                let mask = Self::mask_value(width, register);
                Some(Self::and(
                    dest.clone(),
                    Self::constant(
                        (!(mask << lsb)) & Self::register_mask(register),
                        register,
                        &evidence,
                    ),
                    &ty,
                    &evidence,
                ))
            }
            "arm64.bfi" | "arm64.bfxil" if args.len() == 4 => {
                let (destination, source, lsb_argument, width_argument) =
                    (&args[0], &args[1], &args[2], &args[3]);
                let (lsb, width, register) = Self::field(
                    lsb_argument,
                    width_argument,
                    Self::register_width(intrinsic, destination),
                )?;
                let ty = TypeConstraint::Integer {
                    width: register,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                let mask = Self::mask_value(width, register);
                if name.as_ref() == "arm64.bfi" {
                    let kept = Self::and(
                        destination.clone(),
                        Self::constant(
                            (!(mask << lsb)) & Self::register_mask(register),
                            register,
                            &evidence,
                        ),
                        &ty,
                        &evidence,
                    );
                    let inserted = Self::shift(
                        "<<",
                        Self::and(
                            source.clone(),
                            Self::mask(width, register, &evidence),
                            &ty,
                            &evidence,
                        ),
                        lsb,
                        &ty,
                        &evidence,
                    );
                    Some(Self::binary("|", kept, inserted, &ty, &evidence))
                } else {
                    let high = Self::and(
                        destination.clone(),
                        Self::constant(
                            (!mask) & Self::register_mask(register),
                            register,
                            &evidence,
                        ),
                        &ty,
                        &evidence,
                    );
                    let low = Self::and(
                        Self::shift(">>u", source.clone(), lsb, &ty, &evidence),
                        Self::mask(width, register, &evidence),
                        &ty,
                        &evidence,
                    );
                    Some(Self::binary("|", high, low, &ty, &evidence))
                }
            }
            _ => None,
        }
    }

    /// 布尔进位运算要先变成 0/1。
    fn as_integer(value: &SemanticExpression, evidence: &EvidenceSet) -> SemanticExpression {
        fn choose(
            condition: SemanticExpression,
            when_true: i64,
            when_false: i64,
            ty: &TypeConstraint,
            evidence: &EvidenceSet,
        ) -> SemanticExpression {
            SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ssa.select"),
                    arguments: Arc::from(vec![
                        condition,
                        SemanticExpression::constant(
                            ConstValue::I32(when_true as i32),
                            ty.clone(),
                            evidence.clone(),
                        ),
                        SemanticExpression::constant(
                            ConstValue::I32(when_false as i32),
                            ty.clone(),
                            evidence.clone(),
                        ),
                    ]),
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
                ty.clone(),
                evidence.clone(),
            )
        }

        let ty = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        match &value.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "~" | "!")
                    && matches!(&operand.ty, TypeConstraint::Integer { width: 1, .. }) =>
            {
                choose((**operand).clone(), 0, 1, &ty, evidence)
            }
            _ if matches!(&value.ty, TypeConstraint::Integer { width: 1, .. }) => {
                choose(value.clone(), 1, 0, &ty, evidence)
            }
            _ => value.clone(),
        }
    }

    /// 寄存器宽度：结果的整数宽度，其次是操作数的；都说不清按 64 位。
    fn register_width(intrinsic: &SemanticExpression, operand: &SemanticExpression) -> i32 {
        match &intrinsic.ty {
            TypeConstraint::Integer { width, .. } if *width == 32 || *width == 64 => *width,
            _ => match &operand.ty {
                TypeConstraint::Integer { width, .. } if *width == 32 || *width == 64 => *width,
                _ => 64,
            },
        }
    }

    fn field(
        lsb_argument: &SemanticExpression,
        width_argument: &SemanticExpression,
        register: i32,
    ) -> Option<(i32, i32, i32)> {
        let lsb = SemanticConstants::try_int64(lsb_argument)?;
        let width = SemanticConstants::try_int64(width_argument)?;
        if lsb >= 0 && width >= 1 && lsb + width <= 64 {
            Some((
                lsb as i32,
                width as i32,
                if lsb + width > register as i64 {
                    64
                } else {
                    register
                },
            ))
        } else {
            None
        }
    }

    fn mask_value(width: i32, _register: i32) -> i64 {
        if width >= 64 { -1 } else { (1i64 << width) - 1 }
    }

    fn register_mask(register: i32) -> i64 {
        if register >= 64 {
            -1
        } else {
            (1i64 << register) - 1
        }
    }

    fn mask(width: i32, register: i32, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        Self::constant(Self::mask_value(width, register), register, evidence)
    }

    fn constant(value: i64, register: i32, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: if register == 32 {
                    ConstValue::I32(value as i32)
                } else {
                    ConstValue::I64(value)
                },
                written_to_register: false,
            },
            TypeConstraint::Integer {
                width: register,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        ))
    }

    fn binary(
        operator: &str,
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from(operator),
                left,
                right,
            },
            ty.clone(),
            evidence.clone(),
        ))
    }

    fn and(
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Self::binary("&", left, right, ty, evidence)
    }

    fn shift(
        operator: &str,
        value: Arc<SemanticExpression>,
        amount: i32,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if amount == 0 {
            return value;
        }
        Self::binary(
            operator,
            value,
            Arc::new(SemanticExpression::constant(
                ConstValue::I64(amount as i64),
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence.clone(),
            )),
            ty,
            evidence,
        )
    }

    fn narrow_to_32(
        value: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width <= 32) {
            value.clone()
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: value.clone(),
                },
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence.clone(),
            ))
        }
    }

    /// 低 w 位按符号扩展到寄存器宽度。
    fn sign_extend_low(
        value: &Arc<SemanticExpression>,
        width: i32,
        register: i32,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if width == register {
            return value.clone();
        }
        if width == 32 && register == 64 {
            let narrow = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: value.clone(),
                },
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence.clone(),
            ));
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("sign_extend"),
                    operand: narrow,
                },
                ty.clone(),
                evidence.clone(),
            ));
        }
        Self::shift(
            ">>",
            Self::shift("<<", value.clone(), register - width, ty, evidence),
            register - width,
            ty,
            evidence,
        )
    }
}
