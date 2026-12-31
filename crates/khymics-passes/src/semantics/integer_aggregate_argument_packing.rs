//! Port of `Khymics.Decompiler/Semantics/IntegerAggregateArgumentPacking.cs`.
//!
//! 非 HFA、9–16 字节的值类型实参按 AAPCS64 放进两个通用寄存器。低寄存器是前 8 字节，高寄存器是剩下的字段。
//! 字段都是整数、枚举或引用时，收成 `new T(字段…)`。引用 / 指针字段在 8 字节对齐处正好占一个寄存器的整格，
//! 那个寄存器就是它。有对不上的字段（浮点在通用寄存器里要重解释位型）就放弃，留给原来的整数。
//! 1–8 字节单寄存器值类型同理（`TryPackSingleRegister`）。
//!
//! NOTE(port): C# `fields is ITrivialConstructorLookup` 下行转型在 Rust 里没有，
//! 故 `try_pack` / `try_pack_single_register` 增加 `constructors` 参数（同一适配器对象）。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::register_lanes::LANE_BYTES;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{
    IInstanceFieldLookup, ITrivialConstructorLookup, InstanceFieldBinding,
};

pub struct IntegerAggregateArgumentPacking;

impl IntegerAggregateArgumentPacking {
    /// 1–8 字节单寄存器值类型（如 `struct Bubble { int a; int b; }`、`Nullable<int>`、`Vector2Int`、`Color32`）：
    /// 按与双寄存器聚合相同的字段切分逻辑把单个 64 位打包值（如 `bg | (text << 32)`）拆回 `new T(字段…)`。
    #[allow(clippy::too_many_arguments)]
    pub fn try_pack_single_register(
        declared: &TypeConstraint,
        size: i32,
        word: &SemanticExpression,
        fields: &dyn IInstanceFieldLookup,
        constructors: Option<&dyn ITrivialConstructorLookup>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if !(1..=8).contains(&size) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = declared else {
            return None;
        };
        if super::frame_byte_intervals::FrameByteIntervals::is_by_ref_like_type(
            owner,
            Some(fields),
        ) {
            return None;
        }

        if let Some(nullable) = Self::nullable_normalized(owner)
            && let Some(value_fields) = fields.value_type_instance_fields(owner, None)
            && value_fields.len() == 2
        {
            let _ = nullable;
            let f0 = &value_fields[0];
            let f1 = &value_fields[1];
            let f0_is_has = Self::is_nullable_has_value_field(&f0.key, &f0.ty);
            let f1_is_has = !f0_is_has && Self::is_nullable_has_value_field(&f1.key, &f1.ty);
            if f0_is_has || f1_is_has {
                let (has_field, val_field) = if f0_is_has { (f0, f1) } else { (f1, f0) };
                if let Some(val_bytes) = Self::field_bytes(&val_field.ty)
                    && let Some(present) =
                        Self::slice(word, has_field.offset * 8, 1, &has_field.ty, evidence)
                    && let Some(carried) = Self::slice(
                        word,
                        val_field.offset * 8,
                        val_bytes,
                        &val_field.ty,
                        evidence,
                    )
                {
                    if let Some(known) = SemanticConstants::try_int64(word) {
                        let has_byte = (known >> (has_field.offset * 8)) & 0xFF;
                        return Some(if has_byte == 0 {
                            Self::default_expr(declared, evidence)
                        } else {
                            Self::new_object(
                                owner,
                                vec![(*carried).clone()],
                                declared,
                                evidence,
                                vec![],
                                vec![val_field.ty.clone()],
                            )
                        });
                    }
                    return Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("cselect"),
                            arguments: Arc::from([
                                SemanticExpression {
                                    kind: SemanticExpressionKind::Binary {
                                        operator: Arc::from("!="),
                                        left: present,
                                        right: Arc::new(Self::constant(0, evidence)),
                                    },
                                    ty: TypeConstraint::Integer {
                                        width: 1,
                                        signedness: Signedness::Unsigned,
                                        evidence: evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    evidence: evidence.clone(),
                                },
                                (*Self::new_object(
                                    owner,
                                    vec![(*carried).clone()],
                                    declared,
                                    evidence,
                                    vec![],
                                    vec![val_field.ty.clone()],
                                ))
                                .clone(),
                                (*Self::default_expr(declared, evidence)).clone(),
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
                        ty: declared.clone(),
                        evidence: evidence.clone(),
                    }));
                }
            }
        }

        let mut arguments: Vec<SemanticExpression> = Vec::new();
        let mut member_keys: Vec<FieldKey> = Vec::new();
        let mut field_types: Vec<TypeConstraint> = Vec::new();
        let mut saw_padding = false;
        let mut cursor = 0i32;
        while cursor < size {
            let Some(field) = fields.find_instance_field(owner, cursor as i64, None) else {
                let has_fields = !fields.instance_fields_at(owner, cursor as i64, None).is_empty()
                    || fields.value_type_instance_fields(owner, None).is_some_and(|layout| {
                        layout.iter().any(|binding| binding.offset == cursor)
                    });
                if has_fields {
                    return None;
                }
                saw_padding = true;
                cursor += 1;
                continue;
            };
            if matches!(
                &field.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            ) {
                if cursor != 0
                    || size != LANE_BYTES
                    || matches!(word.ty, TypeConstraint::ManagedValue { .. })
                {
                    return None;
                }
                arguments.push(word.clone());
                member_keys.push(field.key.clone());
                field_types.push(field.ty.clone());
                cursor += LANE_BYTES;
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: nested_key, .. } = &field.ty
                && let Some(nested_width) = fields.unboxed_instance_size(nested_key, None)
                && (1..=8).contains(&nested_width)
                && cursor + nested_width <= size
                && cursor + nested_width <= LANE_BYTES
            {
                let offset = cursor;
                let nested_piece = if offset == 0
                    && matches!(
                        &word.ty,
                        TypeConstraint::ManagedValue { ty: lane_key, .. }
                            if TypeKey::same_definition(lane_key, nested_key)
                    )
                {
                    Arc::new(word.clone())
                } else {
                    let shifted = if offset == 0 {
                        Arc::new(word.clone())
                    } else {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from(">>"),
                                left: Arc::new(word.clone()),
                                right: Arc::new(Self::constant((offset * 8) as i64, evidence)),
                            },
                            ty: TypeConstraint::Integer {
                                width: LANE_BYTES * 8,
                                signedness: Signedness::Unsigned,
                                evidence: evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: evidence.clone(),
                        })
                    };
                    Self::try_pack_single_register(
                        &field.ty,
                        nested_width,
                        &shifted,
                        fields,
                        constructors,
                        evidence,
                    )?
                };
                arguments.push((*nested_piece).clone());
                member_keys.push(field.key.clone());
                field_types.push(field.ty.clone());
                cursor += nested_width;
                continue;
            }
            let Some(width) = Self::field_bytes(&field.ty) else {
                return None;
            };
            if cursor + width > size {
                return None;
            }
            let Some(piece) = Self::slice(word, cursor * 8, width, &field.ty, evidence) else {
                return None;
            };
            arguments.push((*piece).clone());
            member_keys.push(field.key.clone());
            field_types.push(field.ty.clone());
            cursor += width;
        }
        if arguments.is_empty() {
            return None;
        }

        let use_initializer = Self::use_initializer(constructors, owner, &arguments, &member_keys, saw_padding);
        if use_initializer
            && Self::is_framework_struct_with_inaccessible_fields(owner, &member_keys)
        {
            return None;
        }
        Some(Self::new_object(
            owner,
            arguments,
            declared,
            evidence,
            if use_initializer {
                member_keys
            } else {
                Vec::new()
            },
            field_types,
        ))
    }

    pub fn try_pack(
        declared: &TypeConstraint,
        size: i32,
        low: &SemanticExpression,
        high: &SemanticExpression,
        fields: &dyn IInstanceFieldLookup,
        constructors: Option<&dyn ITrivialConstructorLookup>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if size <= 8 || size > 16 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = declared else {
            return None;
        };
        if super::frame_byte_intervals::FrameByteIntervals::is_by_ref_like_type(
            owner,
            Some(fields),
        ) {
            return None;
        }

        // Nullable<T>（16 字节的那种）：按字段名/类型识别哪一格是 hasValue，绝不能硬编码 0/8。
        if Self::nullable_normalized(owner).is_some()
            && let Some(field0) = fields.find_instance_field(owner, 0, None)
            && let Some(field8) = fields.find_instance_field(owner, LANE_BYTES as i64, None)
        {
            let has_at0 = Self::binding_is_has_value(&field0);
            let has_at8 = !has_at0 && Self::binding_is_has_value(&field8);
            if has_at0 || has_at8 {
                let (has_field, val_field) = if has_at0 {
                    (&field0, &field8)
                } else {
                    (&field8, &field0)
                };
                let (has_reg, val_reg) = if has_at0 { (low, high) } else { (high, low) };
                if let Some(present) = Self::slice(has_reg, 0, 1, &has_field.ty, evidence)
                    && let Some(carried) =
                        Self::slice(val_reg, 0, LANE_BYTES, &val_field.ty, evidence)
                {
                    if let Some(known) = SemanticConstants::try_int64(has_reg) {
                        return Some(if known & 0xFF == 0 {
                            Self::default_expr(declared, evidence)
                        } else {
                            Self::new_object(
                                owner,
                                vec![(*carried).clone()],
                                declared,
                                evidence,
                                vec![],
                                vec![val_field.ty.clone()],
                            )
                        });
                    }
                    return Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("cselect"),
                            arguments: Arc::from([
                                SemanticExpression {
                                    kind: SemanticExpressionKind::Binary {
                                        operator: Arc::from("!="),
                                        left: present,
                                        right: Arc::new(Self::constant(0, evidence)),
                                    },
                                    ty: TypeConstraint::Integer {
                                        width: 1,
                                        signedness: Signedness::Unsigned,
                                        evidence: evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    evidence: evidence.clone(),
                                },
                                (*Self::new_object(
                                    owner,
                                    vec![(*carried).clone()],
                                    declared,
                                    evidence,
                                    vec![],
                                    vec![val_field.ty.clone()],
                                ))
                                .clone(),
                                (*Self::default_expr(declared, evidence)).clone(),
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
                        ty: declared.clone(),
                        evidence: evidence.clone(),
                    }));
                }
            }
        }

        let mut arguments: Vec<SemanticExpression> = Vec::new();
        let mut member_keys: Vec<FieldKey> = Vec::new();
        let mut field_types: Vec<TypeConstraint> = Vec::new();
        let mut saw_padding = false;
        let mut cursor = 0i32;
        while cursor < size {
            let Some(field) = fields.find_instance_field(owner, cursor as i64, None) else {
                let has_fields = !fields.instance_fields_at(owner, cursor as i64, None).is_empty()
                    || fields.value_type_instance_fields(owner, None).is_some_and(|layout| {
                        layout.iter().any(|binding| binding.offset == cursor)
                    });
                if has_fields {
                    // 字段歧义：保留原始位，等整值来源定型后由寄存器求解器还原。
                    let base = Self::default_expr(declared, evidence);
                    let with_low = super::register_lanes::RegisterLanes::insert_lane(
                        &base, 0, low, evidence,
                    );
                    let with_high = super::register_lanes::RegisterLanes::insert_lane(
                        &with_low, 1, high, evidence,
                    );
                    return Some(with_high);
                }
                // 仅跳过布局中的填充。
                saw_padding = true;
                cursor += 1;
                continue;
            };
            if matches!(
                &field.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            ) {
                let lane = if cursor < LANE_BYTES { low } else { high };
                if cursor % LANE_BYTES != 0
                    || cursor + LANE_BYTES > size
                    || matches!(lane.ty, TypeConstraint::ManagedValue { .. })
                {
                    return None;
                }
                arguments.push(lane.clone());
                member_keys.push(field.key.clone());
                field_types.push(field.ty.clone());
                cursor += LANE_BYTES;
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: nested_key, .. } = &field.ty
                && let Some(nested_width) = fields.unboxed_instance_size(nested_key, None)
                && (1..=8).contains(&nested_width)
                && cursor + nested_width <= size
                && (cursor % LANE_BYTES) + nested_width <= LANE_BYTES
            {
                let lane = if cursor < LANE_BYTES { low } else { high };
                let offset = cursor % LANE_BYTES;
                let nested_piece = if offset == 0
                    && matches!(
                        &lane.ty,
                        TypeConstraint::ManagedValue { ty: lane_key, .. }
                            if TypeKey::same_definition(lane_key, nested_key)
                    )
                {
                    Arc::new(lane.clone())
                } else {
                    let shifted = if offset == 0 {
                        Arc::new(lane.clone())
                    } else {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from(">>"),
                                left: Arc::new(lane.clone()),
                                right: Arc::new(Self::constant((offset * 8) as i64, evidence)),
                            },
                            ty: TypeConstraint::Integer {
                                width: LANE_BYTES * 8,
                                signedness: Signedness::Unsigned,
                                evidence: evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            evidence: evidence.clone(),
                        })
                    };
                    Self::try_pack_single_register(
                        &field.ty,
                        nested_width,
                        &shifted,
                        fields,
                        constructors,
                        evidence,
                    )?
                };
                arguments.push((*nested_piece).clone());
                member_keys.push(field.key.clone());
                field_types.push(field.ty.clone());
                cursor += nested_width;
                continue;
            }
            let Some(width) = Self::field_bytes(&field.ty) else {
                return None;
            };
            if cursor + width > size {
                return None;
            }
            let lane = if cursor < LANE_BYTES { low } else { high };
            let bit_offset = (cursor % LANE_BYTES) * 8;
            let Some(piece) = Self::slice(lane, bit_offset, width, &field.ty, evidence) else {
                return None;
            };
            arguments.push((*piece).clone());
            member_keys.push(field.key.clone());
            field_types.push(field.ty.clone());
            cursor += width;
        }
        if arguments.is_empty() {
            return None;
        }

        let use_initializer = Self::use_initializer(constructors, owner, &arguments, &member_keys, saw_padding);
        if use_initializer
            && Self::is_framework_struct_with_inaccessible_fields(owner, &member_keys)
        {
            return None;
        }
        Some(Self::new_object(
            owner,
            arguments,
            declared,
            evidence,
            if use_initializer {
                member_keys
            } else {
                Vec::new()
            },
            field_types,
        ))
    }

    /// 4 字节对齐的 arm32 拆分聚合实参（寄存器 + 出参栈）：按连续 32 位字重拼成 `new T(字段…)`。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_pack_arm32_words(
        declared: &TypeConstraint,
        size: i32,
        words: &[SemanticExpression],
        fields: &dyn IInstanceFieldLookup,
        constructors: Option<&dyn ITrivialConstructorLookup>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if size <= 0 || size > 64 || (words.len() as i32) * 4 < size {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = declared else {
            return None;
        };

        let trace = std::env::var_os("IL2CPP_TRACE_ARM32_PACK").is_some();
        let mut arguments: Vec<SemanticExpression> = Vec::new();
        let mut member_keys: Vec<FieldKey> = Vec::new();
        let mut field_types: Vec<TypeConstraint> = Vec::new();
        let mut saw_padding = false;
        let mut cursor = 0i32;
        while cursor < size {
            let Some(field) = fields.find_instance_field(owner, cursor as i64, None) else {
                saw_padding = true;
                cursor += 1;
                continue;
            };
            let Some(word) = words.get((cursor / 4) as usize) else {
                if trace {
                    eprintln!("[arm32.pack] {owner:?} size={size} missing word at cursor={cursor}");
                }
                return None;
            };
            if matches!(
                &field.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            ) {
                if cursor % 4 != 0 || cursor + 4 > size {
                    return None;
                }
                arguments.push(word.clone());
                member_keys.push(field.key.clone());
                field_types.push(field.ty.clone());
                cursor += 4;
                continue;
            }
            let Some(width) = Self::field_bytes(&field.ty).or_else(|| {
                if matches!(&field.ty, TypeConstraint::ManagedValue { .. }) {
                    let classified = fields.classify(&field.ty);
                    (classified.size > 0 && classified.size <= 4).then_some(classified.size)
                } else {
                    None
                }
            }) else {
                if trace {
                    eprintln!(
                        "[arm32.pack] {owner:?} size={size} field {} at {cursor} unsupported type {:?}",
                        field.key.name, field.ty
                    );
                }
                return None;
            };
            if width > 4 || cursor + width > size {
                if trace {
                    eprintln!(
                        "[arm32.pack] {owner:?} size={size} field {} at {cursor} width={width}",
                        field.key.name
                    );
                }
                return None;
            }
            let bit_offset = (cursor % 4) * 8;
            let Some(piece) = Self::slice(word, bit_offset, width, &field.ty, evidence) else {
                if trace {
                    eprintln!(
                        "[arm32.pack] {owner:?} size={size} field {} at {cursor} slice failed word_ty={:?}",
                        field.key.name, word.ty
                    );
                }
                return None;
            };
            arguments.push((*piece).clone());
            member_keys.push(field.key.clone());
            field_types.push(field.ty.clone());
            cursor += width;
        }
        if arguments.is_empty() {
            if trace {
                eprintln!(
                    "[arm32.pack] {owner:?} size={size} words={} no fields found saw_padding={saw_padding}",
                    words.len()
                );
            }
            return None;
        }
        let use_initializer = Self::use_initializer(constructors, owner, &arguments, &member_keys, saw_padding);
        Some(Self::new_object(
            owner,
            arguments,
            declared,
            evidence,
            if use_initializer {
                member_keys
            } else {
                Vec::new()
            },
            field_types,
        ))
    }

    fn nullable_normalized(owner: &TypeKey) -> Option<TypeKey> {
        let normalized = PrintedGenericTypeKeys::normalize(owner.clone());
        if normalized.namespace.as_ref() == "System"
            && normalized.generic_arguments.len() == 1
            && PrintedGenericTypeKeys::strip_arity(&normalized.name) == "Nullable"
        {
            Some(normalized)
        } else {
            None
        }
    }

    fn binding_is_has_value(field: &InstanceFieldBinding) -> bool {
        Self::is_nullable_has_value_field(&field.key, &field.ty)
    }

    fn is_nullable_has_value_field(key: &FieldKey, ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean")
            || key.name.to_lowercase().contains("has")
    }

    pub(crate) fn slice(
        lane: &SemanticExpression,
        bit_offset: i32,
        byte_count: i32,
        field_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(byte_count, 1 | 2 | 4 | 8) {
            return None;
        }
        if let Some(zero) =
            Self::try_masked_zero(lane, bit_offset, byte_count, field_type, evidence)
        {
            return Some(zero);
        }
        if byte_count == 4
            && let Some((low, high)) = Self::try_or_high_shift(lane)
        {
            let piece = if bit_offset == 0 { low } else { high };
            return Some(Self::narrow(&piece, field_type, evidence));
        }

        // 寄存器里的值只标着 W 位，要的却是 W 位以外的那段：那种说法对不上，不猜。
        // 非负立即数不在此列：它的位是确定的。
        if let TypeConstraint::Integer { width: known, .. } = &lane.ty
            && bit_offset + byte_count * 8 > *known
            && !SemanticConstants::try_int64(lane).is_some_and(|immediate| immediate >= 0)
        {
            return None;
        }

        let shifted = if bit_offset == 0 {
            Arc::new(lane.clone())
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(">>"),
                    left: Arc::new(lane.clone()),
                    right: Arc::new(Self::constant(bit_offset as i64, evidence)),
                },
                ty: Self::integer_type(64, evidence),
                evidence: evidence.clone(),
            })
        };
        Some(Self::narrow(&shifted, field_type, evidence))
    }

    /// `a | (b << 32)` 是两个 32 位字段拼进一个寄存器。
    fn try_or_high_shift(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if operator.as_ref() != "|" {
            return None;
        }
        if let Some(high) = Self::shifted_by32(right) {
            return Some((left.clone(), high));
        }
        if let Some(high) = Self::shifted_by32(left) {
            return Some((right.clone(), high));
        }
        None
    }

    fn shifted_by32(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if matches!(operator.as_ref(), "<<" | "<<u")
            && SemanticConstants::try_int64(right) == Some(32)
        {
            Some(left.clone())
        } else {
            None
        }
    }

    /// `reg & mask` 在这一段位上是 0，字段就是 0。
    fn try_masked_zero(
        lane: &SemanticExpression,
        bit_offset: i32,
        byte_count: i32,
        field_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &lane.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        let bits = Self::try_constant_bits(right).or_else(|| Self::try_constant_bits(left))?;
        let slice_mask: u64 = if byte_count >= 8 {
            u64::MAX
        } else {
            (1u64 << (byte_count * 8)) - 1
        };
        if (bits >> bit_offset as u32) & slice_mask != 0 {
            return None;
        }
        Some(Arc::new(Self::constant_typed(0, field_type, evidence)))
    }

    fn try_constant_bits(expression: &Arc<SemanticExpression>) -> Option<u64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::U8(v) => Some(*v as u64),
            ConstValue::I8(v) => Some((*v as u8) as u64),
            ConstValue::I16(v) => Some((*v as u16) as u64),
            ConstValue::U16(v) => Some(*v as u64),
            ConstValue::I32(v) => Some((*v as u32) as u64),
            ConstValue::U32(v) => Some(*v as u64),
            ConstValue::I64(v) => Some(*v as u64),
            ConstValue::U64(v) => Some(*v),
            _ => None,
        }
    }

    fn narrow(
        value: &Arc<SemanticExpression>,
        field_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if let TypeConstraint::ManagedValue { ty: key, .. } = field_type
            && !(key.namespace.as_ref() == "System"
                && matches!(
                    key.name.as_ref(),
                    "Boolean"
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
                ))
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: value.clone(),
                },
                ty: field_type.clone(),
                evidence: evidence.clone(),
            });
        }
        let float_bits = match field_type {
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(*width),
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Single" =>
            {
                Some(32)
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Double" =>
            {
                Some(64)
            }
            _ => None,
        };
        if let Some(f_bits) = float_bits {
            if matches!(&value.ty, TypeConstraint::Float { width: existing, .. } if *existing == f_bits)
            {
                return value.clone();
            }
            if let Some(const_bits) = Self::try_constant_bits(value) {
                if f_bits == 32 {
                    let f = f32::from_bits(const_bits as u32);
                    if !f.is_nan() {
                        return Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::F32(f),
                                written_to_register: false,
                            },
                            ty: field_type.clone(),
                            evidence: evidence.clone(),
                        });
                    }
                } else {
                    let d = f64::from_bits(const_bits);
                    if !d.is_nan() {
                        return Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::F64(d),
                                written_to_register: false,
                            },
                            ty: field_type.clone(),
                            evidence: evidence.clone(),
                        });
                    }
                }
            }
            let bit_converter = TypeKey::new("mscorlib.dll", "System", "BitConverter");
            let method_name = if f_bits == 64 {
                "Int64BitsToDouble"
            } else {
                "Int32BitsToSingle"
            };
            let int_param = Self::integer_type(f_bits, evidence);
            let int_val = if matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width == f_bits)
            {
                (**value).clone()
            } else {
                SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("truncate"),
                        operand: value.clone(),
                    },
                    ty: int_param.clone(),
                    evidence: evidence.clone(),
                }
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(bit_converter, method_name)),
                    display_name: Arc::from(method_name),
                    receiver: None,
                    arguments: Arc::from([int_val]),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from([int_param]),
                    structure_return: None,
                    inlined_accessor: InlinedAccessorKind::None,
                    inlined_field: None,
                    hidden_method_info: None,
                    runtime_method_stack_offset: None,
                    generic_arguments_proven: false,
                    instance_value_return: None,
                    usage_instance: None,
                    receiver_read: None,
                    limited_argument: None,
                    is_fully_shared_callee: false,
                    shared_generic_pointer_param_mask: 0,
                },
                ty: field_type.clone(),
                evidence: evidence.clone(),
            });
        }

        if let TypeConstraint::Integer {
            width: value_width, ..
        } = &value.ty
            && let Some(width) = Self::field_bytes(field_type)
            && *value_width == width * 8
        {
            return value.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("truncate"),
                operand: value.clone(),
            },
            ty: field_type.clone(),
            evidence: evidence.clone(),
        })
    }

    fn field_bytes(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. }
                if *width > 0 && *width <= 64 && width % 8 == 0 =>
            {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => Self::field_bytes(underlying),
            TypeConstraint::ManagedValue { ty: key, .. } if key.namespace.as_ref() == "System" => {
                match key.name.as_ref() {
                    "Boolean" | "Byte" | "SByte" => Some(1),
                    "Char" | "Int16" | "UInt16" => Some(2),
                    "Int32" | "UInt32" | "Single" => Some(4),
                    "Int64" | "UInt64" | "Double" => Some(8),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn integer_type(width: i32, evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn constant(value: i64, evidence: &EvidenceSet) -> SemanticExpression {
        Self::constant_typed(value, &Self::integer_type(32, evidence), evidence)
    }

    fn constant_typed(
        value: i64,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(value),
                written_to_register: false,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        }
    }

    fn default_expr(declared: &TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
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
            ty: declared.clone(),
            evidence: evidence.clone(),
        })
    }

    fn use_initializer(
        constructors: Option<&dyn ITrivialConstructorLookup>,
        owner: &TypeKey,
        arguments: &[SemanticExpression],
        member_keys: &[FieldKey],
        saw_padding: bool,
    ) -> bool {
        if saw_padding {
            return true;
        }
        let Some(trivial) = constructors else {
            return false;
        };
        match trivial.trivial_constructor_fields(owner, arguments.len() as i32) {
            Some(constructor) => {
                constructor.len() != member_keys.len()
                    || constructor
                        .iter()
                        .zip(member_keys.iter())
                        .any(|(left, right)| left != right)
            }
            None => true,
        }
    }

    fn is_framework_struct_with_inaccessible_fields(
        owner: &TypeKey,
        keys: &[FieldKey],
    ) -> bool {
        let assembly = owner.assembly.as_ref();
        let is_framework = if assembly.is_empty() {
            owner.namespace.as_ref() == "System"
                || owner.namespace.as_ref().starts_with("System.")
        } else {
            assembly.eq_ignore_ascii_case("mscorlib.dll")
                || assembly.eq_ignore_ascii_case("netstandard.dll")
                || assembly
                    .get(..6)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("System"))
                || assembly
                    .get(..5)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("Mono."))
        };
        if !is_framework {
            return false;
        }
        keys.iter()
            .any(|key| key.name.starts_with('<') || key.name.starts_with('_'))
    }

    fn new_object(
        owner: &TypeKey,
        arguments: Vec<SemanticExpression>,
        declared: &TypeConstraint,
        evidence: &EvidenceSet,
        members: Vec<FieldKey>,
        parameter_types: Vec<TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: owner.clone(),
                arguments: Arc::from(arguments),
                parameter_types: Arc::from(parameter_types),
                members: Arc::from(members),
                collection_items: Arc::from(Vec::new()),
            },
            ty: declared.clone(),
            evidence: evidence.clone(),
        })
    }
}
