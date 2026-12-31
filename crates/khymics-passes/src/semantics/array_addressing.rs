//! Port of `Khymics.Decompiler/Semantics/ArrayAddressing.cs` (4697 lines).
//!
//! 公开成员与 C# `ArrayAddressing` 同名同逻辑：`ArrayByteCursor`、`TrySlot`、
//! `TryRectangularSlot`、`TryIndexedVector`、`LastDimensionElement`、
//! `IsNativeArrayValue`、`RefineValueElement`、`TryAddressScale`、
//! `IsOpenTypeParameter`、`TryElementStride`、`TryLinearScale`、`AddOffset`、
//! `IsCollectedCursor`、`IsArrayTyped`、`IsCollectionItemsArray`、
//! `TryCollectionItemsElement`、`ElementKey`、`CollectByteCursors`、
//! `AddOuterCursors`、`AddUniformAddresses`、`TryNormalizeInteriorCursor`。
//! C# 的 `out` 参数收成 `Option<…>` / 元组；`IReadOnlyDictionary<int, …>` 沿用
//! foundation 的 `IndexMap<i32, Arc<…>>`，游标表用 `HashMap<i32, ArrayByteCursor>`
//! （与既有 `is_collected_cursor` 签名一致）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatementKind,
};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{Signedness, TypeConstraint};
use khymics_core::model::{TypeKey, WellKnownBclMembers};
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use super::allocation_ctor_folding::try_parse_type_usage_name;
use super::instance_offset_fields::InstanceOffsetFields;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct ArrayAddressing;

impl ArrayAddressing {
    /// C# `TrailingIndices` (ArrayAddressing.cs:3060)：三维 `arr[x, y, z]` 的后两个下标封在
    /// `ArrayElement.Second` 位上的运行时内联名。
    pub const TRAILING_INDICES: &str = "array.trailing_indices";

    const VECTOR_OFFSET: i64 = ManagedArrayType::VECTOR_OFFSET as i64;
    const BOUNDS_OFFSET: i64 = ManagedArrayType::BOUNDS_OFFSET as i64;
    const BOUNDS_STRIDE: i64 = ManagedArrayType::BOUNDS_STRIDE as i64;
    /// C# `WritebackFolding.StoreWriteback` / `AddressWriteback` 字面值。
    const STORE_WRITEBACK: &str = "arm64.store_writeback";
    const ADDRESS_WRITEBACK: &str = "arm64.address_writeback";

    /// C# `NotRevisited` (ArrayAddressing.cs:4642)：剥着剥着回到同一局部就是绕圈了。
    fn not_revisited(address: &SemanticExpression, visited: &mut HashSet<i32>) -> bool {
        !matches!(&Self::peel_conversions(address).kind, SemanticExpressionKind::Local { id, .. } if !visited.insert(*id))
    }

    fn deref_owned(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticExpression {
        (*SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)).clone()
    }

    fn int_type(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width,
            signedness,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    /// C# `PeelPointerCast` (ArrayAddressing.cs:1358)。
    fn peel_pointer_cast(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        for _depth in 0..4 {
            current = Self::peel_conversions(&current);
            if let SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } = &current.kind
                && arguments.len() == 1
                && matches!(display_name.as_ref(), "op_Explicit" | "op_Implicit")
            {
                current = arguments[0].clone();
                continue;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(
                    name.as_ref(),
                    "int_convert"
                        | "uint_convert"
                        | "truncate"
                        | "cast"
                        | "zero_extend"
                        | "sign_extend"
                )
                && !arguments.is_empty()
            {
                current = arguments[0].clone();
                continue;
            }
            return current;
        }
        current
    }

    /// C# `CopiedStorage` (ArrayAddressing.cs:1475)。
    fn copied_storage(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticExpression {
        let mut expression = Self::peel_pointer_cast(expression);
        let mut visited: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && visited.insert(*id)
            && let Some(definition) = definitions.get(id)
        {
            let storage = Self::peel_pointer_cast(definition);
            if !matches!(
                storage.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
            ) {
                break;
            }
            expression = storage;
        }
        expression
    }

    /// C# `AddConstant` (ArrayAddressing.cs:914)。
    fn add_constant(
        index: &SemanticExpression,
        addend: i64,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        if addend == 0 {
            return index.clone();
        }
        if let Some(constant) = SemanticConstants::try_int64(index) {
            return Self::constant_index(constant + addend, evidence);
        }
        SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(index.clone()),
                right: Arc::new(Self::constant_index(addend, evidence)),
            },
            index.ty.clone(),
            evidence.clone(),
        )
    }

    /// C# `TrySlot` (ArrayAddressing.cs:28)：il2cpp 数组元素地址。
    /// 返回 `(array, index, fieldOffset, elementType)`。
    pub fn try_slot(
        input_address: &SemanticExpression,
        initial_offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<(SemanticExpression, SemanticExpression, i64, TypeConstraint)> {
        let mut offset = initial_offset;
        if let Some(slot) =
            Self::try_native_array_slot(input_address, offset, None, definitions, lookup, context)
        {
            return Some(slot);
        }

        let mut address = Self::peel_conversions(input_address);
        let mut visited: HashSet<i32> = HashSet::new();
        while Self::not_revisited(&address, &mut visited) {
            if let Some(inner) = Self::try_peel_interior_address_load(
                &address,
                offset,
                definitions,
                lookup,
                context,
                cursors,
            ) {
                address = inner;
                continue;
            }
            let derefed = Self::deref_owned(&address, definitions);
            if let Some(inner) = Self::try_peel_managed_pointer(&address)
                .or_else(|| Self::try_peel_managed_pointer(&derefed))
                .or_else(|| Self::try_peel_pointer_lane(&address, Some(definitions)))
                .or_else(|| Self::try_peel_pointer_lane(&derefed, Some(definitions)))
            {
                address = inner;
                continue;
            }
            if let Some((peeled, baked)) = Self::try_peel_constant_offset(&address)
                .or_else(|| Self::try_peel_constant_offset(&derefed))
            {
                address = peeled;
                offset += baked;
                continue;
            }
            break;
        }

        if let Some((cursor_array, cursor_origin, cursor_stride, cursor_index)) =
            Self::try_full_pointer_cursor(&address, cursors)
        {
            let remainder = (cursor_origin - Self::VECTOR_OFFSET).rem_euclid(cursor_stride);
            offset += Self::VECTOR_OFFSET + remainder;
            address = if Self::is_zero_index(&cursor_index) {
                cursor_array.clone()
            } else {
                let scaled = SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("*"),
                        left: Arc::new(cursor_index.clone()),
                        right: Arc::new(Self::constant_index(
                            cursor_stride,
                            &cursor_index.evidence,
                        )),
                    },
                    cursor_index.ty.clone(),
                    cursor_index.evidence.clone(),
                );
                SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: Arc::new(cursor_array.clone()),
                        right: Arc::new(scaled),
                    },
                    cursor_array.ty.clone(),
                    address.evidence.clone(),
                )
            };
        }

        if let Some((normalized, effective)) = Self::try_normalize_interior_cursor(
            &address,
            offset,
            definitions,
            lookup,
            context,
            cursors,
        ) {
            address = normalized;
            offset = effective;
        }

        let mut scaled: i64 = 1;
        let found = Self::try_array_and_index(&address, definitions);
        let had_index = found.is_some();
        let (mut array, mut index) = match found {
            Some((array, index, scale)) => {
                scaled = scale;
                (array, index)
            }
            None => {
                if !Self::is_array_typed(&address, definitions) {
                    return None;
                }
                (address.clone(), Self::zero_index(&address.evidence))
            }
        };

        // 地址就是那颗 T[] 类型的值本身：没有下标，也没剥掉数据指针包装时 `bare`。
        // C# 在此用 `array is null` 与根是否同一对象；Rust 里 TryArrayAndIndex 已给出
        // 表达式，bare 即「没找到下标且根就是该表达式本身」。
        let mut bare = !had_index;
        let (root, peeled_header) = Self::peel_array_root_full(&array, definitions);
        if had_index || root != array {
            // C# `bare &= ReferenceEquals(root, array)`：根变了就不是裸值。
            let same = root == array;
            bare = bare && same;
        }
        array = root;

        // LLVM LICM 偏移数组基址（见 PeelShiftedArrayRoot）。
        let (shifted_array, delta, shifted_extra) =
            Self::peel_shifted_array_root(&array, offset, definitions, lookup, context);
        array = shifted_array;
        offset = delta;
        if shifted_extra.is_some() {
            bare = false;
        }

        // TypeInfo / MethodInfo 指针宽和 T[] 一样，不收成 arr[i]。
        if Self::is_type_info_operand(&array, definitions)
            || Self::is_method_info_operand(&array, definitions)
        {
            return None;
        }

        // `arr + ((i << k) + 32)`：头位移在下标侧。
        let derefed_index = Self::deref_owned(&index, definitions);
        if let Some((peeled_index, header)) = Self::try_peel_constant_offset(&derefed_index)
            && header == Self::VECTOR_OFFSET
        {
            index = peeled_index;
            offset += header;
        }

        let typed = Self::deref_owned(&array, definitions);
        let mut element_type = ManagedArrayType::try_element(&typed.ty)
            .or_else(|| ManagedArrayType::try_element(&array.ty));
        if element_type.is_none() && Self::is_collection_items_array(&array, definitions) {
            element_type = Self::try_collection_items_element(&array, definitions, lookup, context);
        }
        let mut element_type = element_type?;
        element_type = Self::refine_value_element(&element_type, lookup, context);
        let stride = Self::try_element_stride(&element_type, lookup, context).unwrap_or(0);

        if had_index
            && scaled == 1
            && stride > 1
            && let Some((strided, within)) =
                Self::try_strided_byte_cursor(&index, offset, stride as i64, cursors)
        {
            let index = Self::combine_shifted_index(strided, shifted_extra);
            return Some((array, index, within, element_type));
        }

        // 下标加在数据指针上：剥掉的那 32 字节头属于地址。
        if peeled_header
            && (offset >= Self::VECTOR_OFFSET
                || !matches!(element_type, TypeConstraint::ManagedValue { .. }))
        {
            offset += Self::VECTOR_OFFSET;
        }

        let mut field_offset: i64;
        if offset < Self::VECTOR_OFFSET {
            if bare {
                return None;
            }
            if !matches!(element_type, TypeConstraint::ManagedValue { .. }) {
                return None;
            }
            if Self::is_mid_element_cursor(&address, cursors) {
                return None;
            }
            if offset < 0 {
                let (new_index, field) =
                    Self::try_negative_element_offset(offset, scaled, stride, &index)?;
                index = new_index;
                field_offset = field;
            } else {
                let promoted = Self::try_promote_data_pointer_offset(offset, scaled, stride)?;
                field_offset = promoted - Self::VECTOR_OFFSET;
            }
        } else {
            field_offset = offset - Self::VECTOR_OFFSET;
        }

        if scaled > 1 {
            // 移位只给了元素宽的一部分：下标数的是 scaled 字节，剩下的倍数从下标里剥。
            let counted =
                (stride as i64 > scaled && (stride as i64) % scaled == 0 && field_offset >= 0)
                    .then(|| {
                        Self::try_peel_scale(
                            &Self::peel_conversions(&Self::deref_owned(&index, definitions)),
                            ((stride as i64) / scaled) as i32,
                            definitions,
                        )
                    })
                    .flatten();
            if let Some(mut counted) = counted {
                if field_offset >= stride as i64 {
                    let extra = field_offset / stride as i64;
                    field_offset %= stride as i64;
                    counted = if Self::is_zero_index(&counted) {
                        Self::constant_index(extra, &address.evidence)
                    } else {
                        SemanticExpression::new(
                            SemanticExpressionKind::Binary {
                                operator: Arc::from("+"),
                                left: Arc::new(counted.clone()),
                                right: Arc::new(Self::constant_index(extra, &counted.evidence)),
                            },
                            counted.ty.clone(),
                            counted.evidence.clone(),
                        )
                    };
                }
                let index = Self::combine_shifted_index(counted, shifted_extra);
                return Some((array, index, field_offset, element_type));
            }

            if stride > 0
                && scaled != stride as i64
                && !Self::is_padded_stride(stride, scaled)
                && !Self::is_cursor_element_stride(stride, scaled)
                && !Self::is_open_type_parameter(&element_type)
            {
                return None;
            }

            let effective_stride = if stride > 0
                && (scaled == stride as i64
                    || Self::is_padded_stride(stride, scaled)
                    || Self::is_cursor_element_stride(stride, scaled))
            {
                scaled
            } else if stride > 0 {
                stride as i64
            } else {
                scaled
            };
            let stride_proven = Self::is_exact_stride_element(&element_type)
                || Self::element_key(&element_type).is_some_and(|stride_key| {
                    lookup.and_then(|l| l.is_value_type(&stride_key, context)) == Some(false)
                        || lookup
                            .and_then(|l| l.unboxed_instance_size(&stride_key, context))
                            .is_some_and(|size| size > 0)
                });
            if effective_stride > 0
                && field_offset >= effective_stride
                && (stride_proven
                    || Self::element_key(&element_type).map_or(true, |field_key| {
                        lookup
                            .and_then(|l| l.find_instance_field(&field_key, field_offset, context))
                            .is_none()
                    }))
            {
                let extra = field_offset / effective_stride;
                field_offset %= effective_stride;
                index = if Self::is_zero_index(&index) {
                    Self::constant_index(extra, &address.evidence)
                } else {
                    SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("+"),
                            left: Arc::new(index.clone()),
                            right: Arc::new(Self::constant_index(extra, &index.evidence)),
                        },
                        index.ty.clone(),
                        index.evidence.clone(),
                    )
                };
            }

            let index = Self::combine_shifted_index(index, shifted_extra);
            return Some((array, index, field_offset, element_type));
        }

        // 常量下标被折进位移：没有下标寄存器时，超出一颗元素宽的位移是逻辑下标。
        let mut logical_index = false;
        if !had_index && stride > 0 && field_offset >= stride as i64 {
            index = Self::constant_index(field_offset / stride as i64, &address.evidence);
            field_offset %= stride as i64;
            logical_index = true;
        }

        if stride > 1
            && let Some(unscaled) = Self::try_peel_scale(&index, stride, definitions)
        {
            index = unscaled;
            logical_index = true;
        } else if stride > 1
            && had_index
            && let Some(logical) = Self::try_byte_cursor_index(&index, stride, cursors)
        {
            index = logical;
            logical_index = true;
        } else if stride > 1 && had_index && Self::is_visibly_scaled(&index, definitions) {
            return None;
        } else if stride > 1 && had_index && !Self::is_zero_index(&index) {
            return None;
        }

        if logical_index && stride > 1 && field_offset >= stride as i64 {
            let extra = field_offset / stride as i64;
            field_offset %= stride as i64;
            index = if Self::is_zero_index(&index) {
                Self::constant_index(extra, &address.evidence)
            } else {
                SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: Arc::new(index.clone()),
                        right: Arc::new(Self::constant_index(extra, &index.evidence)),
                    },
                    index.ty.clone(),
                    index.evidence.clone(),
                )
            };
        }

        let index = Self::combine_shifted_index(index, shifted_extra);
        Some((array, index, field_offset, element_type))
    }

    /// C# `PeelArrayRoot` 两参重载 (ArrayAddressing.cs:2659) + 三参重载 (:2665) 的
    /// header 出参合并形，返回 `(root, header)`。
    fn peel_array_root_full(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> (SemanticExpression, bool) {
        let typed = Self::peel_conversions(expression);
        if let Some((root, header)) = Self::try_peel_data_pointer(&typed, definitions) {
            return (root, header);
        }
        let derefed = Self::deref_owned(&typed, definitions);
        if let Some((root, header)) = Self::try_peel_data_pointer(&derefed, definitions) {
            return (root, header);
        }
        (typed, false)
    }

    /// C# `IsArrayTyped` (ArrayAddressing.cs:2628) 原式；`definitions` 沿用 foundation 的
    /// `IndexMap<i32, Arc<SemanticExpression>>`（C# 为 `IReadOnlyDictionary<int, SemanticExpression>`）。
    pub fn is_array_typed(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let peeled = Self::peel_conversions(expression);
        // `ptr.add(32, arr)`（数据指针提到循环外，头 32 字节在常数侧）是数组上的包装，不是缩放过的下标式。
        if (Self::is_scaled_form(&peeled)
            && Self::try_peel_data_pointer(&peeled, definitions).is_none())
            || Self::is_type_info_operand(&peeled, definitions)
            || Self::is_method_info_operand(&peeled, definitions)
        {
            return false;
        }

        // 只认一维：多维数组（T[,]）的元素要先过 bounds 算线性下标；根仍是那颗 T[]。
        let current = Self::peel_array_root(expression, definitions);
        let defined = SemanticDefinitions::deref(&Arc::new(current.clone()), definitions);
        !Self::is_scaled_form(&current)
            && !Self::is_type_info_operand(&current, definitions)
            && !Self::is_method_info_operand(&current, definitions)
            && (ManagedArrayType::is_single_dimensional(&current.ty)
                || ManagedArrayType::is_single_dimensional(&defined.ty))
    }

    /// C# `PeelArrayRoot` (ArrayAddressing.cs:2659)：剥 ToPointer / arr + 32 这类数据指针包装。
    fn peel_array_root(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticExpression {
        Self::peel_array_root_full(expression, definitions).0
    }

    /// 只剥 `ToPointer` / `arr + 32` 这类数据指针包装。C# `TryPeelDataPointer` (ArrayAddressing.cs:2693) 原式。
    /// 返回 `(root, header)`；C# 的 false 分支对应 `None`。
    fn try_peel_data_pointer(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, bool)> {
        let mut current = Self::peel_conversions(expression);
        let mut saw_wrapper = false;
        let mut header = false;
        for _depth in 0..6 {
            if let Some(inner) = Self::try_peel_managed_pointer(&current) {
                current = Self::peel_conversions(&inner);
                saw_wrapper = true;
                continue;
            }

            if let Some((basis, displacement)) = Self::try_peel_constant_offset(&current)
                && displacement == ManagedArrayType::VECTOR_OFFSET as i64
            {
                current = Self::peel_conversions(&basis);
                saw_wrapper = true;
                header = true;
                continue;
            }

            // 单定义局部可能是 `fixed` 指针表达式的中间别名。
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(alias_def) = definitions.get(id)
                && alias_def.as_ref() != &current
                && (matches!(
                    &alias_def.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "ssa.select" | "cselect")
                ) || Self::try_peel_managed_pointer(&Self::peel_conversions(alias_def))
                    .is_some()
                    || matches!(
                        Self::try_peel_constant_offset(&Self::peel_conversions(alias_def)),
                        Some((_, alias_disp)) if alias_disp == ManagedArrayType::VECTOR_OFFSET as i64
                    ))
            {
                current = Self::peel_conversions(alias_def);
                continue;
            }

            // Roslyn `fixed (T* p = arr)` 固定表达式：指针已经越过 Il2CppArray 头，必须识别为带头数据指针。
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(name.as_ref(), "ssa.select" | "cselect")
                && arguments.len() == 3
            {
                let is_null_or_zero = |e: &SemanticExpression| {
                    matches!(
                        e.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Null,
                            ..
                        }
                    ) || SemanticConstants::try_int64(e) == Some(0)
                };
                let (when_true, when_false) = (&arguments[1], &arguments[2]);
                let true_null = is_null_or_zero(when_true);
                let false_null = is_null_or_zero(when_false);
                if true_null != false_null {
                    let live_arm = SemanticDefinitions::deref(
                        &Arc::new(if true_null {
                            when_false.clone()
                        } else {
                            when_true.clone()
                        }),
                        definitions,
                    );
                    if let Some((selected_root, selected_header)) =
                        Self::try_peel_data_pointer(&live_arm, definitions)
                        && selected_header
                    {
                        current = Self::peel_conversions(&selected_root);
                        saw_wrapper = true;
                        header = true;
                        continue;
                    }
                }
            }

            break;
        }

        if !saw_wrapper {
            return None;
        }

        // Deref 只用来看穿抄写（`x = arr`）。数组局部的定义是调用 / new 这类表达式时根停在局部本身。
        let defined = Self::peel_conversions(&SemanticDefinitions::deref(
            &Arc::new(current.clone()),
            definitions,
        ));
        let root = if matches!(
            defined.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
        ) {
            defined.clone()
        } else {
            Self::peel_conversions(&current)
        };
        if Self::is_scaled_form(&defined) {
            None
        } else {
            Some((root, header))
        }
    }

    fn peel_conversions(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        for _depth in 0..6 {
            if let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
                current = (**operand).clone();
                continue;
            }
            if let Some(inner) = Self::try_peel_managed_pointer(&current) {
                current = inner;
                continue;
            }
            return current;
        }
        current
    }

    /// C# `TryPeelManagedPointer` (ArrayAddressing.cs:4597)。
    fn try_peel_managed_pointer(expression: &SemanticExpression) -> Option<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ToPointer" | "to.pointer" | "FromPointer" | "from.pointer"
            ) && !arguments.is_empty() =>
            {
                Some(arguments[0].clone())
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if !arguments.is_empty() && Self::is_managed_pointer_name(display_name) => {
                Some(arguments[0].clone())
            }
            _ => None,
        }
    }

    fn is_managed_pointer_name(name: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        let simple = match name.rfind('.') {
            Some(dot) if dot + 1 < name.len() => &name[dot + 1..],
            _ => name,
        };
        matches!(
            simple,
            "ToPointer" | "to.pointer" | "FromPointer" | "from.pointer"
        )
    }

    /// C# `IsScaledForm` (ArrayAddressing.cs:3222)。
    fn is_scaled_form(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "<<" | "lsl" | "*" | "mul")
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => matches!(
                name.as_ref(),
                "ptr.add"
                    | "ptr.subtract"
                    | "arm64.add"
                    | "arm64.lsl"
                    | "arm64.smaddl"
                    | "arm64.umaddl"
                    | "arm64.madd"
            ),
            _ => false,
        }
    }

    /// C# `TryPeelConstantOffset` (ArrayAddressing.cs:4645)：返回 `(owner, offset)`。
    /// 写回常量用 C# `WritebackFolding` 的字面值（F8 的 Rust 移植无此常量导出）。
    fn try_peel_constant_offset(
        expression: &SemanticExpression,
    ) -> Option<(SemanticExpression, i64)> {
        let expression = Self::peel_conversions(expression);
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                if matches!(operator.as_ref(), "+" | "add") {
                    if let Some(offset) = SemanticConstants::try_int64(right) {
                        return Some(((**left).clone(), offset));
                    }
                    if let Some(offset) = SemanticConstants::try_int64(left) {
                        return Some(((**right).clone(), offset));
                    }
                } else if let Some(subtracted) = SemanticConstants::try_int64(right) {
                    return Some(((**left).clone(), -subtracted));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if arguments.len() >= 2 => match name.as_ref() {
                "ptr.add" | "arm64.add" | "arm64.store_writeback" | "arm64.address_writeback" => {
                    if let Some(offset) = SemanticConstants::try_int64(&arguments[1]) {
                        Some((arguments[0].clone(), offset))
                    } else if matches!(name.as_ref(), "ptr.add" | "arm64.add")
                        && let Some(offset) = SemanticConstants::try_int64(&arguments[0])
                    {
                        Some((arguments[1].clone(), offset))
                    } else {
                        None
                    }
                }
                "ptr.subtract" | "arm64.sub" => SemanticConstants::try_int64(&arguments[1])
                    .map(|peeled| (arguments[0].clone(), -peeled)),
                _ => None,
            },
            _ => None,
        }
    }

    // NOTE(port): `RuntimeStructureQueries.IsTypeInfoOperand` / `IsMethodInfoOperand`
    // (RuntimeStructureQueries.cs:376/416) — F8 的 Rust 移植尚无此二成员，这里按 C# 原式
    // 本地镜像（与 foundation `load_owner_analysis.rs` 的同名本地副本同式）。

    fn is_type_info_operand(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        for _depth in 0..4 {
            let inner = match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 1 =>
                {
                    arguments[0].clone()
                }
                _ => break,
            };
            current = SemanticDefinitions::deref(&Arc::new(inner), definitions);
        }
        matches!(
            &current.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.type:")
                    || name.starts_with("typeof:")
                    || try_parse_type_usage_name(name).is_some()
        )
    }

    fn is_method_info_operand(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        for _depth in 0..4 {
            let inner = match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 1 =>
                {
                    arguments[0].clone()
                }
                _ => break,
            };
            current = SemanticDefinitions::deref(&Arc::new(inner), definitions);
        }
        matches!(
            &current.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.method:")
                    || name.starts_with("runtime.methodinfo")
        )
    }

    /// C# `RefineValueElement` (ArrayAddressing.cs:1655)：非基元元素量得出不是指针宽的尺寸时改成 ManagedValue。
    pub fn refine_value_element(
        element: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> TypeConstraint {
        let TypeConstraint::ManagedReference {
            ty: Some(key),
            evidence,
        } = element
        else {
            return element.clone();
        };
        let value = TypeConstraint::ManagedValue {
            ty: key.clone(),
            evidence: evidence.clone(),
        };
        // metadata 直接知道是不是值类型时按它来。
        match lookup.and_then(|l| l.is_value_type(key, context)) {
            Some(true) => return value,
            Some(false) => return element.clone(),
            None => {}
        }
        match Self::try_element_stride(&value, lookup, context) {
            Some(stride) if stride > 0 && stride != 8 => value,
            _ => element.clone(),
        }
    }

    /// C# `TryElementStride` (ArrayAddressing.cs:1853)。
    /// 返回步长字节数；量不出时为 None。
    ///
    /// NOTE(port): C# 的 `lookup is IAbiLayoutClassifier` 分支在 Rust 里 lookup 本就实现
    /// 该 trait（supertrait），直接 classify；`IValueTypePartLookup` 分支改走
    /// `value_type_instance_fields` 的布局数组（`try_measure_layout` 同理）。
    pub fn try_element_stride(
        element: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<i32> {
        match element {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some(((*width + 7) / 8).max(1)),
            TypeConstraint::Float { width, .. } if *width == 64 => Some(8),
            TypeConstraint::Float { .. } => Some(4),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => {
                    Some(((*width + 7) / 8).max(1))
                }
                _ => None,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => {
                if let Some(lookup) = lookup {
                    let layout = lookup.classify(element);
                    if layout.size > 0 && layout.kind != Aapcs64TypeKind::Pointer {
                        return Some(layout.size);
                    }
                    if let Some(measured) = lookup.unboxed_instance_size(key, context)
                        && measured > 0
                    {
                        return Some(measured);
                    }
                    return Self::try_measure_layout(key, lookup, context);
                }
                None
            }
            _ => None,
        }
    }

    fn try_measure_layout(
        ty: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> Option<i32> {
        let layout = lookup.value_type_instance_fields(ty, context)?;
        let mut stride = 0;
        for index in 0..16 {
            let Some(field) = layout.get(index) else {
                break;
            };
            stride += Self::try_element_stride(&field.ty, Some(lookup), context)?;
        }
        if stride > 0 { Some(stride) } else { None }
    }

    /// C# `ElementKey` (ArrayAddressing.cs:3233)。
    pub fn element_key(element: &TypeConstraint) -> Option<TypeKey> {
        match element {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
            | TypeConstraint::ManagedValue { ty: key, .. }
            | TypeConstraint::Enum { ty: key, .. } => Some(key.clone()),
            _ => ManagedArrayType::key_of(element),
        }
    }

    /// C# `IsOpenTypeParameter` (ArrayAddressing.cs:1831)：共享泛型留下的 `T` / `T1`。
    pub fn is_open_type_parameter(element: &TypeConstraint) -> bool {
        let Some(key) = Self::element_key(element) else {
            return false;
        };
        if !key.namespace.is_empty()
            || key.is_constructed()
            || key.name.is_empty()
            || !key.name.starts_with('T')
        {
            return false;
        }
        key.name[1..].chars().all(|c| c.is_ascii_digit())
    }

    /// C# `IsNativeArrayValue` (ArrayAddressing.cs:1519)：`Unity.Collections.NativeArray<T>`。
    pub fn is_native_array_value(ty: &TypeConstraint) -> bool {
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return false;
        };
        Self::is_native_array(key)
    }

    fn is_native_array(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "Unity.Collections"
            && (key.name.as_ref() == "NativeArray`1"
                || (key.name.as_ref() == "NativeArray" && key.generic_arguments.len() == 1)
                || PrintedGenericTypeKeys::try_parse(key).is_some_and(|parsed| {
                    parsed.name.as_ref() == "NativeArray" && parsed.generic_arguments.len() == 1
                }))
    }

    fn try_native_element_key(ty: &TypeConstraint) -> Option<TypeKey> {
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return None;
        };
        if !Self::is_native_array(key) {
            return None;
        }
        if key.generic_arguments.len() == 1 {
            return Some(key.generic_arguments[0].clone());
        }
        let parsed = PrintedGenericTypeKeys::try_parse(key)?;
        if parsed.generic_arguments.len() == 1 {
            Some(parsed.generic_arguments[0].clone())
        } else {
            None
        }
    }

    fn native_element_type(key: &TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
        if key.namespace.as_ref() == "System" {
            let int_ty =
                |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                    width,
                    signedness,
                    evidence: evidence.clone(),
                    is_character,
                    is_zero_literal: false,
                };
            return match key.name.as_ref() {
                "Byte" => int_ty(8, Signedness::Unsigned, false),
                "SByte" => int_ty(8, Signedness::Signed, false),
                "Int16" => int_ty(16, Signedness::Signed, false),
                "UInt16" => int_ty(16, Signedness::Unsigned, false),
                "Char" => int_ty(16, Signedness::Unsigned, true),
                "Int32" => int_ty(32, Signedness::Signed, false),
                "UInt32" => int_ty(32, Signedness::Unsigned, false),
                "Int64" => int_ty(64, Signedness::Signed, false),
                "UInt64" => int_ty(64, Signedness::Unsigned, false),
                "Single" => TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                },
                "Double" => TypeConstraint::Float {
                    width: 64,
                    evidence: evidence.clone(),
                },
                "Boolean" => int_ty(8, Signedness::Unsigned, false),
                _ => TypeConstraint::ManagedValue {
                    ty: key.clone(),
                    evidence: evidence.clone(),
                },
            };
        }
        TypeConstraint::ManagedValue {
            ty: key.clone(),
            evidence: evidence.clone(),
        }
    }

    /// C# `TryLinearScale` (ArrayAddressing.cs:2269)。
    /// 返回 `(variable, factor)`：表达式是 `variable * factor` 的线性形时。
    pub fn try_linear_scale(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<(SemanticExpression, i64)> {
        if depth > 5 {
            return None;
        }
        let unexpanded = Self::strip_width_conversions_no_deref(expression);
        let current = Self::peel_width_conversions(expression, definitions);
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.sbfiz" | "arm64.ubfiz") && arguments.len() == 3 => {
                let lsb = SemanticConstants::try_int64(&arguments[1])?;
                let width = SemanticConstants::try_int64(&arguments[2])?;
                if !(0..=12).contains(&lsb) || width < 32 {
                    return None;
                }
                let (variable, inner) =
                    Self::try_linear_scale(&arguments[0], definitions, depth + 1)?;
                let factor = inner.checked_shl(lsb as u32)?;
                (factor > 0 && factor <= 4096).then_some((variable, factor))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), ">>" | ">>u")
                && matches!(&left.kind, SemanticExpressionKind::Binary { operator: lop, .. } if matches!(lop.as_ref(), "<<" | "lsl")) =>
            {
                let SemanticExpressionKind::Binary {
                    left: sbf_src,
                    right: sbf_up,
                    ..
                } = &left.kind
                else {
                    return None;
                };
                let up = SemanticConstants::try_int64(sbf_up)?;
                let down = SemanticConstants::try_int64(right)?;
                if up != 32 || !(20..=32).contains(&down) {
                    return None;
                }
                let (variable, inner) = Self::try_linear_scale(sbf_src, definitions, depth + 1)?;
                let factor = inner.checked_shl((32 - down) as u32)?;
                (factor > 0 && factor <= 4096).then_some((variable, factor))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<<" | "lsl") => {
                let shift = SemanticConstants::try_int64(right)?;
                if !(0..=12).contains(&shift) {
                    return None;
                }
                let (variable, inner) = Self::try_linear_scale(left, definitions, depth + 1)?;
                let factor = inner.checked_shl(shift as u32)?;
                (factor > 0 && factor <= 4096).then_some((variable, factor))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "*" | "mul") => {
                if let Some(right_mul) = SemanticConstants::try_int64(right)
                    && (1..=4096).contains(&right_mul)
                    && let Some((variable, inner)) =
                        Self::try_linear_scale(left, definitions, depth + 1)
                {
                    let factor = inner.checked_mul(right_mul)?;
                    if factor > 0 && factor <= 4096 {
                        return Some((variable, factor));
                    }
                    return None;
                }
                if let Some(left_mul) = SemanticConstants::try_int64(left)
                    && (1..=4096).contains(&left_mul)
                    && let Some((variable, inner)) =
                        Self::try_linear_scale(right, definitions, depth + 1)
                {
                    let factor = inner.checked_mul(left_mul)?;
                    if factor > 0 && factor <= 4096 {
                        return Some((variable, factor));
                    }
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                let (lv, lf) = Self::try_linear_scale(left, definitions, depth + 1)?;
                let (rv, rf) = Self::try_linear_scale(right, definitions, depth + 1)?;
                if !Self::same_variable(&lv, &rv, definitions) {
                    return None;
                }
                let factor = if matches!(operator.as_ref(), "+" | "add") {
                    lf.checked_add(rf)?
                } else {
                    lf.checked_sub(rf)?
                };
                if factor > 0 && factor <= 4096 {
                    let variable = if matches!(
                        lv.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) {
                        lv
                    } else {
                        rv
                    };
                    Some((variable, factor))
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.add" | "ptr.add" | "arm64.sub" | "ptr.subtract"
            ) && arguments.len() == 2 =>
            {
                let (alv, alf) = Self::try_linear_scale(&arguments[0], definitions, depth + 1)?;
                let (arv, arf) = Self::try_linear_scale(&arguments[1], definitions, depth + 1)?;
                if !Self::same_variable(&alv, &arv, definitions) {
                    return None;
                }
                let factor = if matches!(name.as_ref(), "arm64.add" | "ptr.add") {
                    alf.checked_add(arf)?
                } else {
                    alf.checked_sub(arf)?
                };
                if factor > 0 && factor <= 4096 {
                    let variable = if matches!(
                        alv.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) {
                        alv
                    } else {
                        arv
                    };
                    Some((variable, factor))
                } else {
                    None
                }
            }
            _ => {
                if matches!(
                    unexpanded.kind,
                    SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Unknown { .. }
                ) {
                    return None;
                }
                // 任意非线性基表达式：保留未展开的局部名，线性系数记为 1。
                Some((unexpanded, 1))
            }
        }
    }

    fn same_variable(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        SemanticDefinitions::structurally_equal(&Arc::new(left.clone()), &Arc::new(right.clone()))
            || SemanticDefinitions::structurally_equal(
                &Arc::new(Self::peel_width_conversions(left, definitions)),
                &Arc::new(Self::peel_width_conversions(right, definitions)),
            )
    }

    fn strip_width_conversions_no_deref(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        for _depth in 0..6 {
            let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
                break;
            };
            if !matches!(
                operator.as_ref(),
                "cast"
                    | "sign_extend"
                    | "zero_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
            ) {
                break;
            }
            current = (**operand).clone();
        }
        current
    }

    /// 照定义看穿局部，剥掉只改宽度 / 类型的转换。
    fn peel_width_conversions(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticExpression {
        let mut current =
            (*SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)).clone();
        for _depth in 0..6 {
            let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
                break;
            };
            if !matches!(
                operator.as_ref(),
                "cast"
                    | "sign_extend"
                    | "zero_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
            ) {
                break;
            }
            current = (*SemanticDefinitions::deref(operand, definitions)).clone();
        }
        current
    }

    /// C# `AddOffset` (ArrayAddressing.cs:2602)。
    pub fn add_offset(
        address: &SemanticExpression,
        offset: &SemanticExpression,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(address.clone()),
                right: Arc::new(offset.clone()),
            },
            address.ty.clone(),
            address.evidence.clone(),
        )
    }

    /// C# `IsCollectedCursor` (ArrayAddressing.cs:2612)。
    pub fn is_collected_cursor(
        expression: &SemanticExpression,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if cursors.is_some_and(|c| c.contains_key(id)))
    }

    /// C# `TryArrayAndIndex` (ArrayAddressing.cs:1935)。
    /// 返回 `(array, index, scale)`。
    fn try_array_and_index(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, SemanticExpression, i64)> {
        let current = Self::peel_conversions(&SemanticDefinitions::deref(
            &Arc::new(expression.clone()),
            definitions,
        ));
        // (first, second) 两侧：Binary +/add 与 ptr.add/arm64.add 同形处理。
        let sides: Option<(SemanticExpression, SemanticExpression)> = match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                Some(((**left).clone(), (**right).clone()))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
                Some((arguments[0].clone(), arguments[1].clone()))
            }
            _ => None,
        };
        if let Some((left, right)) = sides {
            if let Some(found) = Self::try_commuted_scaled_array(&left, &right, definitions) {
                return Some(found);
            }
            if Self::is_array_typed(&left, definitions) {
                if let Some((index, scale)) = Self::try_shifted_index(&right, definitions) {
                    return Some((left, index, scale));
                }
                if let Some((index, scale)) = Self::try_unscaled_index(&right, definitions) {
                    return Some((left, index, scale));
                }
                return Some((left.clone(), right.clone(), 1));
            }
            if Self::is_array_typed(&right, definitions) {
                if let Some((index, scale)) = Self::try_unscaled_index(&left, definitions) {
                    return Some((right.clone(), index, scale));
                }
                return Some((right, left, 1));
            }
            let left_shifted = Self::is_shifted_array_base(&left, definitions);
            let right_shifted = Self::is_shifted_array_base(&right, definitions);
            if left_shifted && !right_shifted {
                return Some(Self::shifted_side_result(left, right, definitions));
            }
            if right_shifted && !left_shifted {
                let (array, index, scale) = Self::shifted_side_result(right, left, definitions);
                return Some((array, index, scale));
            }
            return None;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(
                name.as_ref(),
                "arm64.smaddl" | "arm64.umaddl" | "arm64.madd"
            )
            && arguments.len() == 3
        {
            if Self::is_array_typed(&arguments[2], definitions) {
                let (index, scale) = Self::try_scaled_index(&arguments[0], &arguments[1])?;
                return Some((arguments[2].clone(), index, scale));
            }
            if Self::is_array_typed(&arguments[0], definitions) {
                let (index, scale) = Self::try_scaled_index(&arguments[1], &arguments[2])?;
                return Some((arguments[0].clone(), index, scale));
            }
        }
        None
    }

    fn shifted_side_result(
        array: SemanticExpression,
        other: SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> (SemanticExpression, SemanticExpression, i64) {
        if let Some((index, scale)) = Self::try_shifted_index(&other, definitions) {
            return (array, index, scale);
        }
        if let Some((index, scale)) = Self::try_unscaled_index(&other, definitions) {
            return (array, index, scale);
        }
        (array, other, 1)
    }

    /// C# `TryScaledIndex` (ArrayAddressing.cs:2110)。
    fn try_scaled_index(
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> Option<(SemanticExpression, i64)> {
        if let Some(scale) = SemanticConstants::try_int64(right)
            && scale > 1
        {
            return Some((left.clone(), scale));
        }
        if let Some(scale) = SemanticConstants::try_int64(left)
            && scale > 1
        {
            return Some((right.clone(), scale));
        }
        None
    }

    /// C# `TryUnscaledIndex` (ArrayAddressing.cs:2138)。
    fn try_unscaled_index(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, i64)> {
        let current =
            (*SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)).clone();
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "*" | "mul")
            && let Some(found) = Self::try_scaled_index(left, right)
        {
            return Some(found);
        }
        None
    }

    /// C# `TryShiftedIndex` (ArrayAddressing.cs:2835)。
    fn try_shifted_index(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, i64)> {
        let current =
            (*SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)).clone();
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<<" | "lsl") {
            return None;
        }
        let bits = SemanticConstants::try_int64(right)?;
        if !(0..=6).contains(&bits) {
            return None;
        }
        let scale = 1i64 << bits;
        if scale > 1 {
            Some(((**left).clone(), scale))
        } else {
            None
        }
    }

    /// C# `TryPeelScale` (ArrayAddressing.cs:2156)：缩放恰好等于步长时给出未缩放下标。
    pub(crate) fn try_peel_scale(
        index: &SemanticExpression,
        stride: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let current = (*SemanticDefinitions::deref(&Arc::new(index.clone()), definitions)).clone();
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "*" | "mul") => {
                if Self::matches_scale(right, stride) {
                    return Some((**left).clone());
                }
                if Self::matches_scale(left, stride) {
                    return Some((**right).clone());
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<<" | "lsl") => {
                let bits = SemanticConstants::try_int64(right)?;
                if (0..=4).contains(&bits) && (1i64 << bits) == stride as i64 {
                    return Some((**left).clone());
                }
                // x << k、元素宽 2^s、k > s：x·2^k = (x << (k-s))·元素宽。
                if let Some(stride_bits) = Self::stride_log2(stride)
                    && bits > stride_bits as i64
                    && bits <= 16
                {
                    return Some(SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("<<"),
                            left: left.clone(),
                            right: Arc::new(Self::constant_index(
                                bits - stride_bits as i64,
                                &current.evidence,
                            )),
                        },
                        current.ty.clone(),
                        current.evidence.clone(),
                    ));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.ubfiz" && arguments.len() >= 3 => {
                let lsb = SemanticConstants::try_int64(&arguments[1])?;
                if (0..=4).contains(&lsb) && (1i64 << lsb) == stride as i64 {
                    Some(arguments[0].clone())
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left: raised_value,
                right: back,
            } if operator.as_ref() == ">>" => {
                let back_bits = SemanticConstants::try_int64(back)?;
                // (x << 32) >> (32 − s)：低 32 位符号扩展再乘元素宽。
                if let Some(narrow_bits) = Self::stride_log2(stride)
                    && back_bits == 32 - narrow_bits as i64
                    && let Some(low_word) = Self::try_high_word(raised_value, definitions, 0)
                {
                    let evidence = low_word.evidence.clone();
                    return Some(SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: Arc::from("truncate"),
                            operand: Arc::new(low_word),
                        },
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence,
                    ));
                }
                // sbfiz：(i << 32) >> s，down 在 28..=32。
                if let SemanticExpressionKind::Binary {
                    operator: inner_op,
                    left: widened_left,
                    right: widened_right,
                } = &raised_value.kind
                    && matches!(inner_op.as_ref(), "<<" | "lsl")
                {
                    let up = SemanticConstants::try_int64(widened_right)?;
                    let down = back_bits;
                    if up == 32
                        && (28..=32).contains(&down)
                        && (1i64 << (32 - down)) == stride as i64
                    {
                        return Some((**widened_left).clone());
                    }
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "|" | "or") => {
                let (low, high_side) = Self::or_constant(left, right)?;
                let high = Self::peel_width_conversions(&high_side, definitions);
                let SemanticExpressionKind::Binary {
                    operator: high_op,
                    left: high_left,
                    right: high_right,
                } = &high.kind
                else {
                    return None;
                };
                if !matches!(high_op.as_ref(), "<<" | "lsl") {
                    return None;
                }
                let high_bits = SemanticConstants::try_int64(high_right)?;
                let low_stride_bits = Self::stride_log2(stride)? as i64;
                if high_bits < low_stride_bits
                    || high_bits > 16
                    || low < 0
                    || low >= (1i64 << Self::known_trailing_zeros(&high, definitions, 0))
                    || low % stride as i64 != 0
                {
                    return None;
                }
                let shifted_left = if high_bits == low_stride_bits {
                    high_left.clone()
                } else {
                    Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("<<"),
                            left: high_left.clone(),
                            right: Arc::new(Self::constant_index(
                                high_bits - low_stride_bits,
                                &high.evidence,
                            )),
                        },
                        high.ty.clone(),
                        high.evidence.clone(),
                    ))
                };
                Some(SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("|"),
                        left: shifted_left,
                        right: Arc::new(Self::constant_index(
                            low / stride as i64,
                            &current.evidence,
                        )),
                    },
                    current.ty.clone(),
                    current.evidence.clone(),
                ))
            }
            _ => {
                // ARM64 移位加减强度削弱：代数求线性系数，等于步长时直接剥出逻辑下标。
                if stride > 1
                    && let Some((scaled_var, factor)) =
                        Self::try_linear_scale(&current, definitions, 0)
                    && factor == stride as i64
                {
                    return Some(scaled_var);
                }
                None
            }
        }
    }

    fn constant_index(value: i64, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression::constant(
            ConstValue::I64(value),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        )
    }

    /// C# `TryHighWord` (ArrayAddressing.cs:2468)：低 32 位全零的「高位字」给出低 32 位的量。
    fn try_high_word(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<SemanticExpression> {
        if depth > 4 {
            return None;
        }
        let current =
            (*SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)).clone();
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<<" | "lsl") => {
                let bits = SemanticConstants::try_int64(right)?;
                if bits == 32 {
                    Some((**left).clone())
                } else {
                    None
                }
            }
            SemanticExpressionKind::Constant { .. } => {
                let value = SemanticConstants::try_int64(&current)?;
                if value & 0xFFFF_FFFF == 0 {
                    Some(Self::constant_index(value >> 32, &current.evidence))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                let mut left_low = Self::try_high_word(left, definitions, depth + 1)?;
                let mut right_low = Self::try_high_word(right, definitions, depth + 1)?;
                let ty = TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: current.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                // 常量放到右边，负常量的加写成减。
                if operator.as_ref() == "+"
                    && SemanticConstants::try_int64(&left_low).is_some()
                    && SemanticConstants::try_int64(&right_low).is_none()
                {
                    std::mem::swap(&mut left_low, &mut right_low);
                }
                if operator.as_ref() == "+"
                    && let Some(addend) = SemanticConstants::try_int64(&right_low)
                    && addend < 0
                {
                    return Some(SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("-"),
                            left: Arc::new(left_low),
                            right: Arc::new(Self::constant_index(-addend, &right_low.evidence)),
                        },
                        ty,
                        current.evidence.clone(),
                    ));
                }
                Some(SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Arc::new(left_low),
                        right: Arc::new(right_low),
                    },
                    ty,
                    current.evidence.clone(),
                ))
            }
            _ => None,
        }
    }

    /// C# `IsVisiblyScaled` (ArrayAddressing.cs:2514)。
    fn is_visibly_scaled(
        index: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::peel_conversions(&SemanticDefinitions::deref(
            &Arc::new(index.clone()),
            definitions,
        ));
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<<" | "lsl") => {
                SemanticConstants::try_int64(right).is_some_and(|bits| bits > 0)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == ">>" => {
                if matches!(&left.kind, SemanticExpressionKind::Binary { operator: lop, .. } if matches!(lop.as_ref(), "<<" | "lsl"))
                {
                    return true;
                }
                SemanticConstants::try_int64(right)
                    .is_some_and(|back_bits| back_bits > 0 && back_bits < 32)
                    && Self::try_high_word(left, definitions, 0).is_some()
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "*" | "mul") => {
                SemanticConstants::try_int64(right).is_some_and(|v| v > 1)
                    || SemanticConstants::try_int64(left).is_some_and(|v| v > 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                matches!(name.as_ref(), "arm64.ubfiz" | "arm64.sbfiz")
            }
            _ => false,
        }
    }

    /// C# `MatchesScale` (ArrayAddressing.cs:2534)。
    fn matches_scale(expression: &SemanticExpression, stride: i32) -> bool {
        SemanticConstants::try_int64(expression).is_some_and(|value| {
            value > 1
                && (value == stride as i64
                    || Self::is_padded_stride(stride, value)
                    || Self::is_cursor_element_stride(stride, value))
        })
    }

    fn is_exact_stride_element(element_type: &TypeConstraint) -> bool {
        matches!(
            element_type,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        )
    }

    fn is_padded_stride(measured: i32, stride: i64) -> bool {
        measured > 0
            && stride > measured as i64
            && stride - (measured as i64) < 8
            && stride % 8 == 0
    }

    fn is_cursor_element_stride(measured: i32, stride: i64) -> bool {
        measured > 0 && measured <= 8 && stride > 8 && stride % 8 == 0
    }

    /// C# `TryCommutedScaledArray` (ArrayAddressing.cs:2545)。
    fn try_commuted_scaled_array(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, SemanticExpression, i64)> {
        if let Some((array, bits)) = Self::try_array_shift(left, definitions)
            && !Self::is_array_typed(right, definitions)
        {
            let scale = 1i64 << bits;
            if scale > 1 {
                return Some((array, right.clone(), scale));
            }
        }
        if let Some((array, bits)) = Self::try_array_shift(right, definitions)
            && !Self::is_array_typed(left, definitions)
        {
            let scale = 1i64 << bits;
            if scale > 1 {
                return Some((array, left.clone(), scale));
            }
        }
        None
    }

    /// C# `TryArrayShift` (ArrayAddressing.cs:2575)。
    fn try_array_shift(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, i32)> {
        let current =
            (*SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)).clone();
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<<" | "lsl") {
            return None;
        }
        let amount = SemanticConstants::try_int64(right)?;
        if !(1..=4).contains(&amount) || !Self::is_array_typed(left, definitions) {
            return None;
        }
        Some(((**left).clone(), amount as i32))
    }

    /// C# `TryAddressScale` (ArrayAddressing.cs:1820)：地址里的下标缩放；返回 scale（>1 才 Some）。
    pub fn try_address_scale(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let peeled = Self::peel_conversions(expression);
        let (_, _, scale) = Self::try_array_and_index(&peeled, definitions)?;
        if scale > 1 { Some(scale) } else { None }
    }

    /// C# `TryLeadingReferenceField` (ArrayAddressing.cs:1687)。
    pub fn try_leading_reference_field(
        element_key: Option<&TypeKey>,
        slot: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let typed = element_key?;
        if !matches!(slot.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        let field = InstanceOffsetFields::resolve(typed, 0, slot, lookup, context, evidence, None)?;
        if !matches!(field.ty, TypeConstraint::ManagedReference { .. }) {
            return None;
        }
        if lookup.is_value_type(typed, context) == Some(true) {
            return Some(field);
        }
        match Self::try_element_stride(&slot.ty, Some(lookup), context) {
            Some(stride) if stride > 8 => Some(field),
            _ => None,
        }
    }

    /// C# `IsCollectionItemsArray` (ArrayAddressing.cs:2779)。
    pub fn is_collection_items_array(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current =
            (*SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)).clone();
        let mut seen: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !seen.insert(*id) {
                break;
            }
            let Some(next) = definitions.get(id) else {
                break;
            };
            if **next == current {
                break;
            }
            current = (*SemanticDefinitions::deref(next, definitions)).clone();
        }
        matches!(&current.kind, SemanticExpressionKind::Field { key, .. } if matches!(key.name.as_ref(), "_items" | "_array"))
    }

    /// C# `TryCollectionItemsElement` (ArrayAddressing.cs:2796)。
    pub fn try_collection_items_element(
        array: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<TypeConstraint> {
        let mut current =
            (*SemanticDefinitions::deref(&Arc::new(array.clone()), definitions)).clone();
        let mut seen: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !seen.insert(*id) {
                break;
            }
            let Some(next) = definitions.get(id) else {
                break;
            };
            if **next == current {
                break;
            }
            current = (*SemanticDefinitions::deref(next, definitions)).clone();
        }
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(key.name.as_ref(), "_items" | "_array") {
            return None;
        }
        let owner = Self::element_key(&receiver.ty)?;
        let element = WellKnownBclMembers::items_element(&owner)?;
        let evidence = array.evidence.clone();
        let value = TypeConstraint::ManagedValue {
            ty: element.clone(),
            evidence: evidence.clone(),
        };
        let reference = TypeConstraint::ManagedReference {
            ty: Some(element.clone()),
            evidence,
        };
        match lookup.and_then(|l| l.is_value_type(&element, context.or(Some(&element)))) {
            Some(true) => Some(value),
            Some(false) => Some(reference),
            None => match Self::try_element_stride(&value, lookup, context) {
                Some(stride) if stride > 0 && stride != 8 => Some(value),
                _ => Some(reference),
            },
        }
    }

    /// C# `TrySplitAdd` (ArrayAddressing.cs:3542)：拆 `a + b` 形（含 ptr.add）。
    fn try_split_add(
        expression: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                Some(((**left).clone(), (**right).clone()))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
                Some((arguments[0].clone(), arguments[1].clone()))
            }
            _ => None,
        }
    }

    /// C# `SameAddressOperand` (ArrayAddressing.cs:3570)。
    fn same_address_operand(left: &SemanticExpression, right: &SemanticExpression) -> bool {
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
                        (Some(la), Some(lb)) => Self::same_address_operand(la, lb),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// C# `IsShiftedArrayBase` (ArrayAddressing.cs:2619)。
    fn is_shifted_array_base(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let defined = Self::peel_conversions(&SemanticDefinitions::deref(
            &Arc::new(expression.clone()),
            definitions,
        ));
        match Self::try_split_add(&defined) {
            Some((left, right)) => {
                Self::is_array_typed(&left, definitions)
                    != Self::is_array_typed(&right, definitions)
            }
            None => false,
        }
    }

    /// C# `OrConstant` (ArrayAddressing.cs:2452)：按位或的常量侧与另一侧。
    fn or_constant(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> Option<(i64, SemanticExpression)> {
        if let Some(constant) = SemanticConstants::try_int64(right) {
            return Some((constant, (**left).clone()));
        }
        if let Some(constant) = SemanticConstants::try_int64(left) {
            return Some((constant, (**right).clone()));
        }
        None
    }

    fn stride_log2(stride: i32) -> Option<i32> {
        if stride > 0 && (stride & (stride - 1)) == 0 {
            Some(stride.trailing_zeros() as i32)
        } else {
            None
        }
    }

    /// C# `KnownTrailingZeros` (ArrayAddressing.cs:2412)。
    fn known_trailing_zeros(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> i32 {
        if depth > 8 {
            return 0;
        }
        let current = Self::peel_width_conversions(expression, definitions);
        let zeros = match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<<" | "lsl") => {
                match SemanticConstants::try_int64(right) {
                    Some(bits) if (0..63).contains(&bits) => {
                        bits as i32 + Self::known_trailing_zeros(left, definitions, depth + 1)
                    }
                    _ => 0,
                }
            }
            _ => 0,
        };
        zeros.min(62)
    }

    /// C# `CombineShiftedIndex` (ArrayAddressing.cs:417)。
    fn combine_shifted_index(
        index: SemanticExpression,
        shifted_extra: Option<SemanticExpression>,
    ) -> SemanticExpression {
        match shifted_extra {
            None => index,
            Some(extra) => {
                if Self::is_zero_index(&index) {
                    extra
                } else {
                    let ty = index.ty.clone();
                    let evidence = index.evidence.clone();
                    SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("+"),
                            left: Arc::new(index),
                            right: Arc::new(extra),
                        },
                        ty,
                        evidence,
                    )
                }
            }
        }
    }

    /// C# `IsZeroIndex` (ArrayAddressing.cs:3806)。
    fn is_zero_index(index: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(index) == Some(0)
    }

    /// C# `Zero` (ArrayAddressing.cs:3241)。
    fn zero_index(evidence: &EvidenceSet) -> SemanticExpression {
        Self::constant_index(0, evidence)
    }

    /// C# `ShiftIndex` (ArrayAddressing.cs:3731)：下标加常量（常量合并进已有加减）。
    fn shift_index(index: SemanticExpression, start: i64) -> SemanticExpression {
        if start == 0 {
            return index;
        }
        if let Some(current) = SemanticConstants::try_int64(&index) {
            return Self::constant_index(current + start, &index.evidence);
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &index.kind
            && matches!(operator.as_ref(), "+" | "-" | "add" | "sub")
            && let Some(existing) = SemanticConstants::try_int64(right)
        {
            let net = if matches!(operator.as_ref(), "+" | "add") {
                existing + start
            } else {
                start - existing
            };
            if net == 0 {
                return (**left).clone();
            }
            if net > 0 {
                return SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: left.clone(),
                        right: Arc::new(Self::constant_index(net, &index.evidence)),
                    },
                    index.ty.clone(),
                    index.evidence.clone(),
                );
            }
            return SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("-"),
                    left: left.clone(),
                    right: Arc::new(Self::constant_index(-net, &index.evidence)),
                },
                index.ty.clone(),
                index.evidence.clone(),
            );
        }
        SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(index.clone()),
                right: Arc::new(Self::constant_index(start, &index.evidence)),
            },
            index.ty.clone(),
            index.evidence.clone(),
        )
    }

    /// C# `TryPromoteDataPointerOffset` (ArrayAddressing.cs:1719)。
    /// 返回提升后的 offset；不认时为 None。
    fn try_promote_data_pointer_offset(offset: i64, scaled: i64, stride: i32) -> Option<i64> {
        if offset < 0 {
            return None;
        }
        let element = if stride > 0 {
            stride as i64
        } else if scaled > 1 {
            scaled
        } else {
            0
        };
        if element <= 0 || offset >= element {
            return None;
        }
        if scaled > 1
            && scaled != element
            && !Self::is_padded_stride(element as i32, scaled)
            && !Self::is_cursor_element_stride(element as i32, scaled)
        {
            return None;
        }
        if scaled <= 1 && stride <= 0 {
            return None;
        }
        Some(offset + ManagedArrayType::VECTOR_OFFSET as i64)
    }

    /// C# `TryNegativeElementOffset` (ArrayAddressing.cs:1761)。
    /// 返回 `(new_index, field_offset)`。
    fn try_negative_element_offset(
        offset: i64,
        scaled: i64,
        stride: i32,
        index: &SemanticExpression,
    ) -> Option<(SemanticExpression, i64)> {
        let element = if stride > 0 {
            stride as i64
        } else if scaled > 1 {
            scaled
        } else {
            0
        };
        if element <= 0 || offset >= 0 {
            return None;
        }
        if scaled > 1
            && scaled != element
            && !Self::is_padded_stride(element as i32, scaled)
            && !Self::is_cursor_element_stride(element as i32, scaled)
        {
            return None;
        }
        let mut back = 0;
        let mut field = offset;
        while field < 0 {
            field += element;
            back += 1;
            if back > 8 {
                return None;
            }
        }
        if field >= element {
            return None;
        }
        let mut new_index = index.clone();
        if back > 0 {
            let previous = Self::shift_index(index.clone(), -back);
            if SemanticConstants::try_int64(&previous).is_some_and(|c| c < 0) {
                return None;
            }
            new_index = previous;
        }
        Some((new_index, field))
    }
}

impl ArrayAddressing {
    fn intrinsic(
        name: &str,
        arguments: Vec<SemanticExpression>,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        Self::intrinsic_width(name, arguments, ty, evidence, 0)
    }

    fn intrinsic_width(
        name: &str,
        arguments: Vec<SemanticExpression>,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
        access_width: i32,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(name),
                arguments: Arc::from(arguments),
                access: None,
                is_slot_address: false,
                access_width,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty,
            evidence.clone(),
        )
    }

    /// C# `PeelShiftedArrayRoot` (ArrayAddressing.cs:436) + 内嵌 `TryMatchShiftedBase` (:483)。
    /// 返回 `(array, offset, shiftedExtra)`。
    fn peel_shifted_array_root(
        array_in: &SemanticExpression,
        mut offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> (SemanticExpression, i64, Option<SemanticExpression>) {
        let mut array = array_in.clone();
        let mut total_extra: Option<SemanticExpression> = None;
        for _depth in 0..4 {
            let defined = Self::peel_conversions(&Self::deref_owned(&array, definitions));
            let Some((left, right)) = Self::try_split_add(&defined) else {
                break;
            };
            let matched = Self::try_match_shifted_base(&left, &right, definitions, lookup, context)
                .or_else(|| {
                    Self::try_match_shifted_base(&right, &left, definitions, lookup, context)
                });
            let Some((base_arr, mut extra_index, bakled_header)) = matched else {
                break;
            };
            offset += bakled_header;
            // 布尔比较结果乘元素宽：写成整数条件 `(cond ? 1 : 0)`。
            if matches!(&extra_index.ty, TypeConstraint::Integer { width: 1, .. }) {
                let int_ty = Self::int_type(32, Signedness::Signed, &extra_index.evidence);
                let evidence = extra_index.evidence.clone();
                extra_index = Self::intrinsic(
                    "ssa.select",
                    vec![
                        extra_index.clone(),
                        Self::constant_index(1, &evidence),
                        Self::constant_index(0, &evidence),
                    ],
                    int_ty,
                    &evidence,
                );
            }
            array = base_arr;
            total_extra = Some(match total_extra {
                None => extra_index,
                Some(total) => SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: Arc::new(total.clone()),
                        right: Arc::new(extra_index.clone()),
                    },
                    total.ty.clone(),
                    extra_index.evidence.clone(),
                ),
            });
        }
        (array, offset, total_extra)
    }

    fn try_match_shifted_base(
        candidate_array: &SemanticExpression,
        candidate_offset: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<(SemanticExpression, SemanticExpression, i64)> {
        let peeled_arr = Self::peel_array_root(candidate_array, definitions);
        let deref_arr = Self::deref_owned(&peeled_arr, definitions);
        let elem = ManagedArrayType::try_element(&deref_arr.ty)
            .or_else(|| ManagedArrayType::try_element(&peeled_arr.ty))?;
        let refined = Self::refine_value_element(&elem, lookup, context);
        let element_stride = Self::try_element_stride(&refined, lookup, context)?;
        if element_stride <= 0 {
            return None;
        }
        if let Some(extra) = Self::try_peel_scale(candidate_offset, element_stride, definitions) {
            return Some((peeled_arr, extra, 0));
        }
        let deref_offset =
            Self::peel_conversions(&Self::deref_owned(candidate_offset, definitions));
        if let Some((without_header, const_header)) = Self::try_peel_constant_offset(&deref_offset)
            && const_header == Self::VECTOR_OFFSET
            && let Some(extra) = Self::try_peel_scale(&without_header, element_stride, definitions)
        {
            return Some((peeled_arr, extra, const_header));
        }
        // 条件字节偏移：`cond ? k1 * stride : k2 * stride`。
        let peeled_off = Self::peel_conversions(&Self::deref_owned(candidate_offset, definitions));
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled_off.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
            && let Some(true_bytes) = SemanticConstants::try_int64(&arguments[1])
            && let Some(false_bytes) = SemanticConstants::try_int64(&arguments[2])
            && true_bytes % element_stride as i64 == 0
            && false_bytes % element_stride as i64 == 0
        {
            let int_ty = Self::int_type(32, Signedness::Signed, &peeled_off.evidence);
            let extra = Self::intrinsic(
                "ssa.select",
                vec![
                    arguments[0].clone(),
                    Self::constant_index(true_bytes / element_stride as i64, &peeled_off.evidence),
                    Self::constant_index(false_bytes / element_stride as i64, &peeled_off.evidence),
                ],
                int_ty,
                &peeled_off.evidence,
            );
            return Some((peeled_arr, extra, 0));
        }
        None
    }

    /// C# `TryStridedByteCursor` (ArrayAddressing.cs:559)。
    /// 返回 `(logical, fieldOffset)`。
    fn try_strided_byte_cursor(
        index: &SemanticExpression,
        offset: i64,
        stride: i64,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<(SemanticExpression, i64)> {
        let peeled = Self::peel_conversions(index);
        let SemanticExpressionKind::Local { id, .. } = &peeled.kind else {
            return None;
        };
        let cursor = cursors?.get(id)?;
        if cursor.stride <= 0
            || cursor.stride % stride != 0
            || (cursor.stride == stride
                && cursor.origin % stride == 0
                && offset >= Self::VECTOR_OFFSET)
        {
            return None;
        }
        let relative = cursor.origin + offset - Self::VECTOR_OFFSET;
        let within = relative.rem_euclid(stride);
        if relative - within < 0 {
            return None;
        }
        let bias = Self::VECTOR_OFFSET + within - offset;
        let bytes = if bias == 0 {
            index.clone()
        } else if bias > 0 {
            SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("-"),
                    left: Arc::new(index.clone()),
                    right: Arc::new(Self::constant_index(bias, &index.evidence)),
                },
                index.ty.clone(),
                index.evidence.clone(),
            )
        } else {
            SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(index.clone()),
                    right: Arc::new(Self::constant_index(-bias, &index.evidence)),
                },
                index.ty.clone(),
                index.evidence.clone(),
            )
        };
        let logical = SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("/"),
                left: Arc::new(bytes),
                right: Arc::new(Self::constant_index(stride, &index.evidence)),
            },
            Self::int_type(32, Signedness::Signed, &index.evidence),
            index.evidence.clone(),
        );
        Some((logical, within))
    }

    /// C# `TryByteCursorIndex` (ArrayAddressing.cs:604)。
    fn try_byte_cursor_index(
        index: &SemanticExpression,
        stride: i32,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<SemanticExpression> {
        let peeled = Self::peel_conversions(index);
        let SemanticExpressionKind::Local { id, .. } = &peeled.kind else {
            return None;
        };
        let cursor = cursors?.get(id)?;
        if cursor.stride != stride as i64 || cursor.origin % stride as i64 != 0 {
            return None;
        }
        let start = cursor.origin / stride as i64;
        if let Some(index_id) = cursor.index_id {
            let paired = SemanticExpression::local(
                index_id,
                Some(Arc::from("i")),
                Self::int_type(32, Signedness::Signed, &index.evidence),
                index.evidence.clone(),
            );
            return Some(if start == 0 {
                paired
            } else {
                SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: Arc::new(paired.clone()),
                        right: Arc::new(Self::constant_index(start, &index.evidence)),
                    },
                    paired.ty.clone(),
                    index.evidence.clone(),
                )
            });
        }
        let bytes = if cursor.origin == 0 {
            index.clone()
        } else {
            SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("-"),
                    left: Arc::new(index.clone()),
                    right: Arc::new(Self::constant_index(cursor.origin, &index.evidence)),
                },
                index.ty.clone(),
                index.evidence.clone(),
            )
        };
        Some(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("/"),
                left: Arc::new(bytes),
                right: Arc::new(Self::constant_index(stride as i64, &index.evidence)),
            },
            Self::int_type(32, Signedness::Signed, &index.evidence),
            index.evidence.clone(),
        ))
    }

    /// C# `TryRectangularSlot` (ArrayAddressing.cs:663)。
    /// 返回 `(array, row, column, fieldOffset, elementType)`。
    pub fn try_rectangular_slot(
        input_address: &SemanticExpression,
        initial_offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<(
        SemanticExpression,
        SemanticExpression,
        SemanticExpression,
        i64,
        TypeConstraint,
    )> {
        let mut offset = initial_offset;
        let mut address = Self::peel_conversions(input_address);
        let mut visited: HashSet<i32> = HashSet::new();
        while Self::not_revisited(&address, &mut visited) {
            let derefed = Self::deref_owned(&address, definitions);
            if let Some(inner) = Self::try_peel_managed_pointer(&address)
                .or_else(|| Self::try_peel_managed_pointer(&derefed))
                .or_else(|| Self::try_peel_pointer_lane(&address, Some(definitions)))
                .or_else(|| Self::try_peel_pointer_lane(&derefed, Some(definitions)))
            {
                address = inner;
                continue;
            }
            if let Some((peeled, baked)) = Self::try_peel_constant_offset(&address)
                .or_else(|| Self::try_peel_constant_offset(&derefed))
            {
                address = peeled;
                offset += baked;
                continue;
            }
            break;
        }

        let derefed_address = Self::deref_owned(&address, definitions);
        let (array, mut scaled) =
            match Self::try_rectangular_array_and_scaled(&address, definitions)
                .or_else(|| Self::try_rectangular_array_and_scaled(&derefed_address, definitions))
            {
                Some(pair) => (pair.0, Some(pair.1)),
                None => {
                    if Self::is_rectangular_array_typed(&address, definitions) {
                        (address.clone(), None)
                    } else {
                        return None;
                    }
                }
            };

        let derefed_array = Self::deref_owned(&array, definitions);
        let mut element_type = ManagedArrayType::try_element(&derefed_array.ty)
            .or_else(|| ManagedArrayType::try_element(&array.ty))?;
        element_type = Self::refine_value_element(&element_type, lookup, context);
        let measured_stride = Self::try_element_stride(&element_type, lookup, context);
        let has_stride = measured_stride.is_some_and(|stride| stride > 0);
        let mut stride: i32 = measured_stride.unwrap_or(0);

        if let Some(scaled_expr) = &scaled {
            let derefed_scaled = Self::deref_owned(scaled_expr, definitions);
            if let Some((peeled_index, header)) = Self::try_peel_constant_offset(&derefed_scaled)
                && header == Self::VECTOR_OFFSET
            {
                scaled = Some(peeled_index);
                offset += header;
            }
        }

        if offset < Self::VECTOR_OFFSET {
            return None;
        }

        let evidence = address.evidence.clone();
        let mut linear: Option<SemanticExpression> = None;
        let mut folded_row: Option<i64> = None;
        match &scaled {
            None => {
                if !has_stride {
                    return None;
                }
            }
            Some(scaled_expr) => {
                let unscaled_found = Self::try_unscaled_index(scaled_expr, definitions);
                let machine_ok = unscaled_found
                    .as_ref()
                    .is_some_and(|(_, machine)| (2..=1024).contains(machine));
                if machine_ok {
                    let (linear_expr, machine) = unscaled_found.unwrap();
                    linear = Some(linear_expr);
                    if let TypeConstraint::ManagedReference {
                        ty: Some(key),
                        evidence: elem_evidence,
                    } = &element_type
                        && machine > 8
                        && machine % 4 == 0
                    {
                        element_type = TypeConstraint::ManagedValue {
                            ty: key.clone(),
                            evidence: elem_evidence.clone(),
                        };
                        stride = machine as i32;
                    } else if has_stride
                        && machine > stride as i64
                        && machine % stride as i64 == 0
                        && (Self::is_exact_stride_element(&element_type)
                            || !(Self::is_padded_stride(stride, machine)
                                || Self::is_cursor_element_stride(stride, machine)))
                        && Self::try_second_dimension_length(linear.as_ref().unwrap(), definitions)
                            .is_some_and(|folded_bounds| {
                                Self::same_array(&array, &folded_bounds, definitions)
                            })
                    {
                        folded_row = Some(machine / stride as i64);
                    } else if !has_stride
                        || machine == stride as i64
                        || Self::is_padded_stride(stride, machine)
                        || Self::is_cursor_element_stride(stride, machine)
                    {
                        stride = machine as i32;
                    } else {
                        return None;
                    }
                } else if has_stride && stride == 1 {
                    linear = Some(scaled_expr.clone());
                } else if !has_stride
                    || stride <= 1
                    || Self::try_peel_scale(scaled_expr, stride, definitions).is_none()
                {
                    return None;
                } else {
                    linear = Self::try_peel_scale(scaled_expr, stride, definitions);
                }
            }
        }

        if stride <= 0 {
            return None;
        }
        let element_bytes = offset - Self::VECTOR_OFFSET;
        let baked_columns = element_bytes / stride as i64;
        let field_offset = element_bytes % stride as i64;

        let Some(linear_expr) = linear else {
            if baked_columns == 0 {
                return Some((
                    array,
                    Self::constant_index(0, &evidence),
                    Self::constant_index(0, &evidence),
                    field_offset,
                    element_type,
                ));
            }
            let second_length = Self::try_constant_second_dimension(&array, definitions)?;
            if second_length <= 0 {
                return None;
            }
            return Some((
                array,
                Self::constant_index(baked_columns / second_length, &evidence),
                Self::constant_index(baked_columns % second_length, &evidence),
                field_offset,
                element_type,
            ));
        };

        if let Some(constant_row) = folded_row {
            return Some((
                array,
                Self::constant_index(constant_row, &evidence),
                Self::constant_index(baked_columns, &evidence),
                field_offset,
                element_type,
            ));
        }

        if let Some((cubic_array, row, middle, last)) =
            Self::try_cubic_linear_index(&linear_expr, definitions)
        {
            if baked_columns != 0 || !Self::same_array(&array, &cubic_array, definitions) {
                return None;
            }
            let column = Self::intrinsic(
                Self::TRAILING_INDICES,
                vec![middle.clone(), last],
                middle.ty.clone(),
                &evidence,
            );
            return Some((array, row, column, field_offset, element_type));
        }

        if let Some((bounds_array, row, mut column)) =
            Self::try_rectangular_linear_index(&linear_expr, definitions)
        {
            if !Self::same_array(&array, &bounds_array, definitions) {
                return None;
            }
            column = Self::add_constant(&column, baked_columns, &evidence);
            return Some((array, row, column, field_offset, element_type));
        }

        if let Some((bounds_array, row)) =
            Self::try_bounds_length_product(&linear_expr, definitions)
        {
            if !Self::same_array(&array, &bounds_array, definitions) {
                return None;
            }
            return Some((
                array,
                row,
                Self::constant_index(baked_columns, &evidence),
                field_offset,
                element_type,
            ));
        }

        if let Some(bounds_array) = Self::try_second_dimension_length(&linear_expr, definitions) {
            if !Self::same_array(&array, &bounds_array, definitions) {
                return None;
            }
            return Some((
                array,
                Self::constant_index(1, &evidence),
                Self::constant_index(baked_columns, &evidence),
                field_offset,
                element_type,
            ));
        }

        None
    }

    /// C# `TryConstantSecondDimension` (ArrayAddressing.cs:901)。
    fn try_constant_second_dimension(
        array: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let derefed = Self::deref_owned(array, definitions);
        if let SemanticExpressionKind::NewArray { extra_lengths, .. } = &derefed.kind
            && let Some(second) = extra_lengths.first()
        {
            return SemanticConstants::try_int64(second);
        }
        None
    }

    /// C# `TryIndexedVector` (ArrayAddressing.cs:938)。
    /// 返回 `(array, index, elementType)`。
    pub fn try_indexed_vector(
        address: &SemanticExpression,
        index_expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<(SemanticExpression, SemanticExpression, TypeConstraint)> {
        let mut current = Self::deref_owned(address, definitions);
        if matches!(
            current.kind,
            SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::Call { .. }
        ) {
            current = address.clone();
        }
        let mut baked: i64 = 0;
        if let Some((peeled, value)) = Self::try_peel_constant_offset(&current) {
            current = peeled;
            baked = value;
        } else {
            let derefed = Self::deref_owned(&current, definitions);
            if let Some((peeled, value)) = Self::try_peel_constant_offset(&derefed) {
                current = peeled;
                baked = value;
            }
        }

        if !Self::is_array_typed(&current, definitions) {
            let native = Self::try_native_array_slot(
                &current,
                baked,
                Some(index_expression),
                definitions,
                lookup,
                context,
            )?;
            if native.2 != 0 {
                return None;
            }
            return Some((native.0, native.1, native.3));
        }

        if baked < Self::VECTOR_OFFSET {
            if baked != 0 || Self::is_collected_cursor(&current, cursors) {
                return None;
            }
            return Self::try_header_biased_scaled(
                &current,
                index_expression,
                definitions,
                lookup,
                context,
            );
        }

        let typed = Self::deref_owned(&current, definitions);
        let mut element_type = ManagedArrayType::try_element(&typed.ty)
            .or_else(|| ManagedArrayType::try_element(&current.ty))?;
        element_type = Self::refine_value_element(&element_type, lookup, context);
        let stride = Self::try_element_stride(&element_type, lookup, context)?;
        if stride <= 0 {
            return None;
        }
        let extra = baked - Self::VECTOR_OFFSET;
        if extra % stride as i64 != 0 {
            return None;
        }
        let mut index = index_expression.clone();
        if let Some(unscaled) = Self::try_peel_scale(&index, stride, definitions) {
            index = unscaled;
        } else if stride > 1
            && let Some(logical) = Self::try_byte_cursor_index(&index, stride, cursors)
        {
            index = logical;
        } else if stride > 1
            && (Self::is_visibly_scaled(&index, definitions) || !Self::is_zero_index(&index))
        {
            return None;
        }
        let start = extra / stride as i64;
        if start > 0 {
            index = SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(Self::constant_index(start, &index.evidence)),
                    right: Arc::new(index.clone()),
                },
                index.ty.clone(),
                index.evidence.clone(),
            );
        }
        Some((current, index, element_type))
    }

    /// C# `LastDimensionElement` (ArrayAddressing.cs:1065)：多维数组只有最后一维下标在。
    pub fn last_dimension_element(
        address: &SemanticExpression,
        index_expression_in: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let mut current = Self::deref_owned(address, definitions);
        let mut index_expression = index_expression_in.clone();
        // 下标外提到循环外：常数下标改回 ptr.add 里的那颗。
        if matches!(
            index_expression.kind,
            SemanticExpressionKind::Constant { .. }
        ) && let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "ptr.add"
            && arguments.len() == 2
            && Self::is_rectangular_array_typed(&arguments[0], definitions)
        {
            let hoisted_array = arguments[0].clone();
            let hoisted_index = arguments[1].clone();
            current = SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(hoisted_array.clone()),
                    right: Arc::new(index_expression.clone()),
                },
                hoisted_array.ty.clone(),
                evidence.clone(),
            );
            index_expression = hoisted_index;
        }

        let (array, baked) = Self::try_peel_constant_offset(&current)?;
        if baked < Self::VECTOR_OFFSET || !Self::is_rectangular_array_typed(&array, definitions) {
            return None;
        }
        let typed = Self::deref_owned(&array, definitions);
        let rank = ManagedArrayType::rank_of(&array.ty).max(ManagedArrayType::rank_of(&typed.ty));
        let mut element_type = ManagedArrayType::try_element(&typed.ty)
            .or_else(|| ManagedArrayType::try_element(&array.ty))?;
        element_type = Self::refine_value_element(&element_type, lookup, context);
        let stride = Self::try_element_stride(&element_type, lookup, context)?;
        if stride <= 0 || (baked - Self::VECTOR_OFFSET) % stride as i64 != 0 {
            return None;
        }
        let last = Self::try_peel_scale(&index_expression, stride, definitions)?;
        if Self::mentions_dimension_length(&last, definitions) {
            return None;
        }
        let last = Self::add_constant(
            &last,
            (baked - Self::VECTOR_OFFSET) / stride as i64,
            evidence,
        );
        let zero = Self::constant_index(0, evidence);
        let second = if rank <= 2 {
            last.clone()
        } else {
            let mut arguments: Vec<SemanticExpression> =
                (0..(rank - 2)).map(|_| zero.clone()).collect();
            arguments.push(last.clone());
            Self::intrinsic(Self::TRAILING_INDICES, arguments, last.ty.clone(), evidence)
        };
        Some(SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array: Arc::new(array),
                index: Arc::new(zero),
                second: Some(Arc::new(second)),
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            element_type,
            evidence.clone(),
        ))
    }

    /// C# `MentionsDimensionLength` (ArrayAddressing.cs:1116)。
    fn mentions_dimension_length(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        match &current.kind {
            SemanticExpressionKind::Call { display_name, .. }
                if matches!(display_name.as_ref(), "GetLength" | "GetUpperBound") =>
            {
                true
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::mentions_dimension_length(left, definitions)
                    || Self::mentions_dimension_length(right, definitions)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.add" | "ptr.add") => arguments
                .iter()
                .any(|argument| Self::mentions_dimension_length(argument, definitions)),
            _ => {
                Self::try_constant_offset_load(&current, definitions).is_some_and(|(bounds, _)| {
                    Self::try_constant_offset_load(&bounds, definitions).is_some_and(
                        |(owner, bounds_offset)| {
                            bounds_offset == Self::BOUNDS_OFFSET
                                && Self::is_rectangular_array_typed(&owner, definitions)
                        },
                    )
                })
            }
        }
    }

    /// C# `TryNativeArraySlot` (ArrayAddressing.cs:1139)。
    /// 返回 `(array, index, fieldOffset, elementType)`。
    fn try_native_array_slot(
        address: &SemanticExpression,
        immediate: i64,
        separate_byte_index: Option<&SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<(SemanticExpression, SemanticExpression, i64, TypeConstraint)> {
        let (basis, embedded, embedded_scale, mut constant) =
            Self::try_split_buffer_address(address, definitions);
        let (array, element_type) =
            Self::try_native_buffer(&basis, definitions, &address.evidence)?;
        let stride = Self::try_element_stride(&element_type, lookup, context)?;
        if stride <= 0 {
            return None;
        }
        constant += immediate;
        let logical: SemanticExpression;
        if let Some(separate) = separate_byte_index {
            if embedded.is_some() {
                return None;
            }
            if let Some(peeled) = Self::try_peel_scale(separate, stride, definitions) {
                logical = peeled;
            } else if stride != 1 {
                return None;
            } else {
                logical = Self::peel_pointer_cast(&Self::deref_owned(separate, definitions));
            }
        } else if embedded.is_some() && embedded_scale == stride as i64 {
            logical = embedded.unwrap();
        } else if embedded.is_none() && matches!(array.ty, TypeConstraint::NativePointer { .. }) {
            let element = constant.div_euclid(stride as i64);
            let field_offset = constant - element * stride as i64;
            return Some((
                array,
                Self::constant_index(element, &address.evidence),
                field_offset,
                element_type,
            ));
        } else {
            return None;
        }

        let pointer = matches!(array.ty, TypeConstraint::NativePointer { .. });
        if constant < 0 && !pointer {
            return None;
        }
        let extra = constant.div_euclid(stride as i64);
        let field_offset = constant - extra * stride as i64;
        let index = if extra == 0 {
            logical
        } else {
            SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(logical.clone()),
                    right: Arc::new(Self::constant_index(extra, &logical.evidence)),
                },
                logical.ty.clone(),
                logical.evidence.clone(),
            )
        };
        Some((array, index, field_offset, element_type))
    }

    /// C# `TrySplitBufferAddress` (ArrayAddressing.cs:1231)。
    /// 返回 `(basis, embedded, embeddedScale, constant)`。
    fn try_split_buffer_address(
        address: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> (SemanticExpression, Option<SemanticExpression>, i64, i64) {
        let mut current = Self::peel_pointer_cast(&Self::deref_owned(address, definitions));
        if matches!(
            current.kind,
            SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::Call { .. }
        ) {
            current = Self::copied_storage(address, definitions);
        }
        let mut embedded: Option<SemanticExpression> = None;
        let mut embedded_scale: i64 = 0;
        let mut constant: i64 = 0;
        for _depth in 0..6 {
            current = Self::peel_pointer_cast(&current);
            let mut continued = false;
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && matches!(operator.as_ref(), "+" | "add")
            {
                if let Some(right_value) = SemanticConstants::try_int64(right) {
                    constant += right_value;
                    current = (**left).clone();
                    continued = true;
                } else if let Some(left_value) = SemanticConstants::try_int64(left) {
                    constant += left_value;
                    current = (**right).clone();
                    continued = true;
                } else if embedded.is_none()
                    && let Some((index, scale)) = Self::try_buffer_scale(right, definitions)
                {
                    embedded = Some(index);
                    embedded_scale = scale;
                    current = (**left).clone();
                    continued = true;
                } else if embedded.is_none()
                    && let Some((index, scale)) = Self::try_buffer_scale(left, definitions)
                {
                    embedded = Some(index);
                    embedded_scale = scale;
                    current = (**right).clone();
                    continued = true;
                }
            }
            if continued {
                continue;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(name.as_ref(), "ptr.add" | "arm64.add")
                && arguments.len() >= 2
            {
                if let Some(added) = SemanticConstants::try_int64(&arguments[1]) {
                    constant += added;
                    current = arguments[0].clone();
                    continue;
                }
                if embedded.is_none()
                    && let Some((index, scale)) = Self::try_buffer_scale(&arguments[1], definitions)
                {
                    embedded = Some(index);
                    embedded_scale = scale;
                    current = arguments[0].clone();
                    continue;
                }
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(
                    name.as_ref(),
                    "arm64.smaddl" | "arm64.umaddl" | "arm64.madd"
                )
                && arguments.len() == 3
                && embedded.is_none()
                && Self::try_scaled_index(&arguments[0], &arguments[1]).is_some()
            {
                let (scaled, madd_scale) =
                    Self::try_scaled_index(&arguments[0], &arguments[1]).unwrap();
                embedded = Some(scaled);
                embedded_scale = madd_scale;
                current = arguments[2].clone();
                continue;
            }
            break;
        }
        (
            Self::peel_pointer_cast(&current),
            embedded,
            embedded_scale,
            constant,
        )
    }

    /// C# `TryBufferScale` (ArrayAddressing.cs:1331)。
    fn try_buffer_scale(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, i64)> {
        let current = Self::peel_pointer_cast(&Self::deref_owned(expression, definitions));
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "*" | "mul")
            && let Some(found) = Self::try_scaled_index(left, right)
        {
            return Some(found);
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "<<" | "lsl")
            && let Some(bits) = SemanticConstants::try_int64(right)
            && (1..=4).contains(&bits)
        {
            return Some(((**left).clone(), 1i64 << bits));
        }
        None
    }

    /// C# `TryNativeBuffer` (ArrayAddressing.cs:1394)。
    fn try_native_buffer(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        evidence: &EvidenceSet,
    ) -> Option<(SemanticExpression, TypeConstraint)> {
        if let Some((buffer, element_key)) = Self::try_native_array_value(expression, definitions) {
            let element_type = Self::native_element_type(&element_key, evidence);
            return Some((buffer, element_type));
        }
        let storage = Self::copied_storage(expression, definitions);
        if matches!(
            storage.kind,
            SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Local { .. }
        ) && let TypeConstraint::NativePointer {
            pointee: Some(pointee),
            ..
        } = &storage.ty
            && Self::is_native_pointee(pointee)
        {
            return Some((storage.clone(), (**pointee).clone()));
        }
        None
    }

    fn is_native_pointee(pointee: &TypeConstraint) -> bool {
        match pointee {
            TypeConstraint::Integer { width, .. } => *width >= 8,
            TypeConstraint::Float { .. } | TypeConstraint::Enum { .. } => true,
            TypeConstraint::ManagedValue { ty, .. } => {
                !(ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void")
            }
            _ => false,
        }
    }

    /// C# `TryNativeArrayValue` (ArrayAddressing.cs:1423)。
    fn try_native_array_value(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, TypeKey)> {
        let current = Self::peel_pointer_cast(&Self::deref_owned(expression, definitions));
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &current.kind
            && key.name.as_ref() == "m_Buffer"
            && Self::is_native_array(&key.declaring_type)
            && (key.declaring_type.generic_arguments.len() == 1
                || Self::try_native_element_key(&receiver.ty).is_some())
        {
            let element_key = if key.declaring_type.generic_arguments.len() == 1 {
                key.declaring_type.generic_arguments[0].clone()
            } else {
                Self::try_native_element_key(&receiver.ty)?
            };
            return Some(((**receiver).clone(), element_key));
        }
        if let SemanticExpressionKind::Field {
            receiver: Some(_),
            is_static: false,
            ..
        } = &current.kind
            && let Some(element_key) = Self::try_native_element_key(&current.ty)
        {
            return Some((current.clone(), element_key));
        }
        if let Some(element_key) = Self::try_native_element_key(&current.ty) {
            return Some((Self::copied_storage(expression, definitions), element_key));
        }
        None
    }

    /// C# `TryHeaderBiasedScaled` (ArrayAddressing.cs:1561)。
    /// 返回 `(array, index, elementType)`。
    fn try_header_biased_scaled(
        array_expression: &SemanticExpression,
        index_expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<(SemanticExpression, SemanticExpression, TypeConstraint)> {
        let typed = Self::deref_owned(array_expression, definitions);
        let mut element_type = ManagedArrayType::try_element(&typed.ty)
            .or_else(|| ManagedArrayType::try_element(&array_expression.ty))?;
        element_type = Self::refine_value_element(&element_type, lookup, context);
        let stride = Self::try_element_stride(&element_type, lookup, context)?;
        if stride <= 0 || Self::VECTOR_OFFSET % stride as i64 != 0 {
            return None;
        }
        let (unscaled, byte_extra) =
            Self::try_scaled_byte_offset(index_expression, stride, definitions)?;
        if (byte_extra - Self::VECTOR_OFFSET) % stride as i64 != 0 {
            return None;
        }
        let adjust = (byte_extra - Self::VECTOR_OFFSET) / stride as i64;
        let index = if adjust == 0 {
            unscaled
        } else if adjust > 0 {
            SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(unscaled.clone()),
                    right: Arc::new(Self::constant_index(adjust, &unscaled.evidence)),
                },
                unscaled.ty.clone(),
                unscaled.evidence.clone(),
            )
        } else {
            SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("-"),
                    left: Arc::new(unscaled.clone()),
                    right: Arc::new(Self::constant_index(-adjust, &unscaled.evidence)),
                },
                unscaled.ty.clone(),
                unscaled.evidence.clone(),
            )
        };
        Some((array_expression.clone(), index, element_type))
    }

    /// C# `TryScaledByteOffset` (ArrayAddressing.cs:1617)。返回 `(unscaled, byteExtra)`。
    fn try_scaled_byte_offset(
        expression: &SemanticExpression,
        stride: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, i64)> {
        let current = Self::deref_owned(expression, definitions);
        if let Some(unscaled) = Self::try_peel_scale(&current, stride, definitions) {
            return Some((unscaled, 0));
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "add")
        {
            if let Some(byte_extra) = SemanticConstants::try_int64(right)
                && let Some(unscaled) = Self::try_peel_scale(left, stride, definitions)
            {
                return Some((unscaled, byte_extra));
            }
            if let Some(byte_extra) = SemanticConstants::try_int64(left)
                && let Some(unscaled) = Self::try_peel_scale(right, stride, definitions)
            {
                return Some((unscaled, byte_extra));
            }
        }
        None
    }

    fn is_rectangular_array_typed(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if Self::is_scaled_form(expression) {
            return false;
        }
        if ManagedArrayType::rank_of(&expression.ty) >= 2 {
            return true;
        }
        let current = Self::deref_owned(expression, definitions);
        !Self::is_scaled_form(&current) && ManagedArrayType::rank_of(&current.ty) >= 2
    }

    /// C# `TryRectangularArrayAndScaled` (ArrayAddressing.cs:2874)。
    fn try_rectangular_array_and_scaled(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let current = Self::deref_owned(expression, definitions);
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if Self::is_rectangular_array_typed(left, definitions) {
                    return Some(((**left).clone(), (**right).clone()));
                }
                if Self::is_rectangular_array_typed(right, definitions) {
                    return Some(((**right).clone(), (**left).clone()));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
                if Self::is_rectangular_array_typed(&arguments[0], definitions) {
                    return Some((arguments[0].clone(), arguments[1].clone()));
                }
                if Self::is_rectangular_array_typed(&arguments[1], definitions) {
                    return Some((arguments[1].clone(), arguments[0].clone()));
                }
                None
            }
            _ => None,
        }
    }

    /// C# `TryRectangularLinearIndex` (ArrayAddressing.cs:2921)。
    fn try_rectangular_linear_index(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, SemanticExpression, SemanticExpression)> {
        let mut current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "arm64.bfi"
            && arguments.len() >= 3
            && let Some(low) = SemanticConstants::try_int64(&arguments[0])
            && let Some(lsb) = SemanticConstants::try_int64(&arguments[2])
            && (1..=8).contains(&lsb)
            && low >= 0
            && low < (1i64 << lsb)
            && let Some(array) = Self::try_second_dimension_length(&arguments[1], definitions)
        {
            return Some((
                array,
                Self::constant_index(1i64 << lsb, &current.evidence),
                Self::constant_index(low, &current.evidence),
            ));
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "|" | "or")
        {
            if let Some((array, row, bits)) = Self::try_bounds_length_shift(left, definitions)
                && let Some(or_low) = SemanticConstants::try_int64(right)
                && or_low >= 0
                && or_low < (1i64 << bits)
            {
                return Some((array, row, Self::constant_index(or_low, &current.evidence)));
            }
            if let Some((array, row, bits)) = Self::try_bounds_length_shift(right, definitions)
                && let Some(or_low) = SemanticConstants::try_int64(left)
                && or_low >= 0
                && or_low < (1i64 << bits)
            {
                return Some((array, row, Self::constant_index(or_low, &current.evidence)));
            }
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "arm64.add"
            && arguments.len() == 2
        {
            current = SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(arguments[0].clone()),
                    right: Arc::new(arguments[1].clone()),
                },
                current.ty.clone(),
                current.evidence.clone(),
            );
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "add") {
            return None;
        }
        if let Some((array, row)) =
            Self::try_bounds_length_product(left, definitions).or_else(|| {
                Self::try_bounds_length_shift(left, definitions)
                    .map(|(array, row, _bits)| (array, row))
            })
        {
            return Some((array, row, Self::peel_conversions(right)));
        }
        if let Some((array, row)) =
            Self::try_bounds_length_product(right, definitions).or_else(|| {
                Self::try_bounds_length_shift(right, definitions)
                    .map(|(array, row, _bits)| (array, row))
            })
        {
            return Some((array, row, Self::peel_conversions(left)));
        }
        None
    }

    /// C# `TryBoundsLengthShift` (ArrayAddressing.cs:3006)。返回 `(array, row, bits)`。
    fn try_bounds_length_shift(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, SemanticExpression, i32)> {
        let current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        let SemanticExpressionKind::Binary { left, .. } = &current.kind else {
            return None;
        };
        let amount = Self::shift_amount(&current)?;
        if !(1..=8).contains(&amount) {
            return None;
        }
        let array = Self::try_second_dimension_length(left, definitions)?;
        let bits = amount as i32;
        Some((
            array,
            Self::constant_index(1i64 << bits, &current.evidence),
            bits,
        ))
    }

    fn shift_amount(expression: &SemanticExpression) -> Option<i64> {
        if let SemanticExpressionKind::Binary {
            operator, right, ..
        } = &expression.kind
            && matches!(operator.as_ref(), "<<" | "lsl")
        {
            return SemanticConstants::try_int64(right);
        }
        None
    }

    /// C# `TryBoundsLengthProduct` (ArrayAddressing.cs:3030)。
    fn try_bounds_length_product(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "*" | "mul") {
            return None;
        }
        if let Some(array) = Self::try_second_dimension_length(left, definitions) {
            return Some((array, Self::peel_conversions(right)));
        }
        if let Some(array) = Self::try_second_dimension_length(right, definitions) {
            return Some((array, Self::peel_conversions(left)));
        }
        None
    }

    /// C# `TryCubicLinearIndex` (ArrayAddressing.cs:3063)。
    /// 返回 `(array, first, second, third)`。
    fn try_cubic_linear_index(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(
        SemanticExpression,
        SemanticExpression,
        SemanticExpression,
        SemanticExpression,
    )> {
        let current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        let (left, right) = match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => ((**left).clone(), (**right).clone()),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.add" && arguments.len() == 2 => {
                (arguments[0].clone(), arguments[1].clone())
            }
            _ => return None,
        };
        for (scaled, rest) in [(left.clone(), right.clone()), (right, left)] {
            let product = Self::peel_conversions(&Self::deref_owned(&scaled, definitions));
            let SemanticExpressionKind::Binary {
                operator,
                left: p_left,
                right: p_right,
            } = &product.kind
            else {
                continue;
            };
            if !matches!(operator.as_ref(), "*" | "mul") {
                continue;
            }
            for (length, inner) in [
                ((**p_left).clone(), (**p_right).clone()),
                ((**p_right).clone(), (**p_left).clone()),
            ] {
                if let Some(array) = Self::try_third_dimension_length(&length, definitions)
                    && let Some((lower, first, second)) =
                        Self::try_rectangular_linear_index(&inner, definitions)
                    && Self::same_array(&array, &lower, definitions)
                {
                    return Some((array, first, second, Self::peel_conversions(&rest)));
                }
            }
        }
        None
    }

    /// C# `TryThirdDimensionLength` (ArrayAddressing.cs:3112)。
    fn try_third_dimension_length(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &current.kind
            && display_name.as_ref() == "GetLength"
            && arguments.len() == 1
            && SemanticConstants::try_int64(&arguments[0]) == Some(2)
            && ManagedArrayType::rank_of(&receiver.ty) >= 3
        {
            return Some((**receiver).clone());
        }
        let (bounds, length_offset) = Self::try_constant_offset_load(expression, definitions)?;
        if length_offset != 2 * Self::BOUNDS_STRIDE {
            return None;
        }
        let (array, bounds_offset) = Self::try_constant_offset_load(&bounds, definitions)?;
        if bounds_offset == Self::BOUNDS_OFFSET && ManagedArrayType::rank_of(&array.ty) >= 3 {
            return Some(array);
        }
        None
    }

    /// C# `TrySecondDimensionLength` (ArrayAddressing.cs:3139)。
    fn try_second_dimension_length(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &current.kind
            && display_name.as_ref() == "GetLength"
            && arguments.len() == 1
            && SemanticConstants::try_int64(&arguments[0]) == Some(1)
            && Self::is_rectangular_array_typed(receiver, definitions)
        {
            return Some((**receiver).clone());
        }
        let (bounds, length_offset) = Self::try_constant_offset_load(expression, definitions)?;
        if length_offset != Self::BOUNDS_STRIDE {
            return None;
        }
        let (array, bounds_offset) = Self::try_constant_offset_load(&bounds, definitions)?;
        if bounds_offset != Self::BOUNDS_OFFSET {
            return None;
        }
        if Self::is_rectangular_array_typed(&array, definitions) {
            Some(array)
        } else {
            None
        }
    }

    /// C# `TryConstantOffsetLoad` (ArrayAddressing.cs:3171)。返回 `(receiver, offset)`。
    fn try_constant_offset_load(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, i64)> {
        let current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.") && arguments.len() >= 2 => {
                let offset = SemanticConstants::try_int64(&arguments[1])?;
                Some((arguments[0].clone(), offset))
            }
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if display_name.starts_with("load.") && arguments.len() >= 2 => {
                let offset = SemanticConstants::try_int64(&arguments[1])?;
                Some((arguments[0].clone(), offset))
            }
            _ => None,
        }
    }

    /// C# `SameArray` (ArrayAddressing.cs:3205)。
    fn same_array(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let left = Self::peel_conversions(&Self::deref_owned(left, definitions));
        let right = Self::peel_conversions(&Self::deref_owned(right, definitions));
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
                    is_static: sa,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    is_static: sb,
                    ..
                },
            ) => ka == kb && sa == sb,
            _ => left == right,
        }
    }

    /// C# `TryNormalizeInteriorCursor` (ArrayAddressing.cs:3591)。
    /// 返回 `(normalized, effectiveOffset)`。
    pub fn try_normalize_interior_cursor(
        address: &SemanticExpression,
        offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<(SemanticExpression, i64)> {
        let (array_in, cursor, scale) = Self::try_array_and_index(address, definitions)?;
        if scale > 1 {
            return None;
        }
        let (origin, index) = Self::try_cursor_origin(&cursor, definitions, cursors)?;
        let array = Self::peel_array_root(&array_in, definitions);
        let effective = origin + offset;
        if effective < Self::VECTOR_OFFSET {
            return None;
        }
        if Self::is_zero_index(&index) {
            return Some((array, effective));
        }
        let derefed_array = Self::deref_owned(&array, definitions);
        let mut element = ManagedArrayType::try_element(&derefed_array.ty)
            .or_else(|| ManagedArrayType::try_element(&array.ty))?;
        element = Self::refine_value_element(&element, lookup, context);
        let mut measured: i32 = Self::try_element_stride(&element, lookup, context).unwrap_or(0);
        let cursor_stride: i64 = match &cursor.kind {
            SemanticExpressionKind::Local { id, .. } => cursors
                .and_then(|table| table.get(id))
                .map_or(0, |found| found.stride),
            _ => 0,
        };
        if measured <= 0 || (measured == 8 && cursor_stride > 8) {
            measured = cursor_stride as i32;
        }
        if measured <= 0 {
            return None;
        }
        if cursor_stride > 0 && cursor_stride != measured as i64 {
            if !Self::is_padded_stride(measured, cursor_stride) {
                return None;
            }
            measured = cursor_stride as i32;
        }
        let remainder = (origin - Self::VECTOR_OFFSET).rem_euclid(measured as i64);
        if remainder < 0 {
            return None;
        }
        let start = (origin - Self::VECTOR_OFFSET) / measured as i64;
        let logical = if matches!(index.kind, SemanticExpressionKind::Local { .. }) {
            Self::shift_index(index.clone(), start)
        } else if matches!(cursor.kind, SemanticExpressionKind::Local { .. }) {
            Self::byte_index(&cursor, measured)
        } else {
            Self::shift_index(index.clone(), start)
        };
        let from_element = remainder + offset;
        let mut field = from_element;
        let mut logical = logical;
        if from_element < 0 && (-from_element) >= measured as i64 {
            let mut extra = from_element / measured as i64;
            field = from_element - extra * measured as i64;
            if field < 0 {
                extra -= 1;
                field += measured as i64;
            }
            logical = Self::shift_index(logical, extra);
        }
        if field < 0 {
            return None;
        }
        let normalized = if Self::is_zero_index(&logical) {
            array.clone()
        } else {
            let scaled = SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("*"),
                    left: Arc::new(logical.clone()),
                    right: Arc::new(Self::constant_index(measured as i64, &logical.evidence)),
                },
                logical.ty.clone(),
                logical.evidence.clone(),
            );
            SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(array.clone()),
                    right: Arc::new(scaled),
                },
                array.ty.clone(),
                address.evidence.clone(),
            )
        };
        let effective_offset = Self::VECTOR_OFFSET + field;
        (effective_offset >= 0).then_some((normalized, effective_offset))
    }

    /// C# `ByteIndex` (ArrayAddressing.cs:3718)。
    fn byte_index(cursor: &SemanticExpression, stride: i32) -> SemanticExpression {
        let inner = SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("-"),
                left: Arc::new(cursor.clone()),
                right: Arc::new(Self::constant_index(Self::VECTOR_OFFSET, &cursor.evidence)),
            },
            cursor.ty.clone(),
            cursor.evidence.clone(),
        );
        SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("/"),
                left: Arc::new(inner),
                right: Arc::new(Self::constant_index(stride as i64, &cursor.evidence)),
            },
            Self::int_type(32, Signedness::Signed, &cursor.evidence),
            cursor.evidence.clone(),
        )
    }

    /// C# `TryCursorOrigin` (ArrayAddressing.cs:3751)。返回 `(origin, index)`。
    fn try_cursor_origin(
        cursor: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<(i64, SemanticExpression)> {
        if let Some(origin) = SemanticConstants::try_int64(cursor) {
            return Some((origin, Self::zero_index(&cursor.evidence)));
        }
        let peeled = Self::deref_owned(cursor, definitions);
        if let Some(origin) = SemanticConstants::try_int64(&peeled) {
            return Some((origin, Self::zero_index(&cursor.evidence)));
        }
        if let SemanticExpressionKind::Local { id, .. } = &cursor.kind
            && let Some(found) = cursors.and_then(|table| table.get(id))
            && (found.stride >= 8
                || (found.index_id.is_some() && matches!(found.stride, 1 | 2 | 4)))
            && found.origin >= Self::VECTOR_OFFSET
            && (found.array.is_none() || found.index_id.is_some())
        {
            let index = match found.index_id {
                Some(index_id) => SemanticExpression::local(
                    index_id,
                    Some(Arc::from("i")),
                    Self::int_type(32, Signedness::Signed, &cursor.evidence),
                    cursor.evidence.clone(),
                ),
                None => {
                    let inner = SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("-"),
                            left: Arc::new(cursor.clone()),
                            right: Arc::new(Self::constant_index(found.origin, &cursor.evidence)),
                        },
                        cursor.ty.clone(),
                        cursor.evidence.clone(),
                    );
                    SemanticExpression::new(
                        SemanticExpressionKind::Binary {
                            operator: Arc::from("/"),
                            left: Arc::new(inner),
                            right: Arc::new(Self::constant_index(found.stride, &cursor.evidence)),
                        },
                        Self::int_type(32, Signedness::Signed, &cursor.evidence),
                        cursor.evidence.clone(),
                    )
                }
            };
            return Some((found.origin, index));
        }
        None
    }

    /// C# `TryPeelInteriorAddressLoad` (ArrayAddressing.cs:4360)。
    fn try_peel_interior_address_load(
        expression: &SemanticExpression,
        offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<SemanticExpression> {
        let current = Self::peel_conversions(&Self::deref_owned(expression, definitions));
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        if arguments.len() >= 2
            && let Some(extra) = SemanticConstants::try_int64(&arguments[1])
            && extra != 0
        {
            return None;
        }
        let address = Self::peel_conversions(&Self::deref_owned(&arguments[0], definitions));
        if Self::is_interior_array_address(&address, offset, definitions, lookup, context, cursors)
        {
            Some(address)
        } else {
            None
        }
    }

    /// C# `IsInteriorArrayAddress` (ArrayAddressing.cs:4404)。
    fn is_interior_array_address(
        address: &SemanticExpression,
        store_offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> bool {
        let Some((array, cursor, scale)) = Self::try_array_and_index(address, definitions) else {
            return false;
        };
        if scale > 1 {
            return false;
        }
        let Some((origin, _)) = Self::try_cursor_origin(&cursor, definitions, cursors) else {
            return false;
        };
        let derefed_array = Self::deref_owned(&array, definitions);
        let mut element = match ManagedArrayType::try_element(&derefed_array.ty)
            .or_else(|| ManagedArrayType::try_element(&array.ty))
        {
            Some(element) => element,
            None => return false,
        };
        element = Self::refine_value_element(&element, lookup, context);
        let mut measured: i32 = Self::try_element_stride(&element, lookup, context).unwrap_or(0);
        let cursor_stride: i64 = match &cursor.kind {
            SemanticExpressionKind::Local { id, .. } => cursors
                .and_then(|table| table.get(id))
                .map_or(0, |found| found.stride),
            _ => 0,
        };
        if measured <= 0 || (measured == 8 && cursor_stride > 8) {
            measured = cursor_stride as i32;
        }
        if measured <= 8 {
            return false;
        }
        let mut remainder = origin - Self::VECTOR_OFFSET;
        if remainder < 0 {
            return false;
        }
        remainder %= measured as i64;
        remainder != 0 && remainder + store_offset >= 0
    }

    /// C# `TryPeelPointerLane` (ArrayAddressing.cs:4462)。
    fn try_peel_pointer_lane(
        expression: &SemanticExpression,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part"
            || arguments.len() < 2
            || SemanticConstants::try_int64(&arguments[1]) != Some(0)
        {
            return None;
        }
        let receiver = &arguments[0];
        let typed_owned;
        let typed = match definitions {
            Some(defs) => {
                typed_owned = Self::deref_owned(receiver, defs);
                &typed_owned
            }
            None => receiver,
        };
        if !ManagedArrayType::is_array(&receiver.ty) && !ManagedArrayType::is_array(&typed.ty) {
            return None;
        }
        Some(receiver.clone())
    }

    /// C# `IsMidElementCursor` (ArrayAddressing.cs:4493)。
    fn is_mid_element_cursor(
        address: &SemanticExpression,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> bool {
        let SemanticExpressionKind::Local { id, .. } = &address.kind else {
            return false;
        };
        cursors
            .and_then(|table| table.get(id))
            .is_some_and(|cursor| {
                cursor.stride > 0
                    && cursor.origin >= Self::VECTOR_OFFSET
                    && (cursor.origin - Self::VECTOR_OFFSET) % cursor.stride != 0
            })
    }

    /// C# `TryFullPointerCursor` (ArrayAddressing.cs:4503)。
    /// 返回 `(array, origin, stride, index)`。
    fn try_full_pointer_cursor(
        address: &SemanticExpression,
        cursors: Option<&HashMap<i32, ArrayByteCursor>>,
    ) -> Option<(SemanticExpression, i64, i64, SemanticExpression)> {
        let SemanticExpressionKind::Local { id, .. } = &address.kind else {
            return None;
        };
        let cursor = cursors?.get(id)?;
        let array = cursor.array.clone()?;
        let index_id = cursor.index_id?;
        if cursor.origin < Self::VECTOR_OFFSET || cursor.stride <= 8 {
            return None;
        }
        let index = SemanticExpression::local(
            index_id,
            Some(Arc::from("i")),
            Self::int_type(32, Signedness::Signed, &address.evidence),
            address.evidence.clone(),
        );
        Some((array, cursor.origin, cursor.stride, index))
    }

    /// C# `TryArrayBaseOrigin` (ArrayAddressing.cs:4542)。返回 `(origin, array)`。
    fn try_array_base_origin(value: &SemanticExpression) -> Option<(i64, SemanticExpression)> {
        let (mut basis, origin) = Self::try_peel_constant_offset(value)?;
        if origin < 0 {
            return None;
        }
        if let Some(peeled) = Self::try_peel_pointer_lane(&basis, None) {
            basis = peeled;
        }
        if !ManagedArrayType::is_array(&basis.ty) {
            return None;
        }
        Some((origin, basis))
    }

    /// C# `CollectByteCursors` (ArrayAddressing.cs:3254)。
    pub fn collect_byte_cursors(method: &SemanticMethod) -> HashMap<i32, ArrayByteCursor> {
        let assigns = Self::collect_assigns(method);
        let mut cursors: HashMap<i32, ArrayByteCursor> = HashMap::new();
        let mut symbolic: HashMap<i32, (i64, i64, i64, i32)> = HashMap::new();
        for (id, values) in &assigns {
            if let Some(cursor) = Self::try_cursor_from_assignments(*id, values, &assigns) {
                cursors.insert(*id, cursor);
            } else if let Some(info) =
                Self::try_symbolic_cursor_from_assignments(*id, values, &assigns)
            {
                symbolic.insert(*id, info);
            }
        }
        Self::pair_lockstep_indices(method, &mut cursors);
        Self::pair_symbolic_lockstep_cursors(method, &assigns, &symbolic, &mut cursors);
        cursors
    }

    fn collect_assigns(method: &SemanticMethod) -> HashMap<i32, Vec<SemanticExpression>> {
        let mut assigns: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            assigns.entry(*id).or_default().push((**value).clone());
        }
        assigns
    }

    /// C# `AddOuterCursors` (ArrayAddressing.cs:3296)。
    pub fn add_outer_cursors(
        cursors: &mut HashMap<i32, ArrayByteCursor>,
        outer: Option<&HashMap<i32, ArrayByteCursor>>,
    ) {
        let Some(outer) = outer else {
            return;
        };
        for (id, cursor) in outer {
            cursors.entry(*id).or_insert_with(|| cursor.clone());
        }
    }

    /// C# `AddUniformAddresses` (ArrayAddressing.cs:3477)。
    pub fn add_uniform_addresses(
        method: &SemanticMethod,
        definitions: &mut IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        let assigns = Self::collect_assigns(method);
        for (id, values) in &assigns {
            if definitions.contains_key(id) {
                continue;
            }
            if let Some(address) = Self::try_uniform_add(values) {
                definitions.insert(*id, Arc::new(address));
            }
        }
    }

    fn try_uniform_add(values: &[SemanticExpression]) -> Option<SemanticExpression> {
        let first = values.first()?;
        let (left, right) = Self::try_split_add(first)?;
        for value in &values[1..] {
            let matches_ordered = Self::try_split_add(value).is_some_and(|(ol, or_)| {
                Self::same_address_operand(&left, &ol) && Self::same_address_operand(&right, &or_)
            });
            if !matches_ordered {
                let swapped = Self::try_split_add(value).is_some_and(|(ol, or_)| {
                    Self::same_address_operand(&left, &or_)
                        && Self::same_address_operand(&right, &ol)
                });
                if !swapped {
                    return None;
                }
            }
        }
        Some(first.clone())
    }

    fn pair_lockstep_indices(method: &SemanticMethod, cursors: &mut HashMap<i32, ArrayByteCursor>) {
        let mut assigned_blocks: HashMap<i32, HashSet<i32>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                assigned_blocks.entry(*id).or_default().insert(block.id);
            }
        }
        let counters: Vec<i32> = cursors
            .iter()
            .filter(|(_, cursor)| cursor.origin == 0 && cursor.stride == 1)
            .map(|(id, _)| *id)
            .collect();
        let ids: Vec<i32> = cursors.keys().copied().collect();
        for id in ids {
            let cursor = cursors[&id].clone();
            let scalar_element = matches!(cursor.stride, 1 | 2 | 4)
                && cursor.origin >= Self::VECTOR_OFFSET
                && (cursor.origin - Self::VECTOR_OFFSET) % cursor.stride == 0;
            if cursor.stride <= 8 && !scalar_element {
                continue;
            }
            let straight = Self::straight_after_advance(method, id);
            let partners: Vec<i32> = counters
                .iter()
                .copied()
                .filter(|counter| {
                    Self::shares_assigned_blocks(&assigned_blocks, id, *counter)
                        || assigned_blocks
                            .get(counter)
                            .is_some_and(|stepped| stepped.iter().any(|b| straight.contains(b)))
                })
                .collect();
            if partners.len() == 1 && Self::steps_in_order(method, id, partners[0], &straight) {
                let entry = cursors.get_mut(&id).unwrap();
                entry.index_id = Some(partners[0]);
            }
        }
    }

    fn steps_in_order(
        method: &SemanticMethod,
        cursor_id: i32,
        counter_id: i32,
        straight: &HashSet<i32>,
    ) -> bool {
        for block in &method.blocks {
            let mut advance: i32 = -1;
            let mut step: i32 = -1;
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if Self::try_added_constant(value, cursor_id).is_some() {
                    advance = index as i32;
                }
                if *id == counter_id && Self::try_added_constant(value, counter_id).is_some() {
                    step = index as i32;
                }
            }
            if step < 0 {
                continue;
            }
            if advance < 0 {
                if !straight.contains(&block.id) {
                    return false;
                }
                continue;
            }
            for index in (step + 1)..advance {
                if SemanticExpressionWalk::all_statement(&block.statements[index as usize])
                    .iter()
                    .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == cursor_id))
                {
                    return false;
                }
            }
        }
        true
    }

    fn straight_after_advance(method: &SemanticMethod, cursor_id: i32) -> HashSet<i32> {
        let by_id: HashMap<i32, &khymics_core::ir::SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut reached: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            let advances = block.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { value, .. } if Self::try_added_constant(value, cursor_id).is_some())
            });
            if !advances {
                continue;
            }
            let mut current = block;
            for _hops in 0..8 {
                if !reached.insert(current.id) {
                    break;
                }
                let has_branch = current.statements.iter().any(|statement| {
                    matches!(
                        statement.kind,
                        SemanticStatementKind::ConditionalBranch { .. }
                            | SemanticStatementKind::IndirectBranch { .. }
                    )
                });
                let SemanticStatementKind::Branch { target_block } = &current
                    .statements
                    .last()
                    .map(|statement| &statement.kind)
                    .unwrap_or(&SemanticStatementKind::MemoryFence {
                        kind: khymics_core::ir::MemoryFenceKind::Full,
                    })
                else {
                    break;
                };
                if has_branch {
                    break;
                }
                let Some(following) = by_id.get(target_block) else {
                    break;
                };
                current = following;
            }
        }
        reached
    }

    fn shares_assigned_blocks(
        assigned_blocks: &HashMap<i32, HashSet<i32>>,
        left: i32,
        right: i32,
    ) -> bool {
        let (Some(first), Some(second)) = (assigned_blocks.get(&left), assigned_blocks.get(&right))
        else {
            return false;
        };
        first.len() >= 2 && second.len() >= 2 && first.iter().any(|block| second.contains(block))
    }

    /// C# `TryCursorFromAssignments` (ArrayAddressing.cs:3809)。
    fn try_cursor_from_assignments(
        id: i32,
        values: &[SemanticExpression],
        assigns: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> Option<ArrayByteCursor> {
        let mut origin: Option<i64> = None;
        let mut stride: Option<i64> = None;
        let mut array: Option<SemanticExpression> = None;
        let mut index_id: Option<i32> = None;
        for value in values {
            if let Some((header, scale, scaled_index)) =
                Self::try_index_scaled_origin(value, assigns)
            {
                if origin.is_some_and(|seen| seen != header)
                    || stride.is_some_and(|seen| seen != scale)
                    || index_id.is_some_and(|seen| seen != scaled_index)
                {
                    return None;
                }
                origin = Some(header);
                stride = Some(scale);
                index_id = Some(scaled_index);
                continue;
            }
            if let Some(constant) = SemanticConstants::try_int64(value) {
                if origin.is_some_and(|seen| seen != constant) {
                    return None;
                }
                origin = Some(constant);
                continue;
            }
            if let Some((constant, basis)) = Self::try_array_base_origin(value)
                && !matches!(&basis.kind, SemanticExpressionKind::Local { id: self_id, .. } if *self_id == id)
            {
                if origin.is_some_and(|seen| seen != constant) {
                    return None;
                }
                origin = Some(constant);
                if array.is_none() {
                    array = Some(basis);
                }
                continue;
            }
            let step = Self::try_step(value, id, assigns)?;
            if step == 0 {
                return None;
            }
            let width = step.abs();
            if stride.is_some_and(|existing| existing != width) {
                return None;
            }
            stride = Some(width);
        }
        Some(ArrayByteCursor {
            origin: origin?,
            stride: stride?,
            index_id,
            array,
        })
    }

    /// C# `TryStep` (ArrayAddressing.cs:3886)。
    fn try_step(
        value: &SemanticExpression,
        cursor_id: i32,
        assigns: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> Option<i64> {
        if let Some(step) = Self::try_added_constant(value, cursor_id) {
            return Some(step);
        }
        let SemanticExpressionKind::Local { id, .. } = &value.kind else {
            return None;
        };
        let values = assigns.get(id)?;
        if values.is_empty() {
            return None;
        }
        let mut found: Option<i64> = None;
        for assigned in values {
            let width = Self::try_added_constant(assigned, cursor_id)?;
            if found.is_some_and(|seen| seen != width) {
                return None;
            }
            found = Some(width);
        }
        found.filter(|step| *step != 0)
    }

    /// C# `TryIndexScaledOrigin` (ArrayAddressing.cs:3931)。
    fn try_index_scaled_origin(
        value: &SemanticExpression,
        assigns: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> Option<(i64, i64, i32)> {
        let (rest, origin) = Self::try_peel_constant_offset(value)?;
        if origin != Self::VECTOR_OFFSET {
            return None;
        }
        let (index_id, stride) = Self::try_shifted_index_assigns(&rest, assigns)?;
        Some((origin, stride, index_id))
    }

    /// C# `TryShiftedIndex` (ArrayAddressing.cs:3946)：下标是已登记的 `i << k` / `i * S` 局部时。
    fn try_shifted_index_assigns(
        expression: &SemanticExpression,
        assigns: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        if let Some(found) = Self::try_shifted_index_form(expression) {
            return Some(found);
        }
        let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
            return None;
        };
        let values = assigns.get(id)?;
        if values.is_empty() {
            return None;
        }
        let (index_id, stride) = Self::try_shifted_index_form(&values[0])?;
        for value in &values[1..] {
            let (other_id, other_stride) = Self::try_shifted_index_form(value)?;
            if other_id != index_id || other_stride != stride {
                return None;
            }
        }
        Some((index_id, stride))
    }

    /// C# `TrySymbolicCursorFromAssignments` (ArrayAddressing.cs:3991)。
    /// 返回 `(origin, stride, signedStep, baseIndexId)`。
    fn try_symbolic_cursor_from_assignments(
        id: i32,
        values: &[SemanticExpression],
        assigns: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> Option<(i64, i64, i64, i32)> {
        let mut found_origin: Option<i64> = None;
        let mut found_scale: Option<i64> = None;
        let mut found_step: Option<i64> = None;
        let mut found_base: Option<i32> = None;
        for value in values {
            let symbolic = Self::try_peel_constant_offset(value)
                .filter(|(_, constant_origin)| *constant_origin >= Self::VECTOR_OFFSET)
                .and_then(|(rest, constant_origin)| {
                    Self::try_shifted_index_assigns(&rest, assigns)
                        .filter(|(scaled_id, _)| *scaled_id != id)
                        .map(|(scaled_id, scale)| (constant_origin, scale, scaled_id))
                });
            if let Some((constant_origin, scale, scaled_id)) = symbolic {
                if found_origin.is_some_and(|seen| seen != constant_origin)
                    || found_scale.is_some_and(|seen| seen != scale)
                    || found_base.is_some_and(|seen| seen != scaled_id)
                {
                    return None;
                }
                found_origin = Some(constant_origin);
                found_scale = Some(scale);
                found_base = Some(scaled_id);
                continue;
            }
            let step = Self::try_step(value, id, assigns)?;
            if step == 0 {
                return None;
            }
            if found_step.is_some_and(|seen| seen != step) {
                return None;
            }
            found_step = Some(step);
        }
        let start = found_origin?;
        let element_stride = found_scale?;
        let step_value = found_step?;
        let base_id = found_base?;
        if step_value.abs() != element_stride {
            return None;
        }
        Some((start, element_stride, step_value, base_id))
    }

    /// C# `PairSymbolicLockstepCursors` (ArrayAddressing.cs:4061) + 内嵌 `TryAffineBase` (:4195)。
    fn pair_symbolic_lockstep_cursors(
        method: &SemanticMethod,
        assigns: &HashMap<i32, Vec<SemanticExpression>>,
        symbolic: &HashMap<i32, (i64, i64, i64, i32)>,
        cursors: &mut HashMap<i32, ArrayByteCursor>,
    ) {
        if symbolic.is_empty() {
            return;
        }
        let mut assigned_blocks: HashMap<i32, HashSet<i32>> = HashMap::new();
        let mut block_values: HashMap<(i32, i32), Vec<SemanticExpression>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                assigned_blocks.entry(*id).or_default().insert(block.id);
                block_values
                    .entry((*id, block.id))
                    .or_default()
                    .push((**value).clone());
            }
        }
        let mut affine_counters: Vec<(i32, i32, i64, i64)> = Vec::new();
        for (counter_id, values) in assigns {
            if symbolic.contains_key(counter_id) || values.len() < 2 {
                continue;
            }
            let mut step_found: Option<i64> = None;
            let mut base_found: Option<i32> = None;
            let mut delta_found: Option<i64> = None;
            let mut valid = true;
            for value in values {
                if let Some(c_step) = Self::try_step(value, *counter_id, assigns)
                    && c_step.abs() == 1
                {
                    if step_found.is_some_and(|seen| seen != c_step) {
                        valid = false;
                        break;
                    }
                    step_found = Some(c_step);
                    continue;
                }
                if let Some((b_id, delta)) = Self::try_affine_base(value)
                    && b_id != *counter_id
                {
                    if base_found.is_some_and(|seen_base| seen_base != b_id)
                        || delta_found != Some(delta)
                    {
                        valid = false;
                        break;
                    }
                    base_found = Some(b_id);
                    delta_found = Some(delta);
                    continue;
                }
                valid = false;
                break;
            }
            if valid
                && let (Some(step), Some(base), Some(delta)) = (step_found, base_found, delta_found)
            {
                affine_counters.push((*counter_id, base, delta, step));
            }
        }
        for (cursor_id, info) in symbolic {
            if cursors.contains_key(cursor_id) {
                continue;
            }
            let Some(cursor_blocks) = assigned_blocks.get(cursor_id) else {
                continue;
            };
            let straight = Self::straight_after_advance(method, *cursor_id);
            let step_sign = info.2.signum();
            let mut matches_found: Vec<(i32, i64)> = Vec::new();
            for (counter_id, base_id, delta, counter_step) in &affine_counters {
                if *base_id != info.3
                    || counter_step.signum() != step_sign
                    || !(Self::shares_assigned_blocks(&assigned_blocks, *cursor_id, *counter_id)
                        || assigned_blocks
                            .get(counter_id)
                            .is_some_and(|counter_blocks| {
                                counter_blocks.iter().any(|b| straight.contains(b))
                            }))
                    || !Self::steps_in_order(method, *cursor_id, *counter_id, &straight)
                {
                    continue;
                }
                let shared_init_block = cursor_blocks.iter().any(|block_id| {
                    block_values
                        .get(&(*cursor_id, *block_id))
                        .is_some_and(|c_vals| {
                            c_vals.iter().any(|v| {
                                Self::try_peel_constant_offset(v).is_some_and(|(_, o)| o == info.0)
                            })
                        })
                        && block_values
                            .get(&(*counter_id, *block_id))
                            .is_some_and(|j_vals| {
                                j_vals.iter().any(|v| {
                                    Self::try_affine_base(v)
                                        .is_some_and(|(b, d)| b == *base_id && d == *delta)
                                })
                            })
                });
                if !shared_init_block {
                    continue;
                }
                let effective_origin = info.0 - delta * info.1;
                if effective_origin >= Self::VECTOR_OFFSET {
                    matches_found.push((*counter_id, effective_origin));
                }
            }
            if matches_found.len() == 1 {
                cursors.insert(
                    *cursor_id,
                    ArrayByteCursor {
                        origin: matches_found[0].1,
                        stride: info.1,
                        index_id: Some(matches_found[0].0),
                        array: None,
                    },
                );
            }
        }
    }

    fn try_affine_base(expression: &SemanticExpression) -> Option<(i32, i64)> {
        let peeled = Self::peel_conversions(expression);
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind {
            return Some((*id, 0));
        }
        let (rest, delta) = Self::try_peel_constant_offset(&peeled)?;
        let rest = Self::peel_conversions(&rest);
        if let SemanticExpressionKind::Local { id, .. } = &rest.kind {
            return Some((*id, delta));
        }
        None
    }

    /// C# `TryShiftedIndexForm` (ArrayAddressing.cs:4218)。返回 `(indexId, stride)`。
    fn try_shifted_index_form(expression: &SemanticExpression) -> Option<(i32, i64)> {
        let expression = Self::peel_conversions(expression);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "arm64.sbfiz" | "arm64.ubfiz")
            && arguments.len() == 3
            && let SemanticExpressionKind::Local { id, .. } =
                &Self::peel_conversions(&arguments[0]).kind
            && let Some(bf_shift) = SemanticConstants::try_int64(&arguments[1])
            && (1..=4).contains(&bf_shift)
            && SemanticConstants::try_int64(&arguments[2]).is_some_and(|bf_bits| bf_bits >= 32)
        {
            let stride = 1i64 << bf_shift;
            return (stride >= 2).then_some((*id, stride));
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "<<" | "lsl")
            && let SemanticExpressionKind::Local { id, .. } = &Self::peel_conversions(left).kind
            && let Some(bits) = SemanticConstants::try_int64(right)
            && (1..=4).contains(&bits)
        {
            let stride = 1i64 << bits;
            return (stride >= 2).then_some((*id, stride));
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "*" | "mul") {
            return None;
        }
        if let SemanticExpressionKind::Local { id, .. } = &Self::peel_conversions(left).kind
            && let Some(stride) = SemanticConstants::try_int64(right)
            && stride >= 2
        {
            return Some((*id, stride));
        }
        if let SemanticExpressionKind::Local { id, .. } = &Self::peel_conversions(right).kind
            && let Some(stride) = SemanticConstants::try_int64(left)
            && stride >= 2
        {
            return Some((*id, stride));
        }
        None
    }

    /// C# `TryAddedConstant` (ArrayAddressing.cs:4277)。
    fn try_added_constant(value: &SemanticExpression, cursor_id: i32) -> Option<i64> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        {
            if matches!(operator.as_ref(), "+" | "add") {
                if matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == cursor_id)
                    && let Some(step) = SemanticConstants::try_int64(right)
                    && step != 0
                {
                    return Some(step);
                }
                if matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if *id == cursor_id)
                    && let Some(step) = SemanticConstants::try_int64(left)
                    && step != 0
                {
                    return Some(step);
                }
            }
            if matches!(operator.as_ref(), "-" | "sub")
                && matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == cursor_id)
                && let Some(step) = SemanticConstants::try_int64(right)
                && step != 0
            {
                return Some(-step);
            }
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | Self::STORE_WRITEBACK | Self::ADDRESS_WRITEBACK
            )
            && arguments.len() >= 2
        {
            if matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == cursor_id)
                && let Some(step) = SemanticConstants::try_int64(&arguments[1])
                && step != 0
            {
                return Some(step);
            }
            if matches!(&arguments[1].kind, SemanticExpressionKind::Local { id, .. } if *id == cursor_id)
                && let Some(step) = SemanticConstants::try_int64(&arguments[0])
                && step != 0
            {
                return Some(step);
            }
        }
        None
    }
}

/// C# `ArrayByteCursor` (ArrayAddressing.cs:20)：il2cpp 数组元素地址（字节游标）。
///
/// NOTE(port): `runtime_structure_queries.rs` 另有一颗同名结构体（字段
/// `index_id/stride/origin/array: Option<Arc<…>>`），F7 的
/// `unknown_load_folding`/`unknown_store_folding` 按那颗 + `IndexMap` 调用本文件的
/// `collect_byte_cursors`/`try_slot`。两颗结构体的字段同名同序意图一致（仅 `array`
/// 的 Arc 包装不同）；最终统一（删一颗、下字段 Arc 化）留待 lead 接线时一次完成，
/// 本文件不擅自改 landed 的 `is_collected_cursor` 签名（`HashMap`）。
#[derive(Clone, Debug)]
pub struct ArrayByteCursor {
    pub origin: i64,
    pub stride: i64,
    pub index_id: Option<i32>,
    pub array: Option<SemanticExpression>,
}
