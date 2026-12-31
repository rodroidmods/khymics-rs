//! Port of `Khymics.Decompiler/Semantics/FrameVariableRecovery.ZeroFills.cs` (193 lines).
//!
//! 本 partial 的成员全部挂在 `FrameVariableRecovery` 上（C# 为同一 `partial class`）：
//! `TryFrameZeroFill`、`FieldsCovering`、`ZeroFillFieldBytes`、`SlotsTilingZeroFill`、
//! `ZeroFillAccessRanges`、`IsFieldAlignedZeroFill`，以及 main file 的 `SizesAgree`
//! (:3097)。主 `Apply` 管线见 `frame_variable_recovery.rs`，清零 helpers 由
//! `rewrite_zero_fill` / 槽判定调用。
//!
//! NOTE(port): `MethodInfoCallFolding.WithoutCompilerHiddenMethodInfo` 在 Rust 侧为
//! 恒等桩（`method_info_call_folding.rs` body deferred），这里按其当前语义调用同一
//! 名称；F3 落地后自动生效。

use khymics_core::ir::{
    SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::frame_variable_recovery::{FrameAddressResolver, FrameVariableRecovery, Slot};
use super::method_info_call_folding::MethodInfoCallFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;

impl FrameVariableRecovery {
    /// C# `TryFrameZeroFill` (FrameVariableRecovery.ZeroFills.cs:13)：
    /// 帧上一次常数体积的清零（`memset(帧地址, 0, n)`）。返回 `(start, size, evidence)`。
    pub(crate) fn try_frame_zero_fill(
        statement: &SemanticStatement,
        resolver: &FrameAddressResolver,
    ) -> Option<(i64, i64, khymics_core::evidence::EvidenceSet)> {
        let fill = match &statement.kind {
            SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Assign { value, .. } => {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                else {
                    return None;
                };
                if !matches!(name.as_ref(), "call.memset" | "memset") {
                    return None;
                }
                (name.clone(), arguments.clone(), value.evidence.clone())
            }
            _ => return None,
        };
        let arguments =
            MethodInfoCallFolding::without_compiler_hidden_method_info_list(fill.1.clone());
        if arguments.len() < 3 {
            return None;
        }
        let zero = SemanticConstants::try_int64(&arguments[1])?;
        if zero != 0 {
            return None;
        }
        let size = SemanticConstants::try_int64(&arguments[2])?;
        if size <= 0 {
            return None;
        }
        let start = resolver.try_offset(&arguments[0])?;
        Some((start, size, fill.2))
    }

    /// C# `FieldsCovering` (ZeroFills.cs:49)：值类型里 `[from, to)` 这段由哪些字段组成。
    /// 返回 `(offset, type, size)` 列表；不是一串完整字段时为 None。
    pub(crate) fn fields_covering(
        ty: &TypeKey,
        from: i64,
        to: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> Option<Vec<(i64, TypeConstraint, i32)>> {
        Self::fields_covering_depth(ty, from, to, lookup, context, 0)
    }

    fn fields_covering_depth(
        ty: &TypeKey,
        from: i64,
        to: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        depth: i32,
    ) -> Option<Vec<(i64, TypeConstraint, i32)>> {
        if depth > 8 {
            return None;
        }
        let fields = lookup.complete_unboxed_instance_fields(ty, context)?;
        if fields.is_empty() {
            return None;
        }
        let mut sized: Vec<(i64, i64, TypeConstraint, i32)> = Vec::with_capacity(fields.len());
        for (offset, field) in &fields {
            let size = Self::zero_fill_field_bytes(&field.ty, lookup, context)?;
            sized.push((*offset, offset + size as i64, field.ty.clone(), size));
        }
        // [StructLayout(LayoutKind.Explicit)] 联合体字段重叠：不能逐字段拆写。
        for (index, a) in sized.iter().enumerate() {
            if a.1 <= from || a.0 >= to {
                continue;
            }
            for (other_index, b) in sized.iter().enumerate() {
                if index == other_index {
                    continue;
                }
                if a.0 < b.1 && b.0 < a.1 {
                    return None;
                }
            }
        }
        let mut result: Vec<(i64, TypeConstraint, i32)> = Vec::new();
        for (offset, end, field_type, size) in &sized {
            if *end <= from || *offset >= to {
                continue;
            }
            if *offset >= from && *end <= to {
                result.push((*offset, field_type.clone(), *size));
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: inner, .. } = field_type
                && lookup.is_value_type(inner, context) == Some(true)
                && let Some(nested) = Self::fields_covering_depth(
                    inner,
                    (from - offset).max(0),
                    (to - offset).min(*size as i64),
                    lookup,
                    context,
                    depth + 1,
                )
            {
                for (nested_offset, nested_type, nested_size) in nested {
                    result.push((nested_offset + offset, nested_type, nested_size));
                }
                continue;
            }
            return None;
        }
        if result.is_empty() {
            None
        } else {
            Some(result)
        }
    }

    /// C# `ZeroFillFieldBytes` (ZeroFills.cs:125)。
    pub(crate) fn zero_fill_field_bytes(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
                _ => None,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => {
                lookup.unboxed_instance_size(key, context)
            }
            _ => None,
        }
    }

    /// C# `SlotsTilingZeroFill` (ZeroFills.cs:146)：清零区间由若干颗整槽铺成时给出它们。
    pub(crate) fn slots_tiling_zero_fill(
        slots: &[Slot],
        start: i64,
        size: i64,
        accesses: &[(i64, i64)],
    ) -> Option<Vec<Slot>> {
        let end = start + size;
        let touched: Vec<Slot> = slots
            .iter()
            .filter(|slot| slot.start < end && start < slot.end())
            .cloned()
            .collect();
        if touched.is_empty()
            || touched
                .iter()
                .any(|slot| slot.versioned || slot.start < start || slot.end() > end)
            || accesses.iter().any(|access| {
                access.0 < end
                    && start < access.1
                    && !touched
                        .iter()
                        .any(|slot| slot.start <= access.0 && access.1 <= slot.end())
            })
        {
            return None;
        }
        Some(touched)
    }

    /// C# `ZeroFillAccessRanges` (ZeroFills.cs:162)：方法里每一次能定位到帧上的读写。
    pub(crate) fn zero_fill_access_ranges(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
    ) -> Vec<(i64, i64)> {
        let mut ranges = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && let Some((stored, values, _)) = Self::try_store_access_full(statement, resolver)
                && !values.is_empty()
            {
                let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind
                else {
                    unreachable!()
                };
                let width = if *access_width > 0 {
                    *access_width as i64
                } else {
                    values
                        .iter()
                        .map(|value| Self::stored_width(statement, value))
                        .sum::<i64>()
                };
                ranges.push((stored, stored + width.max(1)));
            }
            for load in SemanticExpressionWalk::all_statement(statement) {
                if matches!(&load.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                    && let Some((loaded, width)) = Self::try_load_access(&load, resolver)
                {
                    ranges.push((loaded, loaded + width as i64));
                }
            }
        }
        ranges
    }

    /// C# `IsFieldAlignedZeroFill` (ZeroFills.cs:186)。
    pub(crate) fn is_field_aligned_zero_fill(
        slot: &Slot,
        start: i64,
        size: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> bool {
        if slot.is_scalar || slot.versioned {
            return false;
        }
        if start < slot.start {
            return false;
        }
        if !(start + size <= slot.end() || Self::sizes_agree(start + size - slot.start, slot.size))
        {
            return false;
        }
        (start == slot.start && Self::sizes_agree(size, slot.size))
            || lookup.is_some_and(|lookup| {
                Self::fields_covering(
                    &slot.ty,
                    start - slot.start,
                    (start + size - slot.start).min(slot.size),
                    lookup,
                    context,
                )
                .is_some()
            })
    }

    /// C# `SizesAgree` (FrameVariableRecovery.cs:3097)。
    pub(crate) fn sizes_agree(memcpy_size: i64, type_size: i64) -> bool {
        memcpy_size == type_size
            || (type_size > 0
                && memcpy_size > type_size
                && memcpy_size - type_size < 8
                && memcpy_size % 8 == 0)
    }
}
