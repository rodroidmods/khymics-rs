//! Port of `Khymics.Decompiler/Semantics/FrameByteIntervals.cs` (330 lines).
//!
//! NOTE(port): `SemanticValueStability.CurrentInitOnlyFields` ambient adapter
//! and `SemanticValueStability.IsAcquireOrExclusiveArm64Intrinsic` are Wave-0
//! foundation symbols not yet wired; the clauses using them are marked below.
//! `KnownPureCalls.IsPure` is likewise foundation-owned.

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;

/// 栈帧上的半开字节区间 `[Start, End)`（统一以 `SP0` 或帧基址相对偏移表示）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameByteInterval {
    pub start: i64,
    pub end: i64,
}

impl FrameByteInterval {
    pub fn new(start: i64, end: i64) -> Self {
        Self { start, end }
    }

    pub fn length(&self) -> i64 {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    pub fn overlaps(&self, other: &FrameByteInterval) -> bool {
        self.start < other.end && other.start < self.end
    }

    pub fn overlaps_range(&self, other_start: i64, other_end: i64) -> bool {
        self.start < other_end && other_start < self.end
    }

    pub fn contains(&self, other: &FrameByteInterval) -> bool {
        self.start <= other.start && other.end <= self.end
    }

    pub fn contains_offset(&self, offset: i64) -> bool {
        offset >= self.start && offset < self.end
    }
}

/// 栈帧与存储分析的统一公共原语。
pub struct FrameByteIntervals;

impl FrameByteIntervals {
    /// 用于杀死缓存、传播逃逸与冲突检测的写字节宽度。
    pub fn conservative_store_width(
        store: &SemanticStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> i32 {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return 16;
        };
        if *access_width > 0 {
            return *access_width;
        }

        let value_count = Self::value_operand_count(store);
        if name.as_ref() == "store.compound" {
            if value_count == 2 {
                let w0 = Self::conservative_value_bytes(&arguments[0], lookup, context);
                let w1 = Self::conservative_value_bytes(&arguments[1], lookup, context);
                if let (Some(w0), Some(w1)) = (w0, w1) {
                    if w0 > 0 && w1 > 0 {
                        return (w0.max(w1) * 2).clamp(8, 32);
                    }
                }
                return 32;
            }

            if value_count == 1 {
                return match Self::conservative_value_bytes(&arguments[0], lookup, context) {
                    Some(single) if single > 0 => single.clamp(8, 32),
                    _ => 32,
                };
            }

            return 32;
        }

        if value_count >= 1 {
            if let Some(single) = Self::conservative_value_bytes(&arguments[0], lookup, context)
                && single > 0
            {
                return single;
            }
        }

        16
    }

    /// 仅当写的精确宽度可证实（用于决定是否允许删除或窄化该次写）时返回字节数。
    pub fn exact_store_width(store: &SemanticStatement) -> Option<i32> {
        let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &store.kind else {
            return None;
        };
        if *access_width > 0 {
            Some(*access_width)
        } else {
            None
        }
    }

    /// 用于判定读覆盖/存活区间的读字节宽度。
    pub fn conservative_load_width(
        load: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> i32 {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &load.kind
        else {
            return 16;
        };
        if *access_width > 0 {
            return *access_width;
        }

        if name.as_ref() == "load.compound" {
            return match Self::conservative_type_bytes(Some(&load.ty), lookup, context) {
                Some(wide) if wide >= 32 => wide,
                _ => 32,
            };
        }

        match Self::conservative_type_bytes(Some(&load.ty), lookup, context) {
            Some(known) if known > 0 => known,
            _ => 16,
        }
    }

    /// 解析 `StoreIntrinsic` 的值实参个数（地址从哪里开始）。
    pub fn value_operand_count(store: &SemanticStatement) -> i32 {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return 0;
        };
        if let Some(known) = store.known_address_start()
            && known >= 0
            && (known as usize) <= arguments.len()
        {
            return known;
        }

        if name.as_ref() == "store.compound" {
            if arguments.len() >= 4 {
                return arguments.len() as i32 - 2;
            }
            if arguments.len() == 3 {
                return if SemanticConstants::try_int64(&arguments[2]).is_some() {
                    1
                } else {
                    2
                };
            }
        }

        if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            return arguments.len() as i32 - 2;
        }

        (arguments.len() as i32 - 1).max(0)
    }

    pub fn conservative_value_bytes(
        value: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<i32> {
        Self::conservative_type_bytes(Some(&value.ty), lookup, context)
    }

    pub fn conservative_type_bytes(
        ty: Option<&TypeConstraint>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<i32> {
        match ty? {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some(((*width + 7) / 8).max(1)),
            TypeConstraint::Float { width, .. } if *width > 0 => Some(((*width + 7) / 8).max(4)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => {
                    Some(((*width + 7) / 8).max(1))
                }
                _ => None,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => Some(8),
            TypeConstraint::ManagedValue { ty: value_type, .. } => lookup
                .and_then(|l| l.unboxed_instance_size(value_type, context))
                .filter(|size| *size > 0),
            _ => None,
        }
    }

    /// 类型是否为 `ref struct`。
    pub fn is_by_ref_like_type(key: &TypeKey, lookup: Option<&dyn IInstanceFieldLookup>) -> bool {
        // NOTE(port): C# also consults the ambient
        // `SemanticValueStability.CurrentInitOnlyFields` adapter (Wave 0).
        lookup.is_some_and(|l| l.is_by_ref_like(key) == Some(true))
            || (key.namespace.as_ref() == "System"
                && (matches!(
                    key.name.as_ref(),
                    "Span`1"
                        | "ReadOnlySpan`1"
                        | "TypedReference"
                        | "ArgIterator"
                        | "RuntimeArgumentHandle"
                ) || key.name.starts_with("Span<")
                    || key.name.starts_with("ReadOnlySpan<")))
    }

    /// 类型是否可能携带/留存栈地址。
    pub fn is_pointer_or_by_ref_like_type(
        ty: Option<&TypeConstraint>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        match ty {
            Some(TypeConstraint::ManagedByRef { .. } | TypeConstraint::NativePointer { .. }) => {
                true
            }
            Some(TypeConstraint::ManagedValue { ty: t, .. }) => {
                Self::is_by_ref_like_type(t, lookup)
                    || (t.namespace.as_ref() == "System"
                        && matches!(t.name.as_ref(), "IntPtr" | "UIntPtr"))
            }
            _ => false,
        }
    }

    /// 一次调用是否可能把传入的栈帧地址留存到返回值、接收者或 `out`/`ref` 指针/Span 形参中。
    pub fn call_may_retain_frame_pointer(
        call: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let SemanticExpressionKind::Call {
            method,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        if Self::is_pointer_or_by_ref_like_type(Some(&call.ty), lookup) {
            return true;
        }

        if let Some(method) = method
            && Self::is_by_ref_like_type(&method.declaring_type, lookup)
        {
            return true;
        }

        for param in parameter_types.iter() {
            if let TypeConstraint::ManagedByRef { ty: Some(pt), .. } = param
                && (Self::is_by_ref_like_type(pt, lookup)
                    || (pt.namespace.as_ref() == "System"
                        && matches!(pt.name.as_ref(), "IntPtr" | "UIntPtr")))
            {
                return true;
            }
        }

        false
    }

    /// 一次 `new T(...)` 构造是否可能留存传入的栈帧指针。
    pub fn new_object_may_retain_frame_pointer(
        created: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &created.kind
        else {
            return false;
        };
        if Self::is_by_ref_like_type(object_type, lookup)
            || (object_type.namespace.as_ref() == "System"
                && matches!(object_type.name.as_ref(), "IntPtr" | "UIntPtr"))
        {
            return true;
        }

        // NOTE(port): `KnownPureCalls.IsPure` (Wave 0 foundation) not yet wired;
        // treating every construction as non-pure is the conservative direction.
        !arguments.iter().all(|arg| {
            !matches!(arg.kind, SemanticExpressionKind::AddressOf { .. })
                && !matches!(
                    arg.ty,
                    TypeConstraint::ManagedByRef { .. } | TypeConstraint::NativePointer { .. }
                )
        })
    }

    /// 一次读取内建是否带有获取/易失/原子同步语义。
    pub fn is_volatile_or_acquire_load(intrinsic: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &intrinsic.kind else {
            return false;
        };
        // NOTE(port): trailing
        // `SemanticValueStability.IsAcquireOrExclusiveArm64Intrinsic(name)`
        // clause (Wave 0 foundation) deferred.
        name.contains("acquire") || name.contains("volatile") || name.starts_with("atomic.")
    }

    /// 表达式是否为可能从调用方栈出参区读取栈传实参的调用节点。
    pub fn is_potential_stack_arg_consumer(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Call {
                inlined_accessor, ..
            } => *inlined_accessor == khymics_core::ir::InlinedAccessorKind::None,
            SemanticExpressionKind::NewObject { arguments, .. } => !arguments.is_empty(),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("call."),
            _ => false,
        }
    }

    /// 判断方法内是否包含任何可能消费栈出参区的调用。
    pub fn has_potential_stack_arg_call(method: &SemanticMethod) -> bool {
        use khymics_core::ir::SemanticExpressionWalk;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|e| Self::is_potential_stack_arg_consumer(e))
                {
                    return true;
                }
            }
        }
        false
    }

    /// 按 AAPCS64 上界判定调用是否可能读取调用方栈出参区（NSAA）。
    pub fn call_may_use_outgoing_stack_area(expression: &SemanticExpression) -> bool {
        fn exceeds_register_budget(
            has_receiver: bool,
            arguments: &[SemanticExpression],
            parameter_types: &[TypeConstraint],
        ) -> bool {
            let mut gp: i32 = if has_receiver { 1 } else { 0 } + 1;
            let mut fp: i32 = 0;
            for (i, argument) in arguments.iter().enumerate() {
                let ty = if !parameter_types.is_empty() && i < parameter_types.len() {
                    &parameter_types[i]
                } else {
                    &argument.ty
                };
                match ty {
                    TypeConstraint::Float { .. } => fp += 1,
                    TypeConstraint::ManagedValue { .. } => {
                        gp += 2;
                        fp += 4;
                    }
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => {
                        gp += 2;
                        fp += 4;
                    }
                    _ => gp += 1,
                }
            }
            gp > 8 || fp > 8
        }

        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("call."),
            SemanticExpressionKind::Call {
                inlined_accessor,
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                if *inlined_accessor != khymics_core::ir::InlinedAccessorKind::None {
                    false
                } else {
                    exceeds_register_budget(receiver.is_some(), arguments, parameter_types)
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => !arguments.is_empty() && exceeds_register_budget(true, arguments, parameter_types),
            _ => false,
        }
    }
}
