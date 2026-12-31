//! Port of `Khymics.Decompiler/Semantics/ManagedAliasing.cs`.
//!
//! 托管堆上的别名：可写的位置只有三种——对象的实例字段、静态字段、数组元素，彼此不重叠。
//! - 实例字段按字段认（同名、同一泛型定义）：同一个字段在两个对象上可能是同一处，不同字段永不重叠；
//! - 字段 / 元素是值类型时，往下的子字段路径一个是另一个的前缀才重叠；
//! - 数组元素按元素类型分：值类型元素类型不同就不重叠，引用类型、类型不明的元素一律可能重叠（数组协变）；
//! - 数组的 `Length` 建好就不变，写元素改不到它（换掉数组引用本身是另一次读）。
//!
//! 栈上的值类型不是堆位置，由局部的读写另算；调用、未建模的内建 / 存储不在这里判。

use std::sync::Arc;

use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::inlined_accessors::InlinedAccessorPurity;
use super::known_pure_calls::KnownPureCalls;
use super::semantic_value_stability::SemanticValueStability;

#[derive(Clone, Debug)]
enum Head {
    InstanceField(FieldKey),
    StaticField(FieldKey),
    Element(TypeConstraint),
    /// 无法排斥别名的不透明内存访问（`*p` 指针解引用、`ref`/`out` 形参）：与任意堆位置均视为可能重叠。
    OpaqueMemory,
}

/// 堆上的一处：头（哪个字段 / 哪种元素）与往下的值类型子字段路径。
#[derive(Clone, Debug)]
struct Location {
    head: Head,
    path: Arc<[FieldKey]>,
}

pub struct ManagedAliasing;

/// 预先定位好的写目标（`locate_ref` 的结果），供同一目标对多个表达式反复判别名。
#[derive(Clone, Debug)]
pub struct WrittenLocation(Location);

/// 预先算好的表达式读位置集合（`reads` 的结果）。
#[derive(Clone, Debug, Default)]
pub struct ReadLocations {
    reads: Vec<Location>,
    opaque: bool,
}

impl ManagedAliasing {
    /// 写 `target`（赋值目标：字段或数组元素，可带值类型子字段）会不会改到 `expression` 读的堆位置。
    /// 目标是栈上的值类型或不是内存时为 false；表达式读到认不出的内存时为 true。
    pub fn may_change(
        target: &Arc<SemanticExpression>,
        expression: &Arc<SemanticExpression>,
    ) -> bool {
        Self::may_change_ref(target.as_ref(), expression.as_ref())
    }

    /// 借用版：不克隆访问链上的任何表达式。
    pub fn may_change_ref(target: &SemanticExpression, expression: &SemanticExpression) -> bool {
        let Some(written) = Self::locate_ref(target) else {
            return false;
        };

        let mut reads: Vec<Location> = Vec::new();
        !Self::reads(expression, &mut reads)
            || reads.iter().any(|read| Self::overlap(&written, read))
    }

    /// 预先定位写目标；`None` 表示目标是栈上的值类型或不是内存（任何表达式都改不到它）。
    pub fn locate(target: &SemanticExpression) -> Option<WrittenLocation> {
        Self::locate_ref(target).map(WrittenLocation)
    }

    /// 预先算好表达式读到的堆位置。
    pub fn read_locations(expression: &SemanticExpression) -> ReadLocations {
        let mut reads: Vec<Location> = Vec::new();
        let known = Self::reads(expression, &mut reads);
        ReadLocations {
            reads,
            opaque: !known,
        }
    }

    /// 用预先定位的写目标与预先算好的读位置判别名（与 `may_change_ref` 同义）。
    pub fn may_change_located(
        written: Option<&WrittenLocation>,
        reads: &ReadLocations,
    ) -> bool {
        let Some(written) = written else {
            return false;
        };
        reads.opaque || reads.reads.iter().any(|read| Self::overlap(&written.0, read))
    }

    /// 字段读（可逐层经过值类型字段）取的是哪颗值里的一段：访问链底下不是会变的存储时返回那颗值。
    /// 底下是局部、形参或会变的字段时为 None。
    pub fn projected_value(field: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
        let mut current: Arc<SemanticExpression> = Arc::new(field.clone());
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                    current = receiver.clone();
                }
                _ => break,
            }
        }

        match &current.kind {
            SemanticExpressionKind::Field { .. } if KnownPureCalls::is_constant_field(&current) => {
                Some(current)
            }
            SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Dereference { .. } => None,
            _ => Some(current),
        }
    }

    /// 表达式读到的堆位置（每条访问链只记最外那一处），连同接收者、下标里的读。
    /// 读到认不出的内存时返回 false。
    fn reads(expression: &SemanticExpression, reads: &mut Vec<Location>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } => {
                if let Some(location) = Self::locate_ref(expression) {
                    reads.push(location);
                }

                Self::reads_bases(expression, reads)
            }
            SemanticExpressionKind::Call {
                inlined_field: Some(inlined),
                receiver: Some(receiver),
                ..
            } if InlinedAccessorPurity::is_pure_load(expression) => {
                reads.push(Location {
                    head: Head::InstanceField(inlined.clone()),
                    path: Arc::from(Vec::<FieldKey>::new()),
                });
                Self::reads(receiver, reads)
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                ..
            } if KnownPureCalls::reads_managed_memory(expression) => {
                let declaring = &method.declaring_type;
                reads.push(Location {
                    head: Head::InstanceField(FieldKey::new(declaring.clone(), "_size")),
                    path: Arc::from(Vec::<FieldKey>::new()),
                });
                if method.name.as_ref() == "get_Item" {
                    reads.push(Location {
                        head: Head::InstanceField(FieldKey::new(declaring.clone(), "_items")),
                        path: Arc::from(Vec::<FieldKey>::new()),
                    });
                    reads.push(Location {
                        head: Head::Element(expression.ty.clone()),
                        path: Arc::from(Vec::<FieldKey>::new()),
                    });
                }

                let SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } = &expression.kind
                else {
                    unreachable!()
                };
                (receiver.is_none()
                    || receiver
                        .as_ref()
                        .is_some_and(|receiver| Self::reads(receiver, reads)))
                    && arguments
                        .iter()
                        .all(|argument| Self::reads(argument, reads))
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } if KnownPureCalls::is_pure(expression)
                || KnownPureCalls::is_pure_value_query(expression)
                || (KnownPureCalls::is_read_only(expression)
                    && !KnownPureCalls::reads_managed_memory(expression)) =>
            {
                (receiver.is_none()
                    || receiver
                        .as_ref()
                        .is_some_and(|receiver| Self::reads(receiver, reads)))
                    && arguments
                        .iter()
                        .all(|argument| Self::reads(argument, reads))
            }
            SemanticExpressionKind::Call { .. } => {
                // 任意非纯调用都可能读取未知堆内存。
                false
            }
            SemanticExpressionKind::Dereference { .. } => false,
            SemanticExpressionKind::Parameter { .. }
                if ByRefParameterAccessFolding::is_by_ref(expression) =>
            {
                reads.push(Location {
                    head: Head::OpaqueMemory,
                    path: Arc::from(Vec::<FieldKey>::new()),
                });
                true
            }
            SemanticExpressionKind::Local { .. }
                if matches!(expression.ty, TypeConstraint::ManagedByRef { .. }) =>
            {
                reads.push(Location {
                    head: Head::OpaqueMemory,
                    path: Arc::from(Vec::<FieldKey>::new()),
                });
                true
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if !SemanticValueStability::is_pure_intrinsic(name)
                    || name.starts_with("load.")
                    || name.starts_with("truncateload.")
                    || name.starts_with("call.") =>
            {
                false
            }
            _ => {
                let mut ok = true;
                SemanticExpressionWalk::for_each_child(expression, &mut |item| {
                    if ok && !Self::reads(item, reads) {
                        ok = false;
                    }
                });
                ok
            }
        }
    }

    /// 访问链底下要另算的读（借用版）：引用类型的接收者、数组与下标（值类型的中间层只是地址的一部分）。
    fn reads_bases(access: &SemanticExpression, reads: &mut Vec<Location>) -> bool {
        let mut current = access;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && matches!(
                        receiver.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    ) =>
                {
                    current = receiver.as_ref();
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => {
                    return Self::reads(receiver, reads);
                }
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    extra_indices,
                } => {
                    if !Self::reads(array, reads) || !Self::reads(index, reads) {
                        return false;
                    }
                    if let Some(second) = second
                        && !Self::reads(second, reads)
                    {
                        return false;
                    }
                    for extra in extra_indices.iter() {
                        if !Self::reads(extra, reads) {
                            return false;
                        }
                    }
                    return true;
                }
                _ => return true,
            }
        }
    }

    /// 访问的堆位置；栈上的值类型、调用结果这类临时值上的字段（不是内存）为 None。
    fn locate_ref(access: &SemanticExpression) -> Option<Location> {
        let mut path: Vec<FieldKey> = Vec::new();
        let mut current = access;
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    key,
                    is_static: true,
                    ..
                } => {
                    path.push(key.clone());
                    path.reverse();
                    let head = Head::StaticField(path[0].clone());
                    let tail: Arc<[FieldKey]> = Arc::from(path[1..].to_vec());
                    return Some(Location { head, path: tail });
                }
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && matches!(
                        receiver.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    ) =>
                {
                    path.push(key.clone());
                    current = receiver.as_ref();
                }
                // `(*p).x` 或经 ref 局部访问的值类型字段指向不透明内存，绝不是栈上私有临时值！
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.kind, SemanticExpressionKind::Dereference { .. }) => {
                    return Some(Location {
                        head: Head::OpaqueMemory,
                        path: Arc::from(Vec::<FieldKey>::new()),
                    });
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.kind, SemanticExpressionKind::Local { .. })
                    && matches!(receiver.ty, TypeConstraint::ManagedByRef { .. }) =>
                {
                    return Some(Location {
                        head: Head::OpaqueMemory,
                        path: Arc::from(Vec::<FieldKey>::new()),
                    });
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                    && ByRefParameterAccessFolding::is_by_ref(receiver) =>
                {
                    return Some(Location {
                        head: Head::OpaqueMemory,
                        path: Arc::from(Vec::<FieldKey>::new()),
                    });
                }
                // 值类型局部 / 按值形参（this 和 ref/out 形参/ref 局部/指针解引用除外）、
                // 调用结果、构造出来的值上的字段：不是堆。
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && !matches!(
                        receiver.kind,
                        SemanticExpressionKind::Parameter { index: -1, .. }
                    )
                    && !ByRefParameterAccessFolding::is_by_ref_expression(receiver) =>
                {
                    return None;
                }
                SemanticExpressionKind::Field { key, .. } => {
                    path.push(key.clone());
                    path.reverse();
                    let head = Head::InstanceField(path[0].clone());
                    let tail: Arc<[FieldKey]> = Arc::from(path[1..].to_vec());
                    return Some(Location { head, path: tail });
                }
                SemanticExpressionKind::ArrayElement { .. } => {
                    path.reverse();
                    return Some(Location {
                        head: Head::Element(current.ty.clone()),
                        path: Arc::from(path.clone()),
                    });
                }
                SemanticExpressionKind::Dereference { .. } => {
                    return Some(Location {
                        head: Head::OpaqueMemory,
                        path: Arc::from(Vec::<FieldKey>::new()),
                    });
                }
                SemanticExpressionKind::Parameter { .. }
                    if ByRefParameterAccessFolding::is_by_ref(current) =>
                {
                    return Some(Location {
                        head: Head::OpaqueMemory,
                        path: Arc::from(Vec::<FieldKey>::new()),
                    });
                }
                SemanticExpressionKind::Local { .. }
                    if matches!(current.ty, TypeConstraint::ManagedByRef { .. }) =>
                {
                    return Some(Location {
                        head: Head::OpaqueMemory,
                        path: Arc::from(Vec::<FieldKey>::new()),
                    });
                }
                _ => return None,
            }
        }
    }

    fn overlap(written: &Location, read: &Location) -> bool {
        if matches!(written.head, Head::OpaqueMemory) || matches!(read.head, Head::OpaqueMemory) {
            return true;
        }

        let heads = match (&written.head, &read.head) {
            (Head::InstanceField(a), Head::InstanceField(b)) => {
                Self::same_or_explicitly_overlapping_field(a, b)
            }
            (Head::StaticField(a), Head::StaticField(b)) => Self::same_field(a, b),
            (Head::Element(a), Head::Element(b)) => Self::elements_may_alias(a, b),
            _ => false,
        };
        if !heads {
            return false;
        }

        let shared = written.path.len().min(read.path.len());
        for index in 0..shared {
            if !Self::same_or_explicitly_overlapping_field(&written.path[index], &read.path[index])
            {
                return false;
            }
        }

        true
    }

    fn same_or_explicitly_overlapping_field(left: &FieldKey, right: &FieldKey) -> bool {
        if Self::same_field(left, right) {
            return true;
        }

        if !TypeKey::same_definition(&left.declaring_type, &right.declaring_type) {
            return false;
        }

        if let Some(lookup) = super::semantic_value_stability::current_instance_fields()
            && SemanticValueStability::fields_overlap_explicitly(
                left,
                right,
                lookup.as_ref(),
                &left.declaring_type,
            )
        {
            return true;
        }

        false
    }

    /// 同一个字段：同名、声明在同一个（泛型）定义上。
    fn same_field(left: &FieldKey, right: &FieldKey) -> bool {
        left.name == right.name
            && TypeKey::same_definition(&left.declaring_type, &right.declaring_type)
    }

    /// 两种元素能不能是同一处：基元只和同类、同字节宽的基元重叠，结构体只和同一结构体重叠，
    /// 基元、结构体、引用三类之间不重叠；引用元素之间可能重叠（数组协变），类型不明、枚举一律可能重叠。
    fn elements_may_alias(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        let is_number = |ty: &TypeConstraint| {
            matches!(
                ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
            )
        };
        if is_number(left) && is_number(right) {
            let left_width = Self::width(left);
            let right_width = Self::width(right);
            return left_width == 0
                || right_width == 0
                || (std::mem::discriminant(left) == std::mem::discriminant(right)
                    && left_width == right_width);
        }
        match (left, right) {
            (TypeConstraint::Integer { .. }, TypeConstraint::ManagedValue { ty, .. })
                if Self::try_enum_element_width(ty).is_some() =>
            {
                let enum_width = Self::try_enum_element_width(ty).unwrap_or(0);
                let int_width = Self::width(left);
                int_width == 0 || enum_width == 0 || int_width == enum_width
            }
            (TypeConstraint::ManagedValue { ty, .. }, TypeConstraint::Integer { .. })
                if Self::try_enum_element_width(ty).is_some() =>
            {
                let enum_width = Self::try_enum_element_width(ty).unwrap_or(0);
                let int_width = Self::width(right);
                int_width == 0 || enum_width == 0 || int_width == enum_width
            }
            (
                TypeConstraint::ManagedValue { ty: first, .. },
                TypeConstraint::ManagedValue { ty: second, .. },
            ) => TypeKey::same_definition(first, second),
            (TypeConstraint::ManagedReference { .. }, TypeConstraint::ManagedReference { .. }) => {
                true
            }
            (
                TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedReference { .. },
                TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::ManagedReference { .. },
            ) => false,
            _ => true,
        }
    }

    /// CLR 允许底层整数同宽的枚举数组与对应整数数组别名（如 `int[]` 与 `MyIntEnum[]`）。
    fn try_enum_element_width(ty: &TypeKey) -> Option<i32> {
        let lookup = super::semantic_value_stability::current_instance_fields()?;

        if let Some(binding) = lookup.find_instance_field_by_name(ty, "value__", None)
            && matches!(binding.ty, TypeConstraint::Integer { .. })
        {
            return Some(Self::width(&binding.ty));
        }

        if let Some(base) = lookup.direct_base_type(ty)
            && base.namespace.as_ref() == "System"
            && base.name.as_ref() == "Enum"
        {
            return Some(0);
        }

        None
    }

    /// 基元元素的字节宽；宽度为 0（未知）返回 0，不误当 1 字节。
    fn width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => (*width / 8).max(1),
            TypeConstraint::Float { width, .. } if *width > 0 => *width / 8,
            _ => 0,
        }
    }
}

#[allow(dead_code)]
fn _array_marker(_: &ManagedArrayType) {}
