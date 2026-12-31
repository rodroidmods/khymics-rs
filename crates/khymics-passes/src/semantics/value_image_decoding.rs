//! Port of `Khymics.Decompiler/Semantics/ValueImageDecoding.cs`.
//!
//! 值类型的一段字节像（小端，从值的起点算）按 metadata 布局解成字面量。
//!
//! AAPCS64 里不超过 8 字节的复合类型按内存布局装进一个通用寄存器，往值类型里写的就是这颗值从起点开始的那几个字节。
//! 字段按类型读：bool 只认 0 / 1，整数 / 字符 / 枚举按宽度，float / double 按 IEEE 位型，
//! 引用 / 指针只认全 0（null），嵌套值类型递归。字段之间的填充字节必须是 0、字段不能重叠，
//! 否则说明布局没对上，返回 null。只依据 ISA / ABI 与 metadata 布局。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField};

/// 落在写入那一段里的一个标量字段：沿路的字段链（外层在前）与它的字面量。
#[derive(Clone, Debug)]
pub struct Leaf {
    pub path: Arc<[ValueTypeField]>,
    pub value: Arc<SemanticExpression>,
}

impl Leaf {
    pub fn new(path: Arc<[ValueTypeField]>, value: Arc<SemanticExpression>) -> Self {
        Self { path, value }
    }
}

pub struct ValueImageDecoding;

const MAX_DEPTH: i32 = 8;

impl ValueImageDecoding {
    /// 是不是按字段组成的值类型（结构体）：不是枚举、不是 System 的基元，布局与体积都量得出；没有实例字段的空结构体也算。
    pub fn is_aggregate(
        ty: &TypeKey,
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> bool {
        !Self::is_primitive(ty)
            && fields.is_value_type(ty, context) == Some(true)
            && fields
                .unboxed_instance_size(ty, context)
                .is_some_and(|size| size > 0)
            && (fields
                .value_type_instance_fields(ty, context)
                .is_some_and(|layout| !layout.is_empty() && !Self::is_enum_layout(&layout))
                || Self::is_empty(ty, fields, context))
    }

    /// 没有实例字段的结构体（字段表完整且为空）：CLR / il2cpp 给它 1 字节，这个字节不属于任何字段，内容不可观察，
    /// 任何字节像都是 `default(T)`。
    fn is_empty(
        ty: &TypeKey,
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> bool {
        fields
            .complete_unboxed_instance_fields(ty, context)
            .is_some_and(|complete| complete.is_empty())
    }

    /// 整颗值：`bytes` 至少覆盖整个值，写成对象初始化器 `new T { 成员 = 字面量, … }`。
    /// 0 值成员省掉（初始化器从零开始）；全是 0 时是 `default(T)`（`Default` 占位）。
    pub fn whole(
        ty: &TypeKey,
        bytes: &[u8],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        Self::whole_depth(ty, bytes, fields, context, evidence, 0)
    }

    /// 只写了前 `bytes.len()` 字节：这一段里每个标量字段各自的字面量（0 也算，那是一次真实的写）。
    /// 有字段跨出这一段、或这一段超出值的体积时返回 null。
    pub fn prefix(
        ty: &TypeKey,
        bytes: &[u8],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<[Leaf]>> {
        Self::window(ty, 0, bytes, fields, context, evidence)
    }

    /// 只写了从 `start` 起的 `bytes.len()` 字节：这一段里每个标量字段各自的字面量。
    /// 段两端都得落在字段边界上（字段不能跨出这一段）、段里的填充得是 0、段不能超出值的体积，否则返回 null。
    pub fn window(
        ty: &TypeKey,
        start: i32,
        bytes: &[u8],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<[Leaf]>> {
        if start < 0 {
            return None;
        }
        let size = fields.unboxed_instance_size(ty, context)?;
        if start as usize + bytes.len() > size as usize {
            return None;
        }
        let mut leaves: Vec<Leaf> = Vec::new();
        let mut covered = vec![false; bytes.len()];
        if Self::flatten(
            ty,
            0,
            &[],
            start,
            bytes,
            &mut covered,
            fields,
            context,
            evidence,
            &mut leaves,
            0,
        ) && Self::padding(bytes, &covered)
        {
            Some(Arc::from(leaves))
        } else {
            None
        }
    }

    /// 同 `window`，字段表由调用方给出：类的静态存储（`klass->static_fields`）没有值类型那样的布局入口，
    /// 只有一张完整的字段表（位移从存储起点算）。
    pub fn window_layout(
        layout: &[ValueTypeField],
        start: i32,
        bytes: &[u8],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<[Leaf]>> {
        if start < 0 {
            return None;
        }
        let mut leaves: Vec<Leaf> = Vec::new();
        let mut covered = vec![false; bytes.len()];
        if Self::flatten_layout(
            layout,
            0,
            &[],
            start,
            bytes,
            &mut covered,
            fields,
            context,
            evidence,
            &mut leaves,
            0,
        ) && Self::padding(bytes, &covered)
        {
            Some(Arc::from(leaves))
        } else {
            None
        }
    }

    /// 对象里从 `start` 起的一段字节像：一个整数立即数一次写了好几个相邻实例字段。
    /// 从起点起按布局依次取紧挨着的字段铺满这一段，各按类型解字面量。
    pub fn adjacent(
        owner: &TypeKey,
        start: i64,
        bytes: &[u8],
        fields: &dyn IInstanceFieldLookup,
        evidence: &EvidenceSet,
    ) -> Option<Arc<[Leaf]>> {
        let mut layout: Vec<ValueTypeField> = Vec::new();
        let mut covered = 0i64;
        while covered < bytes.len() as i64 {
            let next = fields.find_instance_field(owner, start + covered, Some(owner))?;
            let width = Self::width(&next.ty, fields, Some(owner))?;
            layout.push(ValueTypeField {
                key: next.key.clone(),
                offset: covered as i32,
                ty: next.ty.clone(),
            });
            covered += width as i64;
        }
        Self::window_layout(&layout, 0, bytes, fields, Some(owner), evidence)
    }

    /// 整数立即数的字节像：64 位常量是整个寄存器；32 位常量来自 W 寄存器的写，高 32 位按 ISA 清零；
    /// 更窄的只有自己那几个字节有定义。`defined` 是有定义的字节数。
    /// 常量池读出的两格字面量（`insert.compound_part`）也是 8 个有定义的字节。
    pub fn try_image(value: &SemanticExpression) -> Option<(Vec<u8>, i32)> {
        if let Some((image, defined)) = Self::try_insert_chain_image(value) {
            return Some((image, defined));
        }

        // 一个常量广播进 d / q 寄存器的各元素（`movi v0.2s, #5` / `movi v0.4s, #0`）：元素宽是降层按排列记的（未记时按 4 字节字），
        // 铺满 8 字节（d）或 16 字节（q）的字节像。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width: raw_element_bytes,
            ..
        } = &value.kind
            && name.as_ref() == "arm64.lane_splat"
            && arguments.len() == 1
            && matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
            && matches!(
                &value.ty,
                TypeConstraint::Float {
                    width: 64 | 128,
                    ..
                } | TypeConstraint::Integer {
                    width: 64 | 128,
                    ..
                }
            )
        {
            let element = &arguments[0];
            let total_bytes = match &value.ty {
                TypeConstraint::Float { width: 128, .. }
                | TypeConstraint::Integer { width: 128, .. } => 16,
                _ => 8,
            };
            let element_bytes = if matches!(raw_element_bytes, 1 | 2 | 4 | 8) {
                *raw_element_bytes
            } else if *raw_element_bytes == 0
                && (matches!(
                    element.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F32(_),
                        ..
                    }
                ) || SemanticConstants::try_int64(element)
                    .is_some_and(|v| v >= i32::MIN as i64 && v <= u32::MAX as i64))
            {
                4
            } else {
                0
            };
            if matches!(element_bytes, 1 | 2 | 4 | 8)
                && let Some(element_bits) = Self::splat_element_bits(element, element_bytes)
            {
                let mut image = vec![0u8; total_bytes as usize];
                let mut offset = 0usize;
                while offset < total_bytes as usize {
                    for index in 0..element_bytes as usize {
                        image[offset + index] = (element_bits >> (index * 8)) as u8;
                    }
                    offset += element_bytes as usize;
                }
                return Some((image, total_bytes));
            }
        }

        // 浮点立即数（常量池读出的 `ldr d` 按用处定成了 double）：IEEE 位型就是写进去的字节。
        if let SemanticExpressionKind::Constant {
            value: const_value, ..
        } = &value.kind
            && let TypeConstraint::Float { width, .. } = &value.ty
            && matches!(width, 32 | 64)
            && matches!(const_value, ConstValue::F32(_) | ConstValue::F64(_))
        {
            let real = match const_value {
                ConstValue::F32(f) => *f as f64,
                ConstValue::F64(d) => *d,
                _ => unreachable!(),
            };
            let bits = if *width == 64 {
                real.to_bits()
            } else {
                (real as f32).to_bits() as u64
            };
            let mut image = vec![0u8; 8];
            image[..8].copy_from_slice(&bits.to_le_bytes());
            return Some((image, width / 8));
        }

        if let SemanticExpressionKind::Constant {
            value: const_value, ..
        } = &value.kind
            && matches!(value.ty, TypeConstraint::Unknown { .. })
            && matches!(
                const_value,
                ConstValue::I8(_)
                    | ConstValue::U8(_)
                    | ConstValue::I16(_)
                    | ConstValue::U16(_)
                    | ConstValue::I32(_)
                    | ConstValue::U32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U64(_)
            )
            && let Some(untyped_signed) = SemanticConstants::try_int64(value)
        {
            let mut image = vec![0u8; 8];
            image[..8].copy_from_slice(&(untyped_signed as u64).to_le_bytes());
            return Some((image, 8));
        }

        let SemanticExpressionKind::Constant {
            value: const_value, ..
        } = &value.kind
        else {
            return None;
        };
        let TypeConstraint::Integer {
            width,
            is_character: false,
            ..
        } = &value.ty
        else {
            return None;
        };
        if matches!(
            const_value,
            ConstValue::Bool(_)
                | ConstValue::Char(_)
                | ConstValue::F32(_)
                | ConstValue::F64(_)
                | ConstValue::Str(_)
                | ConstValue::Null
        ) {
            return None;
        }
        let signed = SemanticConstants::try_int64(value)?;
        let (bits, defined): (u64, i32) = match width {
            128 => {
                if signed == 0 {
                    return Some((vec![0u8; 16], 16));
                }
                if (signed as u64) == u64::MAX {
                    return Some((vec![0xFFu8; 16], 16));
                }
                return None;
            }
            64 => ((signed as u64), 8),
            32 => ((signed as u32) as u64, 8),
            16 => ((signed as u16) as u64, 2),
            8 => ((signed as u8) as u64, 1),
            _ => return None,
        };
        let mut image = vec![0u8; 8];
        image[..8].copy_from_slice(&bits.to_le_bytes());
        Some((image, defined))
    }

    /// 广播的那个元素的位：整数立即数取低 `element_bytes` 字节；浮点立即数只认宽度对得上的（float 4、double 8）。
    pub fn splat_element_bits(element: &SemanticExpression, element_bytes: i32) -> Option<u64> {
        let SemanticExpressionKind::Constant { value, .. } = &element.kind else {
            return None;
        };
        match value {
            ConstValue::F32(single) if element_bytes == 4 => Some(single.to_bits() as u64),
            ConstValue::F64(real) if element_bytes == 8 => Some(real.to_bits()),
            ConstValue::F32(_)
            | ConstValue::F64(_)
            | ConstValue::Bool(_)
            | ConstValue::Char(_)
            | ConstValue::Str(_)
            | ConstValue::Null => None,
            // 整数值就是位型，约束是不是浮点或未定型都一样。
            _ => {
                if matches!(
                    element.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Float { .. }
                        | TypeConstraint::Unknown { .. }
                ) {
                    let integer = SemanticConstants::try_int64(element)?;
                    Some(if element_bytes == 8 {
                        integer as u64
                    } else {
                        (integer as u64) & ((1u64 << (element_bytes * 8)) - 1)
                    })
                } else {
                    None
                }
            }
        }
    }

    /// 常量链 `insert.compound_part(…insert.compound_part(0, i0, c0)…, ik, ck)` 拼出的 8 字节（d）或 16 字节（q）小端字节像。
    fn try_insert_chain_image(value: &SemanticExpression) -> Option<(Vec<u8>, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind else {
            return None;
        };
        if name.as_ref() != "insert.compound_part" {
            return None;
        }

        let mut lanes: std::collections::HashMap<i64, (u64, i32)> =
            std::collections::HashMap::new();
        let mut current = Arc::new(value.clone());
        let mut max_end = 0i64;
        for _depth in 0..16 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name: insert_name,
                arguments,
                access_width,
                ..
            } = &current.kind
            else {
                break;
            };
            if insert_name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                break;
            }
            let index = SemanticConstants::try_int64(&arguments[1])?;
            if !(0..=3).contains(&index) {
                return None;
            }
            let (bits, bytes) = Self::lane_bits(&arguments[2], *access_width)?;
            if (index + 1) * bytes as i64 > 16 {
                return None;
            }
            lanes.entry(index).or_insert((bits, bytes));
            max_end = max_end.max((index + 1) * bytes as i64);
            current = Arc::new(arguments[0].clone());
        }

        if lanes.is_empty() || SemanticConstants::try_int64(&current) != Some(0) {
            return None;
        }
        let distinct_bytes: std::collections::HashSet<i32> =
            lanes.values().map(|item| item.1).collect();
        if distinct_bytes.len() != 1 {
            return None;
        }

        let total = if matches!(
            value.ty,
            TypeConstraint::Float { width: 128, .. } | TypeConstraint::Integer { width: 128, .. }
        ) || max_end > 8
        {
            16
        } else {
            8
        };
        let mut image = vec![0u8; total as usize];
        for (index, (bits, bytes)) in &lanes {
            let at = (index * *bytes as i64) as usize;
            if *bytes == 8 {
                image[at..at + 8].copy_from_slice(&bits.to_le_bytes());
            } else {
                image[at..at + 4].copy_from_slice(&(*bits as u32).to_le_bytes());
            }
        }
        Some((image, total))
    }

    fn lane_bits(lane: &SemanticExpression, access_width: i32) -> Option<(u64, i32)> {
        let SemanticExpressionKind::Constant { value, .. } = &lane.kind else {
            return None;
        };
        match value {
            ConstValue::F32(single) if matches!(access_width, 0 | 4) => {
                Some((single.to_bits() as u64, 4))
            }
            ConstValue::F64(real) if matches!(access_width, 0 | 8) => Some((real.to_bits(), 8)),
            _ => {
                if let TypeConstraint::Integer {
                    width: bits_width,
                    is_character: false,
                    ..
                } = &lane.ty
                    && !matches!(
                        value,
                        ConstValue::Bool(_)
                            | ConstValue::Char(_)
                            | ConstValue::Str(_)
                            | ConstValue::Null
                    )
                {
                    let integer = SemanticConstants::try_int64(lane)?;
                    if access_width == 8
                        || (access_width == 0
                            && *bits_width == 64
                            && (integer < i32::MIN as i64 || integer > u32::MAX as i64))
                    {
                        Some((integer as u64, 8))
                    } else if matches!(access_width, 0 | 4)
                        && integer >= i32::MIN as i64
                        && integer <= u32::MAX as i64
                    {
                        Some(((integer as u32) as u64, 4))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        }
    }

    fn whole_depth(
        ty: &TypeKey,
        bytes: &[u8],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > MAX_DEPTH || !Self::is_aggregate(ty, fields, context) {
            return None;
        }
        let size = fields.unboxed_instance_size(ty, context)?;
        if bytes.len() < size as usize {
            return None;
        }

        if Self::is_empty(ty, fields, context) {
            return Some(Self::default_value(ty, evidence));
        }

        let layout = fields.value_type_instance_fields(ty, context)?;
        let mut covered = vec![false; size as usize];
        let mut members: Vec<khymics_core::model::FieldKey> = Vec::new();
        let mut values: Vec<SemanticExpression> = Vec::new();
        let mut types: Vec<TypeConstraint> = Vec::new();
        for field in layout.iter() {
            let width = Self::width(&field.ty, fields, context)?;
            if field.offset < 0
                || field.offset as usize + width as usize > size as usize
                || !Self::cover(&mut covered, field.offset, width)
            {
                return None;
            }
            let slice = &bytes[field.offset as usize..field.offset as usize + width as usize];
            let value = match Self::nested(&field.ty, fields, context) {
                Some(nested) => {
                    Self::whole_depth(&nested, slice, fields, context, evidence, depth + 1)?
                }
                None => Self::scalar(&field.ty, slice, fields, context, evidence)?,
            };
            if slice.iter().any(|b| *b != 0) {
                members.push(field.key.clone());
                values.push((*value).clone());
                types.push(field.ty.clone());
            }
        }

        if !Self::padding(&bytes[..size as usize], &covered) {
            return None;
        }

        if members.is_empty() {
            return Some(Self::default_value(ty, evidence));
        }

        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::NewObject {
                object_type: ty.clone(),
                arguments: Arc::from(values),
                parameter_types: Arc::from(types),
                members: Arc::from(members),
                collection_items: Arc::from(Vec::new()),
            },
            TypeConstraint::ManagedValue {
                ty: ty.clone(),
                evidence: evidence.clone(),
            },
            evidence.clone(),
        )))
    }

    fn default_value(ty: &TypeKey, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("Default"),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            TypeConstraint::ManagedValue {
                ty: ty.clone(),
                evidence: evidence.clone(),
            },
            evidence.clone(),
        ))
    }

    /// `window` 是这颗最外层值里的起点；`covered` 按段内下标记。
    #[allow(clippy::too_many_arguments)]
    fn flatten(
        ty: &TypeKey,
        origin: i32,
        path: &[ValueTypeField],
        window: i32,
        bytes: &[u8],
        covered: &mut [bool],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
        leaves: &mut Vec<Leaf>,
        depth: i32,
    ) -> bool {
        if depth > MAX_DEPTH || !Self::is_aggregate(ty, fields, context) {
            return false;
        }
        if Self::is_empty(ty, fields, context) {
            return true;
        }
        let Some(layout) = fields.value_type_instance_fields(ty, context) else {
            return false;
        };
        Self::flatten_layout(
            &layout, origin, path, window, bytes, covered, fields, context, evidence, leaves, depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn flatten_layout(
        layout: &[ValueTypeField],
        origin: i32,
        path: &[ValueTypeField],
        window: i32,
        bytes: &[u8],
        covered: &mut [bool],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
        leaves: &mut Vec<Leaf>,
        depth: i32,
    ) -> bool {
        for field in layout {
            // 起点在这一段之后的字段碰不到这一段，宽度量不量得出都无所谓（静态存储里常有别的泛型字段）。
            if field.offset >= 0 && origin + field.offset >= window + bytes.len() as i32 {
                continue;
            }
            let Some(width) = Self::width(&field.ty, fields, context) else {
                return false;
            };
            if field.offset < 0 {
                return false;
            }
            let start = origin + field.offset;
            let end = start + width;
            if end <= window {
                continue;
            }

            // 嵌套值往里拆到标量；写入那一段的两端可以落在它内部（内层字段同样不许跨出去）。
            if let Some(nested) = Self::nested(&field.ty, fields, context) {
                let mut next_path: Vec<ValueTypeField> = path.to_vec();
                next_path.push(field.clone());
                if !Self::flatten(
                    &nested,
                    start,
                    &next_path,
                    window,
                    bytes,
                    covered,
                    fields,
                    context,
                    evidence,
                    leaves,
                    depth + 1,
                ) {
                    return false;
                }
                continue;
            }

            if start < window || end > window + bytes.len() as i32 {
                return false;
            }
            if !Self::cover(covered, start - window, width) {
                return false;
            }

            let Some(value) = Self::scalar(
                &field.ty,
                &bytes[(start - window) as usize..(start - window) as usize + width as usize],
                fields,
                context,
                evidence,
            ) else {
                return false;
            };

            let mut next_path: Vec<ValueTypeField> = path.to_vec();
            next_path.push(field.clone());
            leaves.push(Leaf::new(Arc::from(next_path), value));
        }
        true
    }

    /// 字段 `[start, start + width)` 还没被别的字段占过；占上。
    fn cover(covered: &mut [bool], start: i32, width: i32) -> bool {
        for index in start..start + width {
            if index < 0 || index as usize >= covered.len() || covered[index as usize] {
                return false;
            }
            covered[index as usize] = true;
        }
        true
    }

    /// 不属于任何字段的字节（填充）必须是 0。
    fn padding(bytes: &[u8], covered: &[bool]) -> bool {
        for index in 0..bytes.len().min(covered.len()) {
            if !covered[index] && bytes[index] != 0 {
                return false;
            }
        }
        true
    }

    fn nested(
        ty: &TypeConstraint,
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. }
                if Self::is_aggregate(key, fields, context) =>
            {
                Some(key.clone())
            }
            _ => None,
        }
    }

    fn width(
        ty: &TypeConstraint,
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer {
                width: w @ (8 | 16 | 32 | 64),
                ..
            } => Some(w / 8),
            TypeConstraint::Float {
                width: w @ (32 | 64),
                ..
            } => Some(w / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer {
                    width: w @ (8 | 16 | 32 | 64),
                    ..
                } => Some(w / 8),
                _ => None,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => Some(8),
            TypeConstraint::ManagedValue { ty: key, .. } => {
                Self::primitive_width(key).or_else(|| fields.unboxed_instance_size(key, context))
            }
            _ => None,
        }
    }

    fn constant_arc(
        value: ConstValue,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::constant(value, ty, evidence))
    }

    fn scalar(
        ty: &TypeConstraint,
        bytes: &[u8],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => {
                if bytes[0] <= 1 {
                    Some(Self::constant_arc(
                        ConstValue::Bool(bytes[0] != 0),
                        ty.clone(),
                        evidence.clone(),
                    ))
                } else {
                    None
                }
            }
            TypeConstraint::Integer {
                width, signedness, ..
            } => Some(Self::constant_arc(
                ConstValue::I64(Self::integer(
                    bytes,
                    width / 8,
                    *signedness != Signedness::Unsigned,
                )),
                ty.clone(),
                evidence.clone(),
            )),
            TypeConstraint::Float { width: 32, .. } => {
                let bits = i32::from_le_bytes(bytes[..4].try_into().ok()?);
                Some(Self::constant_arc(
                    ConstValue::F32(f32::from_bits(bits as u32)),
                    ty.clone(),
                    evidence.clone(),
                ))
            }
            TypeConstraint::Float { width: 64, .. } => {
                let bits = i64::from_le_bytes(bytes[..8].try_into().ok()?);
                Some(Self::constant_arc(
                    ConstValue::F64(f64::from_bits(bits as u64)),
                    ty.clone(),
                    evidence.clone(),
                ))
            }
            TypeConstraint::Enum { underlying, .. } => {
                let TypeConstraint::Integer {
                    width, signedness, ..
                } = underlying.as_ref()
                else {
                    return None;
                };
                Some(Self::constant_arc(
                    ConstValue::I64(Self::integer(
                        bytes,
                        width / 8,
                        *signedness != Signedness::Unsigned,
                    )),
                    ty.clone(),
                    evidence.clone(),
                ))
            }
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => {
                if bytes.iter().any(|b| *b != 0) {
                    None
                } else {
                    Some(Self::constant_arc(
                        ConstValue::Null,
                        ty.clone(),
                        evidence.clone(),
                    ))
                }
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Boolean" {
                    return if bytes[0] <= 1 {
                        Some(Self::constant_arc(
                            ConstValue::Bool(bytes[0] != 0),
                            ty.clone(),
                            evidence.clone(),
                        ))
                    } else {
                        None
                    };
                }
                if let Some(primitive) = Self::primitive_scalar(key, evidence) {
                    let inner = Self::scalar(&primitive, bytes, fields, context, evidence)?;
                    return Some(Self::with_type(&inner, ty.clone()));
                }
                let layout = fields.value_type_instance_fields(key, context)?;
                if layout.len() == 1 && Self::is_enum_layout(&layout) {
                    let inner = Self::scalar(&layout[0].ty, bytes, fields, context, evidence)?;
                    return Some(Self::with_type(&inner, ty.clone()));
                }
                None
            }
            _ => None,
        }
    }

    fn with_type(expr: &SemanticExpression, ty: TypeConstraint) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: expr.kind.clone(),
            ty,
            evidence: expr.evidence.clone(),
        })
    }

    /// 一个标量 / 枚举槽按它的类型读 `bytes` 得到的字面量；类型不在此列、位型对不上（bool 不是 0 / 1、引用不是全 0）时为 null。
    pub fn literal(
        ty: &TypeConstraint,
        bytes: &[u8],
        fields: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        Self::scalar(ty, bytes, fields, context, evidence)
    }

    fn integer(bytes: &[u8], width: i32, signed: bool) -> i64 {
        match (width, signed) {
            (1, true) => bytes[0] as i8 as i64,
            (1, false) => bytes[0] as i64,
            (2, true) => i16::from_le_bytes(bytes[..2].try_into().unwrap()) as i64,
            (2, false) => u16::from_le_bytes(bytes[..2].try_into().unwrap()) as i64,
            (4, true) => i32::from_le_bytes(bytes[..4].try_into().unwrap()) as i64,
            (4, false) => u32::from_le_bytes(bytes[..4].try_into().unwrap()) as i64,
            _ => i64::from_le_bytes(bytes[..8].try_into().unwrap()),
        }
    }

    /// 枚举的实例布局只有一个 `value__`。
    pub fn is_enum_layout(fields: &[ValueTypeField]) -> bool {
        fields.len() == 1 && fields[0].key.name.as_ref() == "value__"
    }

    fn is_primitive(ty: &TypeKey) -> bool {
        Self::primitive_width(ty).is_some()
    }

    fn primitive_width(ty: &TypeKey) -> Option<i32> {
        if ty.namespace.as_ref() != "System" || ty.is_constructed() {
            return None;
        }
        match ty.name.as_ref() {
            "Boolean" | "Byte" | "SByte" => Some(1),
            "Char" | "Int16" | "UInt16" => Some(2),
            "Int32" | "UInt32" | "Single" => Some(4),
            "Int64" | "UInt64" | "IntPtr" | "UIntPtr" | "Double" => Some(8),
            _ => None,
        }
    }

    fn primitive_scalar(ty: &TypeKey, evidence: &EvidenceSet) -> Option<TypeConstraint> {
        if ty.namespace.as_ref() != "System" || ty.is_constructed() {
            return None;
        }
        let integer =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };
        match ty.name.as_ref() {
            "Byte" => Some(integer(8, Signedness::Unsigned, false)),
            "SByte" => Some(integer(8, Signedness::Signed, false)),
            "Char" => Some(integer(16, Signedness::Unsigned, true)),
            "Int16" => Some(integer(16, Signedness::Signed, false)),
            "UInt16" => Some(integer(16, Signedness::Unsigned, false)),
            "Int32" => Some(integer(32, Signedness::Signed, false)),
            "UInt32" => Some(integer(32, Signedness::Unsigned, false)),
            "Int64" | "IntPtr" => Some(integer(64, Signedness::Signed, false)),
            "UInt64" | "UIntPtr" => Some(integer(64, Signedness::Unsigned, false)),
            "Single" => Some(TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            }),
            "Double" => Some(TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            }),
            _ => None,
        }
    }
}
