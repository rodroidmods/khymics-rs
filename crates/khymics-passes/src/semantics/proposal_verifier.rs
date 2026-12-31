//! Port of `Khymics.Decompiler/Semantics/Analyst/ProposalVerifier.cs`.
//!
//! 核对模型的改写和残留在机器语义上是同一回事。
//! 残留一侧：地址 = 实参（值之后的那几个）之和，宽度来自指令本身（`ResidueShape`）。
//! 提案一侧：字段 = 接收者 + 元数据位移，数组元素 = 数组 + 元素区起点 + 下标×元素大小，Length = 数组 + 长度位移。
//! 两边化成 `AddressForm` 逐项相等、宽度相等、写进去的每个字节来自同一颗值，才算对上。
//! 不认任何访问形状；对不上时返回给模型看的原因。
//!
//! NOTE(port): 跨族约定签名（见报告）：
//! - F2 `ArrayAddressing.try_element_stride(element_type, lookup, context) -> Option<i32>`
//! `render` 为 `Option<&dyn Fn(&SemanticExpression) -> String>`（C# `Func<_, string>`）。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{TypeKey, unsigned_abs};

use super::address_form::{AddressForm, DefinitionMap};
use super::i_analyst_catalog::IAnalystCatalog;
use super::semantic_resolvers::IInstanceFieldLookup;

/// 一次访存：地址的线性形与字节数。
#[derive(Clone, Debug)]
pub struct MemoryAccess {
    pub address: AddressForm,
    pub width: i32,
    pub text: String,
}

impl MemoryAccess {
    pub fn new(address: AddressForm, width: i32, text: String) -> Self {
        Self {
            address,
            width,
            text,
        }
    }
}

/// 一条残留写 lane：`(offset, width, value)`。
pub type StoreLane = (i32, i32, Arc<SemanticExpression>);

fn try_int64(expression: &SemanticExpression) -> Option<i64> {
    super::semantic_constants::SemanticConstants::try_int64(expression)
}

pub struct ProposalVerifier<'a> {
    definitions: &'a DefinitionMap,
    catalog: &'a dyn IAnalystCatalog,
    lookup: &'a dyn IInstanceFieldLookup,
    context: TypeKey,
    render: Option<&'a dyn Fn(&SemanticExpression) -> String>,
}

impl<'a> ProposalVerifier<'a> {
    pub fn new(
        definitions: &'a DefinitionMap,
        catalog: &'a dyn IAnalystCatalog,
        lookup: &'a dyn IInstanceFieldLookup,
        context: TypeKey,
        render: Option<&'a dyn Fn(&SemanticExpression) -> String>,
    ) -> Self {
        Self {
            definitions,
            catalog,
            lookup,
            context,
            render,
        }
    }

    /// 读：提案必须是一次读（字段 / 数组元素 / Length），外层只允许不改位模式的转换。
    pub fn verify_load(
        &self,
        residue: &MemoryAccess,
        residue_type: &TypeConstraint,
        proposal: &Arc<SemanticExpression>,
    ) -> Option<String> {
        let read = Self::strip_bit_preserving_conversion(proposal, residue.width);
        let (access, error) = self.access(&read);
        let Some(access) = access else {
            return Some(error.unwrap_or_else(|| {
                "答案 ".to_string()
                    + &self.describe(&read)
                    + " 不是一次内存读（字段、数组元素或 Length），或外层包含了会改变位模式的转换。"
            }));
        };

        if !access.address.same_as(&residue.address) {
            return Some(Self::mismatch(residue, &access));
        }

        if residue.width > 0 && (access.width <= 0 || residue.width != access.width) {
            return Some(
                "地址对上了，但宽度不对：残留读 ".to_string()
                    + &residue.width.to_string()
                    + " 字节，"
                    + &access.text
                    + " 占 "
                    + &access.width.to_string()
                    + " 字节。",
            );
        }

        if let (Some(wanted), Some(given)) =
            (Self::category(residue_type), Self::category(&read.ty))
            && wanted != given
        {
            return Some(
                "地址和宽度对上了，但类型不对：残留的值按".to_string()
                    + wanted
                    + "用，"
                    + &access.text
                    + " 是"
                    + given
                    + "。",
            );
        }

        None
    }

    /// 写：提案的每条赋值写一段字节，合起来必须恰好盖住残留写的那一段，不重不漏；
    /// 每段写进去的值必须就是残留在那几个字节上写的值。
    pub fn verify_store(
        &self,
        residue: &MemoryAccess,
        lanes: &[StoreLane],
        proposal: &[SemanticStatement],
    ) -> Option<String> {
        let mut covered: Vec<(i64, i64)> = Vec::new();
        for statement in proposal {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return Some("写的残留只能改写成赋值语句。".to_string());
            };

            let (target_access, error) = self.access(target);
            let Some(target_access) = target_access else {
                return Some(error.unwrap_or_else(|| {
                    "赋值目标 ".to_string() + &self.describe(target) + " 不是字段、数组元素。"
                }));
            };

            let Some(start) = target_access.address.try_distance(&residue.address) else {
                return Some(Self::mismatch(residue, &target_access));
            };

            if target_access.width <= 0 {
                return Some("量不出 ".to_string() + &target_access.text + " 占几个字节。");
            }

            if start < 0 || start + target_access.width as i64 > residue.width as i64 {
                return Some(
                    target_access.text.clone()
                        + " 落在残留写的 ["
                        + &Self::hex(0)
                        + ","
                        + &Self::hex(residue.width as i64)
                        + ") 之外（相对位移 "
                        + &Self::hex(start)
                        + "，宽 "
                        + &target_access.width.to_string()
                        + "）。",
                );
            }

            if covered
                .iter()
                .any(|(from, to)| *from < start + target_access.width as i64 && start < *to)
            {
                return Some(target_access.text.clone() + " 和前面的赋值写了同一段字节。");
            }

            covered.push((start, start + target_access.width as i64));
            let Some(stored) = self.stored_at(lanes, start as i32, target_access.width) else {
                return Some(
                    "残留在相对位移 ".to_string()
                        + &Self::hex(start)
                        + " 起的 "
                        + &target_access.width.to_string()
                        + " 个字节上写的不是一颗完整的值（跨了两个寄存器），这样拆不对。",
                );
            };

            if !self.same_value(&stored, value, target_access.width) {
                return Some(
                    target_access.text.clone()
                        + " 那几个字节上，残留写的是 "
                        + &self.describe(&stored)
                        + "，答案写的是 "
                        + &self.describe(value)
                        + "。",
                );
            }
        }

        let total: i64 = covered.iter().map(|(from, to)| to - from).sum();
        if total != residue.width as i64 {
            return Some(
                "残留一共写 ".to_string()
                    + &residue.width.to_string()
                    + " 字节，答案只写了 "
                    + &total.to_string()
                    + " 字节，还漏了一部分。",
            );
        }

        None
    }

    /// 残留在 [offset, offset+width) 上写的那颗值：恰好是某条 lane，或某条 128 位值里的一段。
    fn stored_at(
        &self,
        lanes: &[StoreLane],
        offset: i32,
        width: i32,
    ) -> Option<Arc<SemanticExpression>> {
        for (lane_offset, lane_width, lane_value) in lanes {
            if *lane_offset == offset && *lane_width == width {
                return Some(lane_value.clone());
            }
            if offset >= *lane_offset && offset + width <= lane_offset + lane_width {
                return self.part(lane_value, offset - lane_offset, width);
            }
        }
        None
    }

    /// 宽值（q 寄存器）里一段的值：整颗零、insert 进去的那条、整颗读回来的那一段内存。
    fn part(
        &self,
        value: &Arc<SemanticExpression>,
        offset: i32,
        width: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = value.clone();
        for _depth in 0..16 {
            if try_int64(&current) == Some(0) {
                return Some(current);
            }
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(defined) = self.definitions.get(id) {
                        current = defined.clone();
                        continue;
                    }
                    return None;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "insert.compound_part" && arguments.len() == 3 => {
                    let lane = try_int64(&arguments[1])? as i32;
                    let lane_width = Self::width_of(&arguments[2].ty);
                    if lane_width > 0 && offset == lane * lane_width && width == lane_width {
                        return Some(Arc::new(arguments[2].clone()));
                    }
                    if lane_width > 0
                        && offset < (lane + 1) * lane_width
                        && lane * lane_width < offset + width
                    {
                        return None;
                    }
                    current = Arc::new(arguments[0].clone());
                    continue;
                }
                // 每条 lane 都是同一个标量（dup / lane_splat）：任何一条 lane 都是它。
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "arm64.dup" | "arm64.lane_splat")
                    && !arguments.is_empty() =>
                {
                    let scalar_width = Self::width_of(&arguments[0].ty);
                    if scalar_width > 0 {
                        return if width == scalar_width && offset % scalar_width == 0 {
                            Some(Arc::new(arguments[0].clone()))
                        } else {
                            None
                        };
                    }
                    return None;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.compound" | "load.unknown") => {
                    let address = self.sum(arguments, 0);
                    return Some(Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("analyst.read"),
                            arguments: Arc::from(vec![SemanticExpression::new(
                                SemanticExpressionKind::Constant {
                                    value: ConstValue::Str(Arc::from(
                                        address.offset(offset as i64).to_string(),
                                    )),
                                    written_to_register: false,
                                },
                                TypeConstraint::unknown(current.evidence.clone()),
                                current.evidence.clone(),
                            )]),
                            access: None,
                            is_slot_address: false,
                            access_width: width,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::new()),
                            argument_registers: Arc::from(Vec::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        TypeConstraint::unknown(current.evidence.clone()),
                        current.evidence.clone(),
                    )));
                }
                _ => return None,
            }
        }
        None
    }

    /// 两颗值在 `width` 个字节上是否一样：同一颗 IR 值、按位相同的常数、同一处内存的读。
    /// 不改变这几个字节的转换（引用之间、同宽整数之间）看穿。
    fn same_value(
        &self,
        stored: &Arc<SemanticExpression>,
        given: &Arc<SemanticExpression>,
        width: i32,
    ) -> bool {
        if let (Some(left), Some(right)) = (Self::bits(stored, width), Self::bits(given, width)) {
            return left == right;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &stored.kind
            && name.as_ref() == "analyst.read"
            && arguments.len() == 1
            && let SemanticExpressionKind::Constant {
                value: ConstValue::Str(key),
                ..
            } = &arguments[0].kind
        {
            let stripped = Self::strip_bit_preserving_conversion(given, *access_width);
            let (access, _) = self.access(&stripped);
            return access.is_some_and(|access| {
                access.width == *access_width && access.address.to_string() == key.as_ref()
            });
        }

        let a = self.canonical(stored);
        let stripped_given = Self::strip_bit_preserving_conversion(given, width);
        let b = self.canonical(&stripped_given);
        if let (Some(left_cat), Some(right_cat)) = (Self::category(&a.ty), Self::category(&b.ty))
            && left_cat != right_cat
        {
            return false;
        }

        AddressForm::atom_key(&a) == AddressForm::atom_key(&b)
            || matches!((&a.kind, &b.kind),
                (SemanticExpressionKind::Local { id: left_id, .. }, SemanticExpressionKind::Local { id: right_id, .. })
                    if left_id == right_id)
    }

    fn canonical(&self, value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = value.clone();
        for _depth in 0..8 {
            // 单赋值的局部拷贝看穿（v12 = v11）。
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(defined) = self.definitions.get(id)
                && matches!(
                    defined.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                )
            {
                current = defined.clone();
                continue;
            }

            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(operator.as_ref(), "cast" | "sign_extend" | "truncate")
                && Self::width_of(&current.ty) == Self::width_of(&operand.ty)
                && Self::same_bit_category(&operand.ty, &current.ty)
            {
                current = operand.clone();
                continue;
            }

            return current;
        }
        current
    }

    /// 常数、null、default、false 在 `width` 个字节上的位模式。
    fn bits(value: &SemanticExpression, width: i32) -> Option<u64> {
        let mask: u64 = if width >= 8 {
            u64::MAX
        } else if width <= 0 {
            0
        } else {
            (1u64 << (width * 8)) - 1
        };
        match &value.kind {
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "cast" => {
                Self::cast_bits(value, width, mask)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "Default" && arguments.is_empty() => Some(0),
            SemanticExpressionKind::Constant { value: other, .. } => match other {
                ConstValue::Null | ConstValue::Undef => Some(0),
                ConstValue::Bool(flag) => Some(if *flag { 1 } else { 0 }),
                ConstValue::F32(single) => Some(if width == 8 {
                    (*single as f64).to_bits()
                } else {
                    single.to_bits() as u64
                }),
                ConstValue::F64(real) => Some(
                    if width == 4 || matches!(value.ty, TypeConstraint::Float { width: 32, .. }) {
                        (*real as f32).to_bits() as u64
                    } else {
                        real.to_bits()
                    },
                ),
                _ => try_int64(value).map(|integer| (integer as u64) & mask),
            },
            _ => None,
        }
    }

    /// 显式类型转换的位模式：跨浮点和整数（如 `(float)1` = 0x3F800000 != 1UL）或窄化转换按真实 C# 数值转换语义求位型，
    /// 绝不盲目剥掉 `Unary("cast")`！
    fn cast_bits(cast_expression: &SemanticExpression, width: i32, mask: u64) -> Option<u64> {
        let SemanticExpressionKind::Unary { operand, .. } = &cast_expression.kind else {
            return None;
        };
        match &cast_expression.ty {
            TypeConstraint::Float {
                width: float_width, ..
            } => {
                let numeric = Self::try_constant_double(operand)?;
                Some(
                    if *float_width == 64 || (*float_width != 32 && width == 8) {
                        numeric.to_bits() & mask
                    } else {
                        (numeric as f32).to_bits() as u64 & mask
                    },
                )
            }
            TypeConstraint::Integer {
                width: int_width,
                signedness,
                ..
            } => {
                if let SemanticExpressionKind::Constant {
                    value: ConstValue::F32(single),
                    ..
                } = &operand.kind
                {
                    return Some((*single as i64 as u64) & mask);
                }
                if let SemanticExpressionKind::Constant {
                    value: ConstValue::F64(real),
                    ..
                } = &operand.kind
                {
                    return Some((*real as i64 as u64) & mask);
                }
                let mut raw = Self::bits(operand, width)?;
                if *int_width > 0 && *int_width < 64 {
                    let type_mask = (1u64 << int_width) - 1;
                    raw &= type_mask;
                    if *signedness == Signedness::Signed && (raw & (1u64 << (int_width - 1))) != 0 {
                        raw |= !type_mask;
                    }
                }
                Some(raw & mask)
            }
            _ => {
                if Self::same_bit_category(&operand.ty, &cast_expression.ty) {
                    Self::bits(operand, width)
                } else {
                    None
                }
            }
        }
    }

    fn try_constant_double(expression: &SemanticExpression) -> Option<f64> {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => match value {
                ConstValue::F32(f) => Some(*f as f64),
                ConstValue::F64(d) => Some(*d),
                _ => try_int64(expression).map(|n| n as f64),
            },
            _ => None,
        }
    }

    /// 提案里一个读写位置在内存里的地址与宽度。不是内存位置时返回空（附原因）。
    pub fn access(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> (Option<MemoryAccess>, Option<String>) {
        match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(array),
                is_static: false,
            } if key.name.as_ref() == "Length" && ManagedArrayType::is_array(&array.ty) => (
                Some(MemoryAccess::new(
                    self.value(array)
                        .offset(ManagedArrayType::LENGTH_OFFSET as i64),
                    4,
                    self.describe(expression),
                )),
                None,
            ),
            SemanticExpressionKind::Field {
                key,
                is_static: true,
                ..
            } => (
                None,
                Some(
                    "静态字段 ".to_string()
                        + &key.declaring_type.name
                        + "."
                        + &key.name
                        + " 的存储块要经类的 static_fields 取到；这一类改写还不能核对。",
                ),
            ),
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => {
                let owner: TypeKey = match &receiver.ty {
                    TypeConstraint::ManagedReference { ty: Some(r), .. } => r.clone(),
                    TypeConstraint::ManagedValue { ty: v, .. } => v.clone(),
                    TypeConstraint::ManagedByRef { ty: Some(b), .. } => b.clone(),
                    _ => key.declaring_type.clone(),
                };
                let fields = self.catalog.instance_fields(&owner, &self.context);
                let layout = fields
                    .iter()
                    .find(|item| {
                        item.key.name == key.name
                            && TypeKey::same_definition(
                                &item.key.declaring_type,
                                &key.declaring_type,
                            )
                    })
                    .or_else(|| fields.iter().find(|item| item.key.name == key.name));
                let Some(layout) = layout else {
                    return (
                        None,
                        Some(
                            "量不到字段 ".to_string()
                                + &owner.full_name()
                                + "::"
                                + &key.name
                                + " 的位移。",
                        ),
                    );
                };
                let layout = layout.clone();

                if self.catalog.is_value_type(&owner, &self.context) == Some(true) {
                    // 结构体字段：接收者本身得是一块内存（字段、数组元素、按地址传进来的结构体形参）。
                    let (container, error) = self.location(receiver);
                    match container {
                        Some(container) => (
                            Some(MemoryAccess::new(
                                container.address.offset(layout.offset),
                                layout.width,
                                self.describe(expression),
                            )),
                            None,
                        ),
                        None => (None, error),
                    }
                } else {
                    (
                        Some(MemoryAccess::new(
                            self.value(receiver).offset(layout.offset),
                            layout.width,
                            self.describe(expression),
                        )),
                        None,
                    )
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                if second.is_some() {
                    // T[,] 的元素地址要用各维的长度算，不是「数组 + 下标 × 步长」。
                    return (
                        None,
                        Some(
                            "多维数组的元素 ".to_string()
                                + &self.describe(expression)
                                + " 没有按一个下标算的地址。",
                        ),
                    );
                }
                let Some(stride) = self.try_element_stride(&expression.ty) else {
                    return (
                        None,
                        Some("量不出 ".to_string() + &self.describe(array) + " 的元素大小。"),
                    );
                };
                if stride <= 0 {
                    return (
                        None,
                        Some("量不出 ".to_string() + &self.describe(array) + " 的元素大小。"),
                    );
                }
                let address = self
                    .value(array)
                    .plus(&AddressForm::of(index, self.definitions).times(stride as i64))
                    .offset(ManagedArrayType::VECTOR_OFFSET as i64);
                (
                    Some(MemoryAccess::new(
                        address,
                        stride,
                        self.describe(expression),
                    )),
                    None,
                )
            }
            _ => (None, None),
        }
    }

    /// 值类型的「这块内存」：字段 / 数组元素按 `access`；值类型形参按地址传进来，地址是原子。
    fn location(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> (Option<MemoryAccess>, Option<String>) {
        if matches!(
            expression.kind,
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
        ) && let TypeConstraint::ManagedValue { ty, .. } = &expression.ty
        {
            let size = self.catalog.instance_size(ty, &self.context).unwrap_or(0);
            return (
                Some(MemoryAccess::new(
                    AddressForm::atom(
                        "&".to_string() + &AddressForm::atom_key(expression),
                        expression.clone(),
                    ),
                    size,
                    self.describe(expression),
                )),
                None,
            );
        }

        // 结构体的实例方法里 this 是指向结构体的指针（x0），ref / out 形参同理：地址就是这颗指针值。
        if matches!(
            expression.kind,
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
        ) {
            let pointee: Option<TypeKey> = match &expression.ty {
                TypeConstraint::ManagedByRef {
                    ty: Some(by_ref), ..
                } => Some(by_ref.clone()),
                TypeConstraint::ManagedReference {
                    ty: Some(reference),
                    ..
                } => Some(reference.clone()),
                _ => None,
            };
            if let Some(pointee) = pointee
                && self.catalog.is_value_type(&pointee, &self.context) == Some(true)
            {
                let size = self
                    .catalog
                    .instance_size(&pointee, &self.context)
                    .unwrap_or(0);
                return (
                    Some(MemoryAccess::new(
                        AddressForm::of(expression, self.definitions),
                        size,
                        self.describe(expression),
                    )),
                    None,
                );
            }
        }

        self.access(expression)
    }

    /// F2 `ArrayAddressing.try_element_stride(element_type, lookup, context)` 的本地等价：
    /// F2 文件落地时该成员 deferred 未导出；按元素类型宽度/未装箱体积/指针宽归约。
    /// NOTE(port): 待 F2 导出后切换为正牌实现。
    fn try_element_stride(&self, element_type: &TypeConstraint) -> Option<i32> {
        match element_type {
            TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
            TypeConstraint::Float { width, .. } => Some((*width / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
                _ => None,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => Some(8),
            TypeConstraint::ManagedValue { ty, .. } => {
                self.lookup.unboxed_instance_size(ty, Some(&self.context))
            }
            _ => None,
        }
    }

    /// 指针值的线性形：引用类型之间的转换不改指针本身。
    fn value(&self, expression: &Arc<SemanticExpression>) -> AddressForm {
        AddressForm::of(&Self::strip_reference_cast(expression), self.definitions)
    }

    fn strip_reference_cast(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "cast" | "as")
                        && matches!(current.ty, TypeConstraint::ManagedReference { .. }) =>
                {
                    current = operand.clone();
                }
                _ => return current,
            }
        }
    }

    /// 只剥掉严格保持位模式的转换（引用↔引用、同类别且不缩窄宽度的整数/枚举转换）；
    /// 绝不剥掉会修改位模式的浮点↔整数转换或会截断高字节的窄化转换（防静默语义破坏）。
    fn strip_bit_preserving_conversion(
        expression: &Arc<SemanticExpression>,
        required_width: i32,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
                return current;
            };
            if operator.as_ref() != "cast" {
                return current;
            }
            let from_cat = Self::category(&operand.ty);
            let to_cat = Self::category(&current.ty);
            if let (Some(from_cat), Some(to_cat)) = (from_cat, to_cat)
                && from_cat != to_cat
            {
                return current;
            }
            let from_width = Self::width_of(&operand.ty);
            let to_width = Self::width_of(&current.ty);
            if from_width > 0 && to_width > 0 && to_width < from_width {
                return current;
            }
            if required_width > 0 && to_width > 0 && to_width < required_width {
                return current;
            }
            current = operand.clone();
        }
    }

    pub fn sum(&self, parts: &[SemanticExpression], skip: usize) -> AddressForm {
        let mut address = AddressForm::zero();
        for part in parts.iter().skip(skip) {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), self.definitions));
        }
        address
    }

    fn mismatch(residue: &MemoryAccess, given: &MemoryAccess) -> String {
        let mut text = "地址对不上：残留访问的是 ".to_string()
            + &residue.address.to_string()
            + "，"
            + &given.text
            + " 是 "
            + &given.address.to_string()
            + "。";
        if let Some(distance) = given.address.try_distance(&residue.address) {
            text += "两者差 ";
            text += if distance < 0 { "-" } else { "+" };
            text += "0x";
            text += &format!("{:X}", unsigned_abs(distance));
            text += " 字节。";
        }
        text
    }

    fn same_bit_category(from: &TypeConstraint, to: &TypeConstraint) -> bool {
        let from_cat = Self::category(from);
        let to_cat = Self::category(to);
        from_cat.is_none() || to_cat.is_none() || from_cat == to_cat
    }

    fn category(ty: &TypeConstraint) -> Option<&'static str> {
        match ty {
            TypeConstraint::Float { .. } => Some("浮点"),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some("引用")
            }
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => Some("整数"),
            _ => None,
        }
    }

    pub fn width_of(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
            TypeConstraint::Float { width, .. } => width / 8,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
                _ => 0,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => 8,
            _ => 0,
        }
    }

    fn hex(value: i64) -> String {
        format!("0x{:X}", value as u64)
    }

    fn describe(&self, expression: &SemanticExpression) -> String {
        match self.render {
            Some(render) => render(expression),
            // NOTE(port): 无 render 回退时用 Debug 转储（C# 必传 Func，lead 接线补齐）。
            None => format!("{:?}", expression.kind),
        }
    }
}
