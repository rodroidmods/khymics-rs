//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.NestedFields.cs`
//! （`SemanticLoweringSession` partial：嵌套值类型字段访问）。
//!
//! NOTE(port): 核心文件 `semantic_lowering_session.rs` 已落地（lead 拥有，字段与 spec 一致，
//! 另有 `phis_by_output`/`defining_operations` 两格核心缓存）。接口现状（复核于写时）：
//! `definition(id) -> Option<&'a SsaOperation>` 已由 Coalescing partial 以扫描 shim 提供（本文件
//! `.as_ref()` 调用对该签名与将来缓存版都成立）；`value(id) -> Arc<SemanticExpression>` 尚无定义
//! （Expressions partial 已在多处这样调用，待其落地）；`SemanticResolverSet::fields_adapter()` 不存在
//! 于任何文件——`fields` 是 `Arc<dyn IFieldOffsetResolver>`（无 `Any` 超 trait，不能向下转型成
//! `IInstanceFieldLookup`；lead 已为 hints 同类问题加了 `value_type_hints` 槽）。本文件 `nested_lookup`
//! 按 `fields_adapter() -> Option<...FactDbSemanticAdapters>` 编码（经 `&*` 取 `&dyn IInstanceFieldLookup`，
//! 对 `&T` / `Arc<T>` 两种返回都成立），需 lead 在 `SemanticResolverSet` 补该成员（或等价槽位）后切换。
//! `AccessSize` / `TryAttributeInt` 在 C# 属 Resolution /
//! Arrays partial，此处以唯一命名的本地镜像 `nested_access_size` / `nested_try_attribute_int`
//! 逐字承担其体（属性文本解析），避免与核心将来落地的同名助手签名猜测冲突；核心落地后可切换。
//! 与实例字段查找的上下文参数：C# 调用不带 context，Rust trait 需 `Option<&TypeKey>`，一律传 `None`。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    MachineOpcode, ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, SsaOperation, SsaValueId, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_lowering_session::SemanticLoweringSession;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};
use super::value_image_decoding::ValueImageDecoding;

impl<'a> SemanticLoweringSession<'a> {
    /// 偏移落在某个值类型字段内部时的嵌套访问，比如 `this.locString.mTerm`。
    ///
    /// 值类型字段是内联在宿主对象里的（CLR 与 il2cpp 都如此，不随 Unity 版本或
    /// metadata 版本变），所以宿主的字段表只记下那个字段自己的起点，落在它内部的偏移
    /// 一律查不到，整条访问就只能留成 `store.unknown(v, this, 200)`——读的人既
    /// 看不出写的是哪个字段，也看不出它属于哪个结构体。
    ///
    /// 从偏移往前找最近的字段，若它是值类型、体积又覆盖住这个偏移，就在它的类型里按
    /// 相对偏移再查一层。查不到就不认——宁可留着 intrinsic，也不发一个偏移对不上的字段名。
    ///
    /// 标量访存（宽度取自指令，≤ 8 字节）落在值类型字段的起点、却比字段窄时，读写的是它里面从起点开始、恰好那么宽的那一层：
    /// `ldr s0, [model, #m_Settings]` 是 `model.m_Settings.bloom.intensity`。按 metadata 布局沿 0 号字段一层层往里找，
    /// 叶子宽度对上才换；对不上（8 字节读两个 4 字节字段）就保持原样。
    pub(crate) fn narrow_to_accessed_leaf(
        &self,
        field: &Arc<SemanticExpression>,
        access: i32,
    ) -> Arc<SemanticExpression> {
        self.leaf_at_start(field, access)
            .unwrap_or_else(|| field.clone())
    }

    /// 比开头那个标量叶子还窄的读（`ldrb w8, [x0, #m_Navigation]` 读 40 字节的 Navigation 开头那个 4 字节枚举 m_Mode 的低字节，再 `tbnz w8, #0`）：
    /// 沿 0 号字段走到第一个不是结构体的叶子（枚举停在它自己），叶子比读宽宽时就是那个叶子按读宽截下来的低几个字节（小端），按指令零 / 符号扩展。
    /// 以前停在外层整颗（`(ulong)navigation & 1`，CS0030，Rewired 十二处）。叶子量不出宽度、读宽不比它窄时返回 null。
    pub(crate) fn truncated_leading_scalar(
        &self,
        field: &Arc<SemanticExpression>,
        access: i32,
        signed: bool,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(access, 1 | 2 | 4) {
            return None;
        }
        let lookup = self.nested_lookup()?;

        let mut current = field.clone();
        let mut descended = false;
        for _depth in 0..8 {
            let TypeConstraint::ManagedValue { ty: value_type, .. } = &current.ty else {
                break;
            };
            let is_enum_layout = lookup
                .value_type_instance_fields(value_type, None)
                .is_some_and(|fields| {
                    fields.len() == 1 && fields[0].key.name.as_ref() == "value__"
                });
            if is_enum_layout {
                break;
            }
            let Some(first) = lookup.find_instance_field(value_type, 0, None) else {
                return None;
            };
            let evidence = current.evidence.clone();
            let receiver = current.clone();
            current = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(receiver),
                    is_static: false,
                },
                first.ty.clone(),
                evidence,
            ));
            descended = true;
        }

        let width = Self::field_width(&current.ty, &*lookup)?;
        if !descended
            || width <= access as i64
            || matches!(
                current.ty,
                TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::NativePointer { .. }
            )
        {
            return None;
        }
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("truncate"),
                operand: current.clone(),
            },
            TypeConstraint::Integer {
                width: access * 8,
                signedness: if signed {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                },
                evidence: field.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            field.evidence.clone(),
        )))
    }

    /// 值类型 `whole` 里从起点开始、恰好 `access` 字节宽的那一层字段（沿 0 号字段往里找）。
    /// 找不到（宽度对不上、量不出体积）返回 null。
    pub(crate) fn leaf_at_start(
        &self,
        whole: &Arc<SemanticExpression>,
        access: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if access <= 0 || access > 8 {
            return None;
        }
        let lookup = self.nested_lookup()?;

        let mut current = whole.clone();
        for _depth in 0..8 {
            let TypeConstraint::ManagedValue { ty: value_type, .. } = &current.ty else {
                return None;
            };
            let size = lookup.unboxed_instance_size(value_type, None)?;
            if size <= access {
                return None;
            }
            let first = lookup
                .find_instance_field(value_type, 0, None)
                .or_else(|| Self::union_member_of_width(&*lookup, value_type, 0, access))?;
            let width = Self::field_width(&first.ty, &*lookup)?;
            if width < access as i64 {
                return None;
            }
            let evidence = current.evidence.clone();
            let receiver = current.clone();
            let next = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(receiver),
                    is_static: false,
                },
                first.ty.clone(),
                evidence,
            ));
            if width == access as i64 {
                return Some(next);
            }
            current = next;
        }

        None
    }

    /// 值类型 `whole` 里从 `offset`（未装箱位移）开始、恰好 `access` 字节宽的那一层字段：
    /// 沿布局逐层找罩住这一段的字段，起点对上、宽度对上就是它；它本身是值类型就在里面接着找。跨两个字段、落在标量
    /// 中间、量不出体积时返回 null——宁可留着 intrinsic，也不发一个对不上的字段名。
    pub(crate) fn leaf_at(
        &self,
        whole: &Arc<SemanticExpression>,
        offset: i64,
        access: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if access <= 0 || access > 16 || offset < 0 {
            return None;
        }
        let lookup = self.nested_lookup()?;

        let mut current = whole.clone();
        let mut relative = offset;
        for _depth in 0..8 {
            let TypeConstraint::ManagedValue { ty: value_type, .. } = &current.ty else {
                return None;
            };
            let size = lookup.unboxed_instance_size(value_type, None)?;
            if relative + access as i64 > size as i64 {
                return None;
            }

            // 罩住 relative 的字段：从 relative 往前找最近的字段起点（值类型体积有限，扫一段就够）。
            let mut covering: Option<InstanceFieldBinding> = None;
            let mut start = 0i64;
            let mut probe = relative;
            while probe >= 0 && relative - probe < size as i64 {
                let found = lookup
                    .find_instance_field(value_type, probe, None)
                    .or_else(|| {
                        if probe == relative {
                            Self::union_member_of_width(&*lookup, value_type, probe, access)
                        } else {
                            None
                        }
                    });
                if let Some(found) = found {
                    covering = Some(found);
                    start = probe;
                    break;
                }
                probe -= 1;
            }

            let covering = covering?;
            let width = Self::field_width(&covering.ty, &*lookup)?;
            if relative - start + access as i64 > width {
                return None;
            }
            let evidence = current.evidence.clone();
            let receiver = current.clone();
            let next = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: covering.key.clone(),
                    receiver: Some(receiver),
                    is_static: false,
                },
                covering.ty.clone(),
                evidence,
            ));
            relative -= start;
            if relative == 0 && width == access as i64 {
                return Some(next);
            }
            current = next;
        }

        None
    }

    /// 显式布局的联合在这个偏移上有不止一个字段（Color32 的 int rgba 与 byte r）：宽度正好等于这次访问的那个，唯一时才认。
    fn union_member_of_width(
        lookup: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        offset: i64,
        access: i32,
    ) -> Option<InstanceFieldBinding> {
        let members = lookup.instance_fields_at(owner, offset, None);
        if members.len() < 2 {
            return None;
        }
        let mut matching = members
            .into_iter()
            .filter(|member| Self::field_width(&member.ty, lookup) == Some(access as i64));
        let only = matching.next()?;
        if matching.next().is_some() {
            return None;
        }
        Some(only)
    }

    /// 往值类型字段里写一个整数立即数（字节像，见 `ValueImageDecoding`）：写宽等于值的体积是整颗赋值
    /// `m_Settings = new Settings { excludeSkybox = true }`；比体积窄、又没有恰好那么宽的起点叶子，是只写了前几个字节，
    /// 拆成落在这一段里的各个标量字段的写（`m_Settings.shutterAngle = 270f; m_Settings.sampleCount = 10;`）——
    /// 写成整颗赋值会把没写到的字段一起盖掉。字段跨出写宽、填充非零、位型对不上字段类型时返回 null。
    pub(crate) fn try_value_image_field_store(
        &self,
        operation: &SsaOperation,
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<[SemanticStatement]>> {
        let access = Self::nested_access_size(operation);
        let lookup = self.nested_lookup()?;
        if operation
            .attributes
            .as_ref()
            .is_some_and(|attrs| attrs.contains_key("vector-lane"))
        {
            return None;
        }
        if operation
            .attributes
            .as_ref()
            .is_some_and(|attrs| attrs.get("pair").is_some_and(|v| v.as_ref() == "true"))
        {
            return None;
        }
        let TypeConstraint::ManagedValue {
            ty: target_type, ..
        } = &target.ty
        else {
            return None;
        };
        if !ValueImageDecoding::is_aggregate(target_type, &*lookup, None) {
            return None;
        }
        let size = lookup.unboxed_instance_size(target_type, None)?;
        if !matches!(access, 1 | 2 | 4 | 8) || access > size {
            return None;
        }
        let (image, defined) = ValueImageDecoding::try_image(value)?;
        if defined < access {
            return None;
        }
        let bytes = image.get(..access as usize)?;

        if access == size {
            let whole = ValueImageDecoding::whole(target_type, bytes, &*lookup, None, evidence)?;
            return Some(Arc::from(vec![SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: whole,
                },
                evidence: evidence.clone(),
            }]));
        }

        let leaves = ValueImageDecoding::prefix(target_type, bytes, &*lookup, None, evidence)?;
        if leaves.is_empty() {
            return None;
        }
        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(leaves.len());
        for leaf in leaves.iter() {
            let mut receiver = target.clone();
            for field in leaf.path.iter() {
                receiver = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(receiver),
                        is_static: false,
                    },
                    field.ty.clone(),
                    evidence.clone(),
                ));
            }
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: receiver,
                    value: leaf.value.clone(),
                },
                evidence: evidence.clone(),
            });
        }
        Some(Arc::from(statements))
    }

    /// 这个字段占几个字节。量不出来就没有值，那种情况不做宽度校验。
    ///
    /// 宽度按字节向上取整：bool 记成 1 位的整数，在内存里占 1 字节（`Nullable<T>.hasValue`，`ldrb w0, [x19, #0x20]` 读的就是它）。
    /// 枚举按底层整数的宽度（`enum : byte` 只占 1 字节）。
    fn field_width(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup) -> Option<i64> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some(((width + 7) / 8) as i64),
            TypeConstraint::Float { width, .. } if *width > 0 => Some(((width + 7) / 8) as i64),
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => Some(8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => {
                    Some(((width + 7) / 8) as i64)
                }
                _ => Some(4),
            },
            TypeConstraint::ManagedValue { ty: value, .. } => {
                lookup.unboxed_instance_size(value, None).map(|s| s as i64)
            }
            _ => None,
        }
    }

    /// 这颗值是对象引用加一个非零常量（对象内部某个字段的地址）。
    fn is_interior_reference(&self, value: SsaValueId) -> bool {
        // `definition()` 的返回形状随核心落地（`Option<SsaOperation>` / `Option<&SsaOperation>`）：
        // `.as_ref()` 对两种都给出可解引用到操作的东西。
        let Some(operation) = self.definition(value) else {
            return false;
        };
        if operation.opcode != MachineOpcode::Add || operation.inputs.len() != 2 {
            return false;
        }
        let (left, right) = (operation.inputs[0], operation.inputs[1]);
        let constant_of = |id: SsaValueId| self.source.values.get(&id).and_then(|v| v.constant);
        (constant_of(right).is_some_and(|off| off != 0)
            && matches!(self.value(left).ty, TypeConstraint::ManagedReference { .. }))
            || (constant_of(left).is_some_and(|off| off != 0)
                && matches!(
                    self.value(right).ty,
                    TypeConstraint::ManagedReference { .. }
                ))
    }

    pub(crate) fn try_nested_value_field(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = self.nested_lookup()?;
        let mut displacement = Self::nested_try_attribute_int(operation, "displacement")?;
        if displacement <= 0 {
            return None;
        }
        let receiver_index = Self::nested_try_attribute_int(operation, "addressInput")?;
        if receiver_index < 0 || receiver_index as usize >= operation.inputs.len() {
            return None;
        }
        let receiver_index = receiver_index as usize;

        // klass 指针上的位移是运行时类结构（cctor_finished、static_fields…），它的 `ref T` 定型只是为了 object_new。
        let fields = self.resolvers.fields.as_deref();
        if fields.is_some_and(|f| {
            f.is_runtime_class_pointer(self.source, operation.inputs[receiver_index])
                || f.is_runtime_metadata_pointer(self.source, operation.inputs[receiver_index])
        }) {
            return None;
        }

        // 基址可能是对象内部的偏移指针（`Add` / `Subtract` / 回写 / 各臂同宿主同偏移的 `Phi`）：
        // 先尝试按地址分解折回真正宿主与累计位移（如 `&this.<result>5__2 + 16` → `this + 96` → `this.<result>5__2.PlacedByCategory`）；
        // 拆不回单一宿主但已确认是内部指针时绝不可按它继承的宿主基类型从偏移 0 错解字段。
        let mut address_value_id = operation.inputs[receiver_index];
        let mut decomposed_owner: Option<TypeKey> = None;
        let decomposed = fields.and_then(|f| {
            f.try_decompose_address(self.source, address_value_id, displacement as i32)
        });
        if let Some((host_id, total_offset, owner)) = decomposed {
            if total_offset > 0 {
                address_value_id = host_id;
                displacement = total_offset as i64;
                decomposed_owner = owner;
            } else if self.is_interior_reference(address_value_id)
                || fields.is_some_and(|f| f.is_interior_address(self.source, address_value_id))
            {
                return None;
            }
        } else if self.is_interior_reference(address_value_id)
            || fields.is_some_and(|f| f.is_interior_address(self.source, address_value_id))
        {
            return None;
        }

        let receiver = self.value(address_value_id);
        // 宿主可以是对象，也可以是栈上 / 局部里的结构体（枚举器局部里的 current.value）。
        let owner = decomposed_owner.or_else(|| match &receiver.ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference.clone()),
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value.clone()),
            _ => None,
        })?;
        if ManagedArrayType::is_array(&receiver.ty) {
            // 数组没有实例字段可嵌套，元素访问另有出路；往前探 512 个偏移、每个偏移查一遍
            // 类型表，对一个大帧里成百条元素写就是几分钟。
            return None;
        }

        let owner_is_unboxed_value = matches!(receiver.ty, TypeConstraint::ManagedValue { .. });
        self.try_resolve_nested_value_field(
            &receiver,
            &owner,
            displacement,
            owner_is_unboxed_value,
            &*lookup,
            operation,
            0,
        )
    }

    fn try_resolve_nested_value_field(
        &self,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        displacement: i64,
        owner_is_unboxed_value: bool,
        lookup: &dyn IInstanceFieldLookup,
        operation: &SsaOperation,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        fn candidates_at(
            lookup: &dyn IInstanceFieldLookup,
            ty: &TypeKey,
            off: i64,
        ) -> Vec<InstanceFieldBinding> {
            let multiple = lookup.instance_fields_at(ty, off, None);
            if !multiple.is_empty() {
                return multiple;
            }
            lookup
                .find_instance_field(ty, off, None)
                .into_iter()
                .collect()
        }

        fn field_expr(
            binding: &InstanceFieldBinding,
            receiver: &Arc<SemanticExpression>,
            evidence: &EvidenceSet,
        ) -> Arc<SemanticExpression> {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: binding.key.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                binding.ty.clone(),
                evidence.clone(),
            ))
        }

        if depth >= 8 {
            return None;
        }
        let access = Self::nested_access_size(operation);

        // 先检查完整未装箱字段表（值类型宿主支持任意深度及显式联合布局）。
        if owner_is_unboxed_value
            && let Some(all_fields) = lookup.complete_unboxed_instance_fields(owner, None)
            && !all_fields.is_empty()
        {
            if depth > 0 {
                for (off, binding) in &all_fields {
                    if *off == displacement
                        && (Self::field_width(&binding.ty, lookup).is_none()
                            || access as i64 <= Self::field_width(&binding.ty, lookup).unwrap())
                    {
                        return Some(field_expr(binding, receiver, &operation.evidence));
                    }
                }
            }

            for (off, outer) in &all_fields {
                if *off > displacement || (depth == 0 && *off == displacement) {
                    continue;
                }
                let TypeConstraint::ManagedValue { ty: value_type, .. } = &outer.ty else {
                    continue;
                };
                let Some(size) = lookup.unboxed_instance_size(value_type, None) else {
                    continue;
                };
                if displacement >= off + size as i64 {
                    continue;
                }
                let outer_expr = field_expr(outer, receiver, &operation.evidence);
                if let Some(resolved) = self.try_resolve_nested_value_field(
                    &outer_expr,
                    value_type,
                    displacement - off,
                    true,
                    lookup,
                    operation,
                    depth + 1,
                ) {
                    return Some(resolved);
                }
            }

            return None;
        }

        // 结合 FindInstanceField 与 InstanceFieldsAt（支持 [StructLayout(Explicit)] 显式联合，不会因最近字段不涵盖就过早放弃）。
        if depth > 0 {
            for direct in candidates_at(lookup, owner, displacement) {
                if Self::field_width(&direct.ty, lookup).is_none()
                    || access as i64 <= Self::field_width(&direct.ty, lookup).unwrap()
                {
                    return Some(field_expr(&direct, receiver, &operation.evidence));
                }
            }
        }

        let start_probe = if depth == 0 {
            displacement - 1
        } else {
            displacement
        };
        let mut probe = start_probe;
        while probe >= 0 && displacement - probe <= 512 {
            let candidates = candidates_at(lookup, owner, probe);
            if !candidates.is_empty() {
                for outer in &candidates {
                    let TypeConstraint::ManagedValue { ty: value_type, .. } = &outer.ty else {
                        continue;
                    };
                    let Some(size) = lookup.unboxed_instance_size(value_type, None) else {
                        continue;
                    };
                    if displacement >= probe + size as i64 {
                        continue;
                    }
                    let outer_expr = field_expr(outer, receiver, &operation.evidence);
                    if let Some(resolved) = self.try_resolve_nested_value_field(
                        &outer_expr,
                        value_type,
                        displacement - probe,
                        true,
                        lookup,
                        operation,
                        depth + 1,
                    ) {
                        return Some(resolved);
                    }
                }
            }
            probe -= 1;
        }

        None
    }

    /// C# Resolution partial `AccessSize` 的本地镜像（见文件头 NOTE）：
    /// `size` 属性解析为正数则取之，否则 0。
    fn nested_access_size(operation: &SsaOperation) -> i32 {
        Self::nested_try_attribute_int(operation, "size")
            .filter(|size| *size > 0)
            .map(|size| size as i32)
            .unwrap_or(0)
    }

    /// C# Arrays partial `TryAttributeInt` 的本地镜像（见文件头 NOTE）：带符号整数属性文本。
    fn nested_try_attribute_int(operation: &SsaOperation, name: &str) -> Option<i64> {
        let text = operation.attributes.as_ref()?.get(name)?;
        text.parse::<i64>().ok()
    }

    /// C# `_resolvers.Fields is IInstanceFieldLookup` 的本地等价（Fields 字段是
    /// `Arc<dyn IFieldOffsetResolver>`，适配器同时实现两个 trait，经核心 `fields_adapter` 取）。
    fn nested_lookup(&self) -> Option<Arc<dyn IInstanceFieldLookup>> {
        self.resolvers.fields_adapter()
    }
}
