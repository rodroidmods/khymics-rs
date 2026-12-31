//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathResolver.cs`.
//!
//! 把 `LinearAddress` 按 metadata 布局解释成托管左值：对象字段、数组元素、
//! 元素里的值类型字段、值类型字段里的字段……逐层组合，不认任何指令形状。
//!
//! NOTE(port): C# 的 `lookup is IStaticFieldLookup / IRuntimeStructureFacts /
//! IValueTypePartLookup / IConstructorSignatureLookup / IInlinedGetterLookup`
//! 向下转型在 Rust trait object 下无法做；`new` 经 `IInstanceFieldLookup` 的
//! `*_shared` 访问器从同一适配器自动填满五个注入槽（`FactDbSemanticAdapters`
//! 以 `self_weak` 提供；未绑定时为 None，走 C# 的「转型失败」路径）。
//! `with_statics` / `with_statics_full` 仍可显式覆盖。
//! 签名变更：新增 `resolve_with_failure(...) -> (Option<Arc<…>>, Option<String>)`；
//! 既有 `resolve(...) -> Option<Arc<…>>` 保留为其包装（调用方不见失败码）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, ManagedArrayType, SemanticExpression,
    SemanticExpressionKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::access_path_facts::{AccessPathFacts, same_type};
use super::access_path_typing::AccessPathTyping;
use super::array_addressing::ArrayAddressing;
use super::frame_slot_promotion::FrameSlotPromotion;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::linear_address::LinearAddress;
use super::runtime_structure_facts::IRuntimeStructureFacts;
use super::semantic_resolvers::{
    IConstructorSignatureLookup, IInlinedGetterLookup, IInstanceFieldLookup, IStaticFieldLookup,
    IValueTypePartLookup, InstanceFieldBinding,
};
use super::unknown_memory_proof::UnknownMemoryProof;
use crate::analysis::origins::{OriginScope, RuntimeKind};

#[derive(Clone, Debug)]
pub struct SpanPiece {
    pub offset: i64,
    pub width: i32,
    pub path: Vec<InstanceFieldBinding>,
}

pub struct AccessPathResolver {
    pub lookup: Arc<dyn IInstanceFieldLookup>,
    pub context: Option<TypeKey>,
    /// 写一次局部的定义；二维数组要认出 `len1 = arr.GetLength(1)`。
    pub definition: Option<Arc<dyn Fn(i32) -> Option<Arc<SemanticExpression>>>>,
    /// 方法内观测到的多维数组维数证据（按需延迟计算）。
    pub array_rank_witnesses: Option<Arc<dyn Fn() -> Arc<IndexMap<i32, i32>>>>,
    /// 整颗 ≤16 字节值类型的读：槽是值类型且放得进一次 16 字节访问时算命中。
    pub aggregate: bool,
    /// 这次访存指令的字节宽度（0 = 不知道）。
    pub access_bytes: i32,
    /// 这次解析要一个读写得出值的字段（不是只问位置）。
    pub exact_width: bool,
    /// NOTE(port): C# `lookup as IStaticFieldLookup` 的等价注入点（可选）。
    pub static_lookup: Option<Arc<dyn IStaticFieldLookup>>,
    /// NOTE(port): C# `lookup as IRuntimeStructureFacts` 的等价注入点（可选）。
    pub runtime_facts: Option<Arc<dyn IRuntimeStructureFacts>>,
    /// NOTE(port): C# `lookup is IValueTypePartLookup` 的等价注入点（可选）。
    pub value_type_parts: Option<Arc<dyn IValueTypePartLookup>>,
    /// NOTE(port): C# `lookup as IConstructorSignatureLookup` 的等价注入点（可选）。
    pub constructor_signatures: Option<Arc<dyn IConstructorSignatureLookup>>,
    /// NOTE(port): C# `lookup is IInlinedGetterLookup` 的等价注入点（可选）。
    pub inlined_getters: Option<Arc<dyn IInlinedGetterLookup>>,
    /// 布局查询缓存（同一实例上 `extent_of` / `value_size` 被反复问同一类型）。
    extent_cache:
        std::cell::RefCell<std::collections::HashMap<(TypeKey, String), Option<(i64, i32)>>>,
    size_cache: std::cell::RefCell<std::collections::HashMap<TypeKey, Option<i32>>>,
}

const MAX_NESTING: i32 = 6;

fn int_ty(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn const_expr(value: i64, ty: TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::I64(value),
            written_to_register: false,
        },
        ty,
        evidence: evidence.clone(),
    }
}

fn const_i32_expr(value: i32, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::I32(value),
            written_to_register: false,
        },
        ty: int_ty(32, Signedness::Signed, evidence),
        evidence: evidence.clone(),
    }
}

fn field_arc(
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        },
        ty,
        evidence,
    })
}

fn binary_arc(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence: evidence.clone(),
    })
}

fn make_call(
    method: Option<MethodKey>,
    display_name: &str,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method,
            display_name: Arc::from(display_name),
            receiver,
            arguments: Arc::from(arguments),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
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
        ty,
        evidence: evidence.clone(),
    })
}

fn system_type(name: &str) -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", name)
}

impl AccessPathResolver {
    pub fn new(lookup: Arc<dyn IInstanceFieldLookup>, context: Option<TypeKey>) -> Self {
        // C# 的 `lookup as IStaticFieldLookup / IRuntimeStructureFacts /
        // IValueTypePartLookup / IConstructorSignatureLookup / IInlinedGetterLookup`
        // 下行转型：Rust 经 `IInstanceFieldLookup` 的共享面访问器从同一适配器取，
        // 等价于 C# 直接转型（未绑定时各槽为 None，走转型失败路径）。
        let static_lookup = lookup.static_fields_shared();
        let runtime_facts = lookup.runtime_structure_facts_shared();
        let value_type_parts = lookup.value_type_parts_shared();
        let constructor_signatures = lookup.constructor_signatures_shared();
        let inlined_getters = lookup.inlined_getters_shared();
        Self {
            lookup,
            context,
            definition: None,
            array_rank_witnesses: None,
            aggregate: false,
            access_bytes: 0,
            exact_width: false,
            static_lookup,
            runtime_facts,
            value_type_parts,
            constructor_signatures,
            inlined_getters,
            extent_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
            size_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
        }
    }

    /// 注入 C# 向下转型等价的静态/运行时/HFA 查询（lead 接线用）。
    pub fn with_statics(
        self,
        static_lookup: Option<Arc<dyn IStaticFieldLookup>>,
        runtime_facts: Option<Arc<dyn IRuntimeStructureFacts>>,
        value_type_parts: Option<Arc<dyn IValueTypePartLookup>>,
    ) -> Self {
        self.with_statics_full(static_lookup, runtime_facts, value_type_parts, None, None)
    }

    /// 同 `with_statics`，并注入构造器签名 / 内联 getter 查询（C# 的
    /// `(lookup as IConstructorSignatureLookup)` / `lookup is IInlinedGetterLookup`）。
    pub fn with_statics_full(
        mut self,
        static_lookup: Option<Arc<dyn IStaticFieldLookup>>,
        runtime_facts: Option<Arc<dyn IRuntimeStructureFacts>>,
        value_type_parts: Option<Arc<dyn IValueTypePartLookup>>,
        constructor_signatures: Option<Arc<dyn IConstructorSignatureLookup>>,
        inlined_getters: Option<Arc<dyn IInlinedGetterLookup>>,
    ) -> Self {
        self.static_lookup = static_lookup;
        self.runtime_facts = runtime_facts;
        self.value_type_parts = value_type_parts;
        self.constructor_signatures = constructor_signatures;
        self.inlined_getters = inlined_getters;
        self
    }

    fn definition_of(&self, id: i32) -> Option<Arc<SemanticExpression>> {
        self.definition.as_ref().and_then(|f| f(id))
    }

    fn rank_witnesses(&self) -> Option<Arc<IndexMap<i32, i32>>> {
        self.array_rank_witnesses.as_ref().map(|f| f())
    }

    fn refine_value_element(&self, parsed: &TypeConstraint) -> TypeConstraint {
        ArrayAddressing::refine_value_element(
            parsed,
            Some(self.lookup.as_ref()),
            self.context.as_ref(),
        )
    }

    fn try_element_stride(&self, element: &TypeConstraint) -> Option<i64> {
        ArrayAddressing::try_element_stride(
            element,
            Some(self.lookup.as_ref()),
            self.context.as_ref(),
        )
        .map(|s| s as i64)
    }

    /// 一维、元素是值类型的数组：元素类型与元素宽（按布局）。
    pub fn element_layout(&self, array_type: &TypeConstraint) -> Option<(TypeKey, i64)> {
        if !ManagedArrayType::is_single_dimensional(array_type) {
            return None;
        }
        let parsed = ManagedArrayType::try_element(array_type)?;
        let element = self.refine_value_element(&parsed);
        if let TypeConstraint::ManagedValue { ty: key, .. } = &element {
            let stride = self.try_element_stride(&element)?;
            if stride > 0 {
                return Some((key.clone(), stride));
            }
        }
        None
    }

    fn whole_width(&self, key: &TypeKey) -> bool {
        self.access_bytes > 0 && self.value_size(key) == Some(self.access_bytes)
    }

    fn narrower_than(&self, key: &TypeKey) -> bool {
        self.access_bytes > 0
            && self
                .value_size(key)
                .is_some_and(|size| self.access_bytes < size)
    }

    fn leaf_of_width<'a>(
        &self,
        leaf: Option<&'a SemanticExpression>,
        failure: &mut Option<String>,
    ) -> Option<&'a SemanticExpression> {
        if leaf.is_none() || self.slot_bytes(&leaf.unwrap().ty) == Some(self.access_bytes) {
            return leaf;
        }
        *failure = Some("access-width".to_string());
        None
    }

    /// 槽的字节宽度（标量按位宽、引用 8、值类型按布局）；不知道为 null。
    pub fn slot_width(&self, ty: &TypeConstraint) -> Option<i32> {
        self.slot_bytes(ty)
    }

    fn slot_bytes(&self, ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
                _ => None,
            },
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::FunctionPointer { .. } => Some(8),
            TypeConstraint::ManagedValue { ty: key, .. } => self.value_size(key),
            _ => None,
        }
    }

    fn spills_past_leaf(&self, owner: &TypeKey, offset: i64, leaf: &TypeConstraint) -> bool {
        if !self.exact_width
            || self.access_bytes <= 0
            || (matches!(leaf, TypeConstraint::ManagedValue { .. }) && self.aggregate)
        {
            return false;
        }
        let Some(bytes) = self.slot_bytes(leaf) else {
            return false;
        };
        if bytes >= self.access_bytes {
            return false;
        }
        if self.is_value_owner(owner)
            && let Some(owner_size) = self.value_size(owner)
            && offset + self.access_bytes as i64 > owner_size as i64
        {
            return true;
        }
        for at in offset + bytes as i64..offset + self.access_bytes as i64 {
            if self
                .lookup
                .find_instance_field(owner, at, self.context.as_ref())
                .is_some()
            {
                return true;
            }
        }
        false
    }

    fn fits_slot(&self, slot: &TypeConstraint, access: &TypeConstraint) -> bool {
        if self.aggregate {
            return matches!(slot, TypeConstraint::ManagedValue { ty, .. } if self.value_size(ty).is_some_and(|s| s > 0 && s <= 16));
        }
        if self.access_bytes > 0
            && matches!(
                slot,
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
            )
            && self
                .slot_bytes(slot)
                .is_some_and(|slot_bytes| self.access_bytes < slot_bytes)
        {
            return false;
        }
        AccessPathTyping::fits(slot, access)
    }

    /// 值类型 `owner` 的值 `receiver` 上偏移处的字段（可嵌套）。
    pub fn resolve_value_field(
        &mut self,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let failure = &mut None;
        self.resolve_field(receiver, owner, offset, access, evidence, 1, failure)
    }

    /// 一次读比 byte[] 的元素宽：逐元素拼回去。
    pub fn resolve_merged_bytes(
        &mut self,
        address: &LinearAddress,
        width: i32,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let view = int_ty(8, Signedness::Unsigned, evidence);
        let shift_ty = int_ty(32, Signedness::Signed, evidence);
        let bit_width = width * 8;
        let unsigned_accum = int_ty((32).max(bit_width), Signedness::Unsigned, evidence);
        let result_type = if matches!(ty, TypeConstraint::Integer { width: w, .. } if *w > 0) {
            ty.clone()
        } else {
            int_ty(bit_width, Signedness::Unsigned, evidence)
        };
        let needs_unsigned_cast = width >= 4
            && (width == 8
                || matches!(&result_type, TypeConstraint::Integer { width: w, signedness: Signedness::Unsigned, .. } if *w >= 64));
        let mut merged: Option<Arc<SemanticExpression>> = None;
        for at in 0..width {
            let mut shifted = address.clone();
            shifted.offset = address.offset.wrapping_add(at as i64);
            let element = self.resolve(&shifted, &view, evidence)?;
            if !matches!(
                element.ty,
                TypeConstraint::Integer {
                    width: 8,
                    signedness: Signedness::Unsigned,
                    ..
                }
            ) || !matches!(element.kind, SemanticExpressionKind::ArrayElement { .. })
            {
                return None;
            }
            let mut piece = if width == 8 {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: element.clone(),
                    },
                    ty: int_ty(64, Signedness::Unsigned, evidence),
                    evidence: evidence.clone(),
                })
            } else if needs_unsigned_cast {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: element.clone(),
                    },
                    ty: int_ty(32, Signedness::Unsigned, evidence),
                    evidence: evidence.clone(),
                })
            } else {
                element.clone()
            };
            if at > 0 {
                piece = binary_arc(
                    "<<",
                    piece,
                    Arc::new(const_expr((at * 8) as i64, shift_ty.clone(), evidence)),
                    unsigned_accum.clone(),
                    evidence,
                );
            }
            merged = Some(match merged {
                None => piece,
                Some(prev) => binary_arc("|", prev, piece, unsigned_accum.clone(), evidence),
            });
        }
        let mut merged = merged?;
        if let TypeConstraint::Integer {
            signedness: Signedness::Signed,
            width: target_width,
            ..
        } = ty
        {
            let cast = |expr: Arc<SemanticExpression>, t: TypeConstraint| {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: expr,
                    },
                    ty: t,
                    evidence: evidence.clone(),
                })
            };
            if bit_width < 64 {
                merged = cast(merged, int_ty(bit_width, Signedness::Signed, evidence));
                if *target_width > bit_width {
                    merged = cast(merged, ty.clone());
                }
            } else {
                merged = cast(merged, ty.clone());
            }
        } else if width == 8
            && matches!(
                ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            )
        {
            // 已是 ulong
        } else if bit_width < 32
            && matches!(&result_type, TypeConstraint::Integer { width: w, .. } if *w == bit_width)
        {
            merged = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: merged,
                },
                ty: result_type.clone(),
                evidence: evidence.clone(),
            });
        }
        Some(merged)
    }

    /// 一次读比它落进的那个标量字段窄。
    pub fn resolve_field_interior(
        &mut self,
        address: &LinearAddress,
        width: i32,
        load_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(width, 1 | 2 | 4) {
            return None;
        }
        let saved_bytes = self.access_bytes;
        let saved_exact = self.exact_width;
        self.exact_width = false;
        let result = (|| {
            for back in 0..8i64 {
                for bytes in [2, 4, 8] {
                    if bytes <= width || back + width as i64 > bytes as i64 {
                        continue;
                    }
                    self.access_bytes = bytes;
                    let probe = int_ty(bytes * 8, Signedness::Unknown, evidence);
                    let mut shifted = address.clone();
                    shifted.offset = address.offset.wrapping_sub(back);
                    let field = self.resolve(&shifted, &probe, evidence)?;
                    if !matches!(
                        field.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    ) || self.integral_bytes(&field.ty) != bytes
                    {
                        continue;
                    }
                    let mut source = field.clone();
                    if back > 0 {
                        source = binary_arc(
                            ">>u",
                            field.clone(),
                            Arc::new(const_expr(
                                back * 8,
                                int_ty(32, Signedness::Signed, evidence),
                                evidence,
                            )),
                            int_ty(bytes * 8, Signedness::Unsigned, evidence),
                            evidence,
                        );
                    }
                    let signedness = if matches!(
                        load_type,
                        TypeConstraint::Integer {
                            signedness: Signedness::Signed,
                            ..
                        }
                    ) {
                        Signedness::Signed
                    } else {
                        Signedness::Unsigned
                    };
                    return Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("truncate"),
                            operand: source,
                        },
                        ty: int_ty(width * 8, signedness, evidence),
                        evidence: evidence.clone(),
                    }));
                }
            }
            None
        })();
        self.access_bytes = saved_bytes;
        self.exact_width = saved_exact;
        result
    }

    fn integral_bytes(&self, ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer {
                width,
                is_character: false,
                ..
            } => width / 8,
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } => width / 8,
                _ => 0,
            },
            // NOTE(port): C# 的 `lookup as FactDbSemanticAdapters` IsEnumValue 分支
            // （FactDbSemanticAdapters.cs:576 `IsEnumTypedField`）在 Rust 无槽：
            // 需给本结构加 `pub enum_values: Option<Arc<dyn IEnumValueLookup>>`
            // （trait `fn is_enum_value(&self, ty: &TypeConstraint) -> bool`，
            // 由 FactDbSemanticAdapters 实现）或等价的
            // `SemanticResolverSet` 槽。此处以值类型体积近似
            // （枚举单字段 value__ 时与 C# 一致；非枚举值类型会被误算）。
            TypeConstraint::ManagedValue { ty: key, .. } => self.value_size(key).unwrap_or(0),
            _ => 0,
        }
    }

    /// 左值是数组的 Length（只读）。
    pub fn is_array_length(lvalue: &SemanticExpression) -> bool {
        matches!(&lvalue.kind, SemanticExpressionKind::Field { key, receiver: Some(receiver), .. } if key.name.as_ref() == "Length" && ManagedArrayType::is_array(&receiver.ty))
    }

    /// 左值是只读运行时结构成员（数组 Length、字符串 _stringLength，或方法调用），不可作赋值目标。
    pub fn is_read_only_runtime_member(lvalue: &SemanticExpression) -> bool {
        Self::is_array_length(lvalue)
            || matches!(&lvalue.kind, SemanticExpressionKind::Field { key, receiver: Some(receiver), .. } if key.name.as_ref() == "_stringLength" && matches!(&receiver.ty, TypeConstraint::ManagedReference { ty: Some(k), .. } if k.full_name() == "System.String"))
            || matches!(lvalue.kind, SemanticExpressionKind::Call { .. })
    }

    fn is_whole_value_deref(
        &self,
        base_value: &SemanticExpression,
        value_key: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
    ) -> bool {
        offset == 0
            && matches!(
                base_value.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
            )
            && matches!(access, TypeConstraint::ManagedValue { ty: read_key, .. } if TypeKey::same_definition(read_key, value_key))
            && (self.access_bytes == 0 || self.value_size(value_key) == Some(self.access_bytes))
    }

    /// 值类型未装箱体积；量不到为 null。
    pub fn value_size(&self, key: &TypeKey) -> Option<i32> {
        if let Some(cached) = self.size_cache.borrow().get(key) {
            return *cached;
        }
        let computed = self
            .lookup
            .unboxed_instance_size(key, self.context.as_ref());
        self.size_cache.borrow_mut().insert(key.clone(), computed);
        computed
    }

    /// 值类型 `key` 有没有（顶层）字段压在字节 `[start, end)` 上；字段表量不到时当作有。
    pub fn has_value_field_within(&self, key: &TypeKey, start: i64, end: i64) -> bool {
        match self
            .lookup
            .value_type_instance_fields(key, self.context.as_ref())
        {
            None => true,
            Some(fields) => fields.iter().any(|field| {
                field.offset as i64 <= end
                    && field.offset as i64 + (self.slot_bytes(&field.ty).unwrap_or(1) as i64)
                        > start
            }),
        }
    }

    /// 普通类（不是字符串、不是值类型）：字段偏移按对象布局。
    pub fn is_plain_class(&self, key: &TypeKey) -> bool {
        key.full_name() != "System.String"
            && self.lookup.is_value_type(key, self.context.as_ref()) == Some(false)
    }

    fn constrained_to_class(&self, key: &TypeKey) -> bool {
        self.lookup
            .constraint_class_of(key)
            .is_some_and(|constraint| {
                !(constraint.namespace.as_ref() == "System" && constraint.name.as_ref() == "Enum")
                    && self.is_plain_class(&constraint)
            })
    }

    /// 对象引用 `key` 的字段按哪个类的布局排。
    pub fn object_layout_owner(&self, key: &TypeKey) -> Option<TypeKey> {
        if self.is_plain_class(key) {
            Some(key.clone())
        } else if self.constrained_to_class(key) {
            self.lookup.constraint_class_of(key)
        } else {
            None
        }
    }

    /// 值类型：字段偏移按未装箱布局。
    pub fn is_value_owner(&self, key: &TypeKey) -> bool {
        self.lookup.is_value_type(key, self.context.as_ref()) == Some(true)
    }

    /// 值类型实例方法的 this（`Parameter.Index < 0`）。
    pub fn is_value_this(&self, expression: &SemanticExpression, key: &TypeKey) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
            && self.is_value_owner(key)
    }

    pub fn deref_local(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let Some(defined) = self.definition_of(*id) else {
                break;
            };
            if Arc::ptr_eq(&defined, &current) {
                break;
            }
            current = defined;
        }
        current
    }

    fn for_field_evidence(
        &self,
        evidence: &EvidenceSet,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        field_ty: &TypeConstraint,
        field_name: &str,
    ) -> EvidenceSet {
        UnknownMemoryProof::for_field(
            evidence,
            receiver,
            owner,
            offset,
            field_ty,
            &*self.lookup,
            self.context.as_ref(),
            self.access_width(field_ty),
            Some(field_name),
        )
    }

    fn field_with_proof(
        &self,
        binding: &InstanceFieldBinding,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        field_arc(
            binding.key.clone(),
            Some(receiver.clone()),
            false,
            binding.ty.clone(),
            self.for_field_evidence(
                evidence,
                receiver,
                owner,
                offset,
                &binding.ty,
                &binding.key.name,
            ),
        )
    }

    // ---- Resolve 主体 ----

    pub fn resolve(
        &mut self,
        address: &LinearAddress,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        self.resolve_with_failure(address, access, evidence).0
    }

    /// 同 `resolve`，并给出 C# 的失败原因码（`out string? failure` 的 Rust 等价）。
    pub fn resolve_with_failure(
        &mut self,
        address: &LinearAddress,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> (Option<Arc<SemanticExpression>>, Option<String>) {
        let Some(base_value) = &address.base else {
            let failure = if address.terms.is_empty() {
                "base-missing:constant"
            } else {
                "base-missing"
            };
            return (None, Some(failure.to_string()));
        };
        let base_value = base_value.clone();

        // 来源引擎说基址是静态存储块。
        if let Some(kind) = OriginScope::kind_of(&base_value)
            && kind.runtime == Some(RuntimeKind::StaticStorage)
            && let Some(holder) = &kind.subject
        {
            if !address.terms.is_empty() {
                return (None, Some("static-indexed".to_string()));
            }
            return self.resolve_static(holder, address.offset, access, evidence);
        }

        if !self.aggregate
            && address.terms.is_empty()
            && let Some(dim_length) =
                self.try_resolve_array_bounds_length(&base_value, address.offset, access, evidence)
        {
            return (Some(dim_length), None);
        }

        if !self.aggregate
            && address.terms.is_empty()
            && let Some(reflected) =
                self.try_resolve_class_reflection(&base_value, address.offset, evidence)
        {
            return (Some(reflected), None);
        }

        if address.terms.is_empty()
            && let Some(holder) = self.try_semantic_static_storage_owner(&base_value)
        {
            return self.resolve_static(&holder, address.offset, access, evidence);
        }

        if address.runtime_descriptor_only {
            if address.terms.is_empty()
                && let Some(runtime_tls) =
                    self.try_resolve_thread_static(&base_value, address.offset, access, evidence)
            {
                return (Some(runtime_tls), None);
            }
            return (None, Some("base:runtime-descriptor".to_string()));
        }

        // 防御陈旧使用点类型标注。
        let mut base_value = base_value;
        if let SemanticExpressionKind::Local { id, .. } = &base_value.kind
            && matches!(base_value.ty, TypeConstraint::ManagedReference { .. })
            && let Some(defined) = self.definition_of(*id)
            && matches!(&defined.ty, TypeConstraint::ManagedValue { .. })
            && matches!(defined.kind, SemanticExpressionKind::Field { .. })
        {
            let mut rebased = (*base_value).clone();
            rebased.ty = defined.ty.clone();
            base_value = Arc::new(rebased);
        }

        let failure: Option<String>;
        let mut resolved: Option<Arc<SemanticExpression>> = None;
        match &base_value.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if ManagedArrayType::is_array(&base_value.ty) =>
            {
                let (r, f) = self.resolve_array_inner(&base_value, key, address, access, evidence);
                resolved = r;
                failure = f;
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                if !address.terms.is_empty() {
                    // C# 在此直接 return（不走 ThreadStatic 兜底）。
                    return (None, Some("object-indexed".to_string()));
                }
                if key.full_name() == "System.String" {
                    if !self.aggregate
                        && address.offset
                            == super::runtime_structure_queries::RuntimeStructureQueries::STRING_LENGTH_OFFSET as i64
                        && matches!(
                            access,
                            TypeConstraint::Unknown { .. }
                                | TypeConstraint::Integer { width: 32 | 64, .. }
                        )
                    {
                        return (
                            Some(field_arc(
                                FieldKey::new(key.clone(), "_stringLength"),
                                Some(base_value.clone()),
                                false,
                                int_ty(32, Signedness::Signed, evidence),
                                evidence.clone(),
                            )),
                            None,
                        );
                    }
                    return (None, Some("string-member".to_string()));
                }
                if self.is_value_this(&base_value, key) {
                    if self.is_whole_value_deref(&base_value, key, address.offset, access) {
                        return (Some(base_value.clone()), None);
                    }
                    return self.resolve_field_inner(
                        &base_value,
                        key,
                        address.offset,
                        access,
                        evidence,
                        0,
                    );
                }
                if self.lookup.is_value_type(key, self.context.as_ref()) != Some(false)
                    && !self.constrained_to_class(key)
                {
                    failure = Some("object-kind".to_string());
                } else {
                    let (r, f) = self.resolve_field_inner(
                        &base_value,
                        key,
                        address.offset,
                        access,
                        evidence,
                        0,
                    );
                    resolved = r;
                    failure = f;
                }
            }
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => {
                if !address.terms.is_empty() {
                    return (None, Some("byref-indexed".to_string()));
                }
                if self.lookup.is_value_type(key, self.context.as_ref()) == Some(true) {
                    if self.is_whole_value_deref(&base_value, key, address.offset, access) {
                        return (Some(base_value.clone()), None);
                    }
                    return self.resolve_field_inner(
                        &base_value,
                        key,
                        address.offset,
                        access,
                        evidence,
                        0,
                    );
                }
                if ManagedArrayType::is_array_key(key) {
                    let dereferenced = with_ty(
                        &base_value,
                        TypeConstraint::ManagedReference {
                            ty: Some(key.clone()),
                            evidence: base_value.ty.evidence().clone(),
                        },
                    );
                    return self.resolve_array_inner(&dereferenced, key, address, access, evidence);
                }
                if address.offset > 0
                    && (self.is_plain_class(key) || self.constrained_to_class(key))
                {
                    let dereferenced = with_ty(
                        &base_value,
                        TypeConstraint::ManagedReference {
                            ty: Some(key.clone()),
                            evidence: base_value.ty.evidence().clone(),
                        },
                    );
                    return self.resolve_field_inner(
                        &dereferenced,
                        key,
                        address.offset,
                        access,
                        evidence,
                        0,
                    );
                }
                return (None, Some("byref-kind".to_string()));
            }
            TypeConstraint::ManagedValue { ty: value_key, .. }
                if !ManagedArrayType::is_array_key(value_key)
                    && self.lookup.is_value_type(value_key, self.context.as_ref())
                        == Some(true) =>
            {
                let is_by_val_param = matches!(&base_value.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0)
                    && !super::by_ref_parameter_access_folding::ByRefParameterAccessFolding::is_by_ref(&base_value)
                    && !FullySharedGenericAbi::layout_varies_with_shared_lookup(
                        value_key,
                        Some(&*self.lookup),
                        self.context.as_ref(),
                    );
                if (OriginScope::is_register_held_value(&base_value) || is_by_val_param)
                    && self.value_size(value_key).is_some_and(|s| s > 0 && s <= 16)
                {
                    if let Some(leading) =
                        self.leading_pointer_field(&base_value, value_key, evidence)
                    {
                        let mut shifted = address.clone();
                        shifted.base = Some(leading);
                        return self.resolve_with_failure(&shifted, access, evidence);
                    }
                    return (None, Some("register-value-not-pointer".to_string()));
                }
                if !address.terms.is_empty() {
                    if let Some(fixed) = self.try_resolve_fixed_buffer_indexed(
                        &base_value,
                        value_key,
                        address,
                        access,
                        evidence,
                    ) {
                        return (Some(fixed), None);
                    }
                    return (None, Some("value-indexed".to_string()));
                }
                if self.is_whole_value_deref(&base_value, value_key, address.offset, access) {
                    return (Some(base_value.clone()), None);
                }
                return self.resolve_field_inner(
                    &base_value,
                    value_key,
                    address.offset,
                    access,
                    evidence,
                    0,
                );
            }
            TypeConstraint::ManagedValue {
                ty: array_value_key,
                ..
            } if ManagedArrayType::is_array_key(array_value_key) => {
                let dereferenced = with_ty(
                    &base_value,
                    TypeConstraint::ManagedReference {
                        ty: Some(array_value_key.clone()),
                        evidence: base_value.ty.evidence().clone(),
                    },
                );
                return self.resolve_array_inner(
                    &dereferenced,
                    array_value_key,
                    address,
                    access,
                    evidence,
                );
            }
            TypeConstraint::ManagedValue {
                ty: by_ref_class_key,
                ..
            } if address.terms.is_empty()
                && address.offset > 0
                && matches!(base_value.kind, SemanticExpressionKind::Parameter { .. })
                && super::by_ref_parameter_access_folding::ByRefParameterAccessFolding::is_by_ref(
                    &base_value,
                )
                && (self.is_plain_class(by_ref_class_key)
                    || self.constrained_to_class(by_ref_class_key)) =>
            {
                let dereferenced = with_ty(
                    &base_value,
                    TypeConstraint::ManagedReference {
                        ty: Some(by_ref_class_key.clone()),
                        evidence: base_value.ty.evidence().clone(),
                    },
                );
                return self.resolve_field_inner(
                    &dereferenced,
                    by_ref_class_key,
                    address.offset,
                    access,
                    evidence,
                    0,
                );
            }
            _ => {
                failure = Some("base-type".to_string());
            }
        }

        if let Some(resolved) = resolved {
            return (Some(resolved), failure);
        }

        // ThreadStatic 块只在常规解析未命中时按 TLS 布局尝试。
        if address.terms.is_empty()
            && let Some(thread_static) =
                self.try_resolve_thread_static(&base_value, address.offset, access, evidence)
        {
            return (Some(thread_static), None);
        }

        (None, failure)
    }

    fn try_resolve_array_bounds_length(
        &mut self,
        base_value: &Arc<SemanticExpression>,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if offset < 0
            || offset > ManagedArrayType::BOUNDS_STRIDE as i64 * 32 + 8
            || !matches!(
                access,
                TypeConstraint::Unknown { .. } | TypeConstraint::Integer { width: 32 | 64, .. }
            )
        {
            return None;
        }
        let mut effective_offset = offset;
        let deref = self.deref_local(base_value);
        if offset == 8
            && let SemanticExpressionKind::Call {
                display_name,
                receiver: Some(len_array),
                arguments,
                ..
            } = &deref.kind
            && display_name.as_ref() == "GetLength"
            && !arguments.is_empty()
            && let Some(dim) = AccessPathFacts::try_integer(&arguments[0])
            && (0..32).contains(&dim)
        {
            let i32_ty = int_ty(32, Signedness::Signed, evidence);
            return Some(make_call(
                Some(MethodKey::new(system_type("Array"), "GetLowerBound")),
                "GetLowerBound",
                Some(len_array.clone()),
                vec![const_i32_expr(dim as i32, evidence)],
                i32_ty,
                evidence,
            ));
        }
        let array_opt = self.try_bounds_pointer_load(&deref);
        let array = match array_opt {
            Some(a) => a,
            None => {
                // load(load(bounds, k*16), 8) → bounds[k].lower_bound
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &deref.kind
                else {
                    return None;
                };
                if !(name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
                    || arguments.len() < 2
                {
                    return None;
                }
                let entry_offset = AccessPathFacts::try_integer(&arguments[1])?;
                if entry_offset < 0
                    || entry_offset % ManagedArrayType::BOUNDS_STRIDE as i64 != 0
                    || entry_offset > ManagedArrayType::BOUNDS_STRIDE as i64 * 32
                {
                    return None;
                }
                let entry_base = Arc::new(arguments[0].clone());
                let derefed_base = self.deref_local(&entry_base);
                let Some(array) = self.try_bounds_pointer_load(&derefed_base) else {
                    return None;
                };
                if entry_offset + offset > ManagedArrayType::BOUNDS_STRIDE as i64 * 32 + 8 {
                    return None;
                }
                effective_offset = entry_offset + offset;
                array
            }
        };
        let remainder = effective_offset % ManagedArrayType::BOUNDS_STRIDE as i64;
        let method_name = match remainder {
            0 => "GetLength",
            8 => "GetLowerBound",
            _ => return None,
        };
        let deref_array = self.deref_local(&array);
        let mut rank =
            ManagedArrayType::rank_of(&array.ty).max(ManagedArrayType::rank_of(&deref_array.ty));
        if rank < 2
            && let Some(witnesses) = self.rank_witnesses()
            && !witnesses.is_empty()
        {
            if let SemanticExpressionKind::Local { id, .. } = &array.kind
                && let Some(w1) = witnesses.get(id)
            {
                rank = rank.max(*w1);
            }
            if let SemanticExpressionKind::Local { id, .. } = &deref_array.kind
                && let Some(w2) = witnesses.get(id)
            {
                rank = rank.max(*w2);
            }
        }
        let dimension = (effective_offset / ManagedArrayType::BOUNDS_STRIDE as i64) as i32;
        let is_array =
            ManagedArrayType::is_array(&array.ty) || ManagedArrayType::is_array(&deref_array.ty);
        if rank < 2 && !(is_array && dimension >= 1) {
            return None;
        }
        if dimension >= 32 {
            return None;
        }
        let int32 = int_ty(32, Signedness::Signed, evidence);
        Some(make_call(
            Some(MethodKey::new(system_type("Array"), method_name)),
            method_name,
            Some(array),
            vec![const_i32_expr(dimension, evidence)],
            int32,
            evidence,
        ))
    }

    fn try_bounds_pointer_load(
        &mut self,
        candidate: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &candidate.kind
        else {
            return None;
        };
        if !(name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            || arguments.len() < 2
        {
            return None;
        }
        let bounds_offset = AccessPathFacts::try_integer(&arguments[1])?;
        if bounds_offset != ManagedArrayType::BOUNDS_OFFSET as i64 {
            return None;
        }
        let owner = Arc::new(arguments[0].clone());
        // 防止把 load(load(arr, 16), 16)（bounds[1]）误当成再取一次 bounds。
        let derefed_owner = self.deref_local(&owner);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: n2,
            arguments: a2,
            ..
        } = &derefed_owner.kind
            && (n2.as_ref() == "load.unknown" || n2.as_ref() == "load.compound")
            && a2.len() >= 2
            && AccessPathFacts::try_integer(&a2[1]) == Some(ManagedArrayType::BOUNDS_OFFSET as i64)
        {
            return None;
        }
        Some(owner)
    }

    fn try_resolve_class_reflection(
        &mut self,
        base_value: &Arc<SemanticExpression>,
        offset: i64,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let statics = self.static_lookup.as_ref()?;
        let accessor = if Some(offset) == statics.class_name_displacement() {
            "get_Name"
        } else if Some(offset) == statics.class_namespace_displacement() {
            "get_Namespace"
        } else {
            return None;
        };
        let peeled = self.peel_type_info(base_value)?;
        Some(make_call(
            Some(MethodKey::new(system_type("Type"), accessor)),
            accessor,
            Some(peeled),
            vec![],
            TypeConstraint::ManagedReference {
                ty: Some(system_type("String")),
                evidence: evidence.clone(),
            },
            evidence,
        ))
    }

    fn peel_type_info(
        &mut self,
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = self.deref_local(expression);
        for _ in 0..4 {
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
                && (name.starts_with("metadata.type:") || name.starts_with("typeof:"))
            {
                return Some(current);
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
                && !arguments.is_empty()
                && arguments.len() <= 2
                && (arguments.len() == 1 || AccessPathFacts::try_integer(&arguments[1]) == Some(0))
            {
                let first = Arc::new(arguments[0].clone());
                current = self.deref_local(&first);
                continue;
            }
            break;
        }
        None
    }

    pub fn try_semantic_static_storage_owner(
        &self,
        base_value: &SemanticExpression,
    ) -> Option<TypeKey> {
        // NOTE: C# 用 `&mut self` 的 DerefLocal（经 Definition 展开）；&self 版等价（definition 只读）。
        let sf_off = self.static_lookup.as_ref()?.static_fields_displacement()?;
        let deref = self.deref_local(&Arc::new(base_value.clone()));
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &deref.kind
            && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && arguments.len() >= 2
            && AccessPathFacts::try_integer(&arguments[1]) == Some(sf_off)
        {
            let owner_expr = Arc::new(arguments[0].clone());
            let peeled = self.peel_type_info_static(&owner_expr);
            let target = peeled.unwrap_or_else(|| self.deref_local(&owner_expr));
            return Self::type_info_from_expression(&target);
        }
        None
    }

    fn peel_type_info_static(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = self.deref_local(expression);
        for _ in 0..4 {
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
                && (name.starts_with("metadata.type:") || name.starts_with("typeof:"))
            {
                return Some(current);
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
                && !arguments.is_empty()
                && arguments.len() <= 2
                && (arguments.len() == 1 || AccessPathFacts::try_integer(&arguments[1]) == Some(0))
            {
                let first = Arc::new(arguments[0].clone());
                current = self.deref_local(&first);
                continue;
            }
            break;
        }
        None
    }

    fn type_info_from_expression(expression: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return None;
        };
        if !(name.starts_with("metadata.type:") || name.starts_with("typeof:")) {
            return None;
        }
        let from_type = match &expression.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !key.name.is_empty()
                    && !(key.namespace.as_ref() == "System"
                        && matches!(key.name.as_ref(), "Type" | "RuntimeType" | "Object")) =>
            {
                Some(key.clone())
            }
            TypeConstraint::ManagedValue { ty: key, .. } if !key.name.is_empty() => {
                Some(key.clone())
            }
            _ => None,
        };
        if from_type.is_some() {
            return from_type;
        }
        let prefix_len = if name.starts_with("metadata.type:") {
            "metadata.type:".len()
        } else {
            "typeof:".len()
        };
        let payload = &name[prefix_len..];
        let colon = payload.find(':')?;
        let assembly = &payload[..colon];
        let full = &payload[colon + 1..];
        Self::try_parse_qualified_type(assembly, full)
    }

    fn try_parse_qualified_type(assembly: &str, full: &str) -> Option<TypeKey> {
        if full.is_empty() {
            return None;
        }
        let bytes = full.as_bytes();
        let mut depth: i32 = 0;
        let mut last_top_dot: Option<usize> = None;
        let mut open_angle: Option<usize> = None;
        for (i, &ch) in bytes.iter().enumerate() {
            match ch {
                b'<' => {
                    if depth == 0 && open_angle.is_none() {
                        open_angle = Some(i);
                    }
                    depth += 1;
                }
                b'>' => {
                    if depth > 0 {
                        depth -= 1;
                    }
                }
                b'.' if depth == 0 => last_top_dot = Some(i),
                _ => {}
            }
        }
        let has_trailing_gt = full.ends_with('>');
        let head_end = match open_angle {
            Some(oa) if oa > 0 && has_trailing_gt => oa,
            _ => full.len(),
        };
        let head = &full[..head_end];
        let dot = match last_top_dot {
            Some(d) if d < head.len() => Some(d),
            _ => head.rfind('.'),
        };
        let (ns, type_name) = match dot {
            Some(d) if d > 0 => (&head[..d], &head[d + 1..]),
            _ => ("", head),
        };
        if type_name.is_empty() {
            return None;
        }
        let Some(oa) = open_angle.filter(|&o| o > 0) else {
            return Some(TypeKey::new(assembly, ns, type_name));
        };
        if !has_trailing_gt {
            return Some(TypeKey::new(assembly, ns, type_name));
        }
        let args_text = &full[oa + 1..full.len() - 1];
        let mut args: Vec<TypeKey> = Vec::new();
        let mut start = 0usize;
        let mut depth2: i32 = 0;
        let ab = args_text.as_bytes();
        for i in 0..=ab.len() {
            if i < ab.len() {
                match ab[i] {
                    b'<' => depth2 += 1,
                    b'>' => depth2 -= 1,
                    _ => {}
                }
            }
            if i == ab.len() || (ab[i] == b',' && depth2 == 0) {
                let part = args_text[start..i].trim();
                if !part.is_empty() {
                    let (part_asm, part_name) = match part.find(':') {
                        Some(c) => (&part[..c], &part[c + 1..]),
                        None => ("", part),
                    };
                    if let Some(parsed) = Self::try_parse_qualified_type(part_asm, part_name) {
                        args.push(parsed);
                    }
                }
                start = i + 1;
            }
        }
        Some(TypeKey::with_generic_arguments(
            assembly,
            ns,
            type_name,
            Arc::from(args),
        ))
    }

    fn try_resolve_thread_static(
        &mut self,
        base_value: &Arc<SemanticExpression>,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let statics = self.static_lookup.as_ref()?;
        if offset < 0 {
            return None;
        }
        let deref = self.deref_local(base_value);
        let tls_owner: Option<TypeKey> = match &deref.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                collection_items,
                ..
            } if arguments.is_empty() && members.is_empty() && collection_items.is_empty() => {
                Some(object_type.clone())
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "call.unknown" | "call.indirect" | "object_new"
            ) =>
            {
                let mut found: Option<TypeKey> = None;
                for arg in arguments.iter() {
                    let arg_arc = Arc::new(arg.clone());
                    let peeled = self.peel_type_info_static(&arg_arc);
                    let target = peeled.unwrap_or_else(|| self.deref_local(&arg_arc));
                    if let Some(key) = Self::type_info_from_expression(&target) {
                        found = Some(key);
                        break;
                    }
                }
                found.or_else(|| {
                    if arguments.is_empty()
                        && self.context.as_ref().is_some_and(|c| !c.name.is_empty())
                    {
                        self.context.clone()
                    } else {
                        None
                    }
                })
            }
            _ => None,
        };
        let tls_owner = tls_owner?;
        let field = statics.find_thread_static_field(&tls_owner, offset, self.context.as_ref())?;
        if matches!(field.ty, TypeConstraint::Unknown { .. }) || self.fits_slot(&field.ty, access) {
            Some(field_arc(
                field.key.clone(),
                None,
                true,
                field.ty.clone(),
                evidence.clone(),
            ))
        } else {
            None
        }
    }

    fn leading_pointer_field(
        &self,
        base_value: &Arc<SemanticExpression>,
        value_key: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = base_value.clone();
        let mut owner = value_key.clone();
        for _ in 0..4 {
            let field = self
                .lookup
                .find_instance_field(&owner, 0, self.context.as_ref())?;
            let member = field_arc(
                field.key.clone(),
                Some(current.clone()),
                false,
                field.ty.clone(),
                evidence.clone(),
            );
            match &field.ty {
                TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::NativePointer { .. } => return Some(member),
                TypeConstraint::ManagedValue { ty: inner, .. }
                    if self.lookup.is_value_type(inner, self.context.as_ref()) == Some(true) =>
                {
                    current = member;
                    owner = inner.clone();
                    continue;
                }
                _ => return None,
            }
        }
        None
    }

    fn resolve_static(
        &mut self,
        holder: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> (Option<Arc<SemanticExpression>>, Option<String>) {
        let mut failure = Some("static-field-missing".to_string());
        if offset < 0 || (self.runtime_facts.is_none() && self.static_lookup.is_none()) {
            return (None, failure);
        }
        let context_holder = self.context.clone().unwrap_or_else(|| holder.clone());
        let mut found_binding: Option<InstanceFieldBinding> = None;
        let mut found_start: i64 = -1;
        let complete = self
            .static_lookup
            .as_ref()
            .and_then(|s| s.complete_static_fields(holder));
        if let Some(all_static) = complete.filter(|f| !f.is_empty()) {
            for sf in all_static.iter() {
                if sf.offset as i64 <= offset && sf.offset as i64 > found_start {
                    found_start = sf.offset as i64;
                    found_binding = Some(InstanceFieldBinding {
                        key: sf.key.clone(),
                        ty: sf.ty.clone(),
                    });
                }
            }
        } else {
            for start in (0..=offset).rev() {
                let candidate = self
                    .runtime_facts
                    .as_ref()
                    .and_then(|r| r.static_field_at(holder, start, &context_holder))
                    .or_else(|| {
                        self.static_lookup
                            .as_ref()
                            .and_then(|s| s.find_static_field(holder, start))
                    });
                if let Some(candidate) = candidate {
                    found_start = start;
                    found_binding = Some(candidate);
                    break;
                }
            }
        }
        let Some(found_binding) = found_binding else {
            return (None, failure);
        };
        let storage = field_arc(
            found_binding.key.clone(),
            None,
            true,
            found_binding.ty.clone(),
            evidence.clone(),
        );
        if found_start == offset && self.fits_slot(&found_binding.ty, access) {
            if self.exact_width
                && self.access_bytes > 0
                && !(matches!(found_binding.ty, TypeConstraint::ManagedValue { .. })
                    && self.aggregate)
                && let Some(static_bytes) = self.slot_bytes(&found_binding.ty)
                && static_bytes < self.access_bytes
            {
                for at in found_start + static_bytes as i64..found_start + self.access_bytes as i64
                {
                    let exists = self
                        .runtime_facts
                        .as_ref()
                        .and_then(|r| r.static_field_at(holder, at, &context_holder))
                        .or_else(|| {
                            self.static_lookup
                                .as_ref()
                                .and_then(|s| s.find_static_field(holder, at))
                        })
                        .is_some();
                    if exists {
                        return (None, Some("wider-than-static-field".to_string()));
                    }
                }
            }
            failure = None;
            return (Some(storage), failure);
        }
        if let TypeConstraint::ManagedValue { ty: value_key, .. } = &found_binding.ty
            && self.lookup.is_value_type(value_key, self.context.as_ref()) == Some(true)
        {
            let value_key = value_key.clone();
            return self.resolve_field_inner(
                &storage,
                &value_key,
                offset - found_start,
                access,
                evidence,
                1,
            );
        }
        (None, failure)
    }

    fn resolve_array_inner(
        &mut self,
        array: &Arc<SemanticExpression>,
        array_key: &TypeKey,
        address: &LinearAddress,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> (Option<Arc<SemanticExpression>>, Option<String>) {
        // Il2CppArray.max_length 在 24：读它就是 C# 的 Length。
        if !self.aggregate
            && address.terms.is_empty()
            && address.offset == ManagedArrayType::LENGTH_OFFSET as i64
            && matches!(
                access,
                TypeConstraint::Unknown { .. }
                    | TypeConstraint::Integer { width: 32 | 64, .. }
                    | TypeConstraint::Float { width: 32 | 64, .. }
            )
        {
            return (
                Some(field_arc(
                    FieldKey::new(array_key.clone(), "Length"),
                    Some(array.clone()),
                    false,
                    int_ty(32, Signedness::Signed, evidence),
                    evidence.clone(),
                )),
                None,
            );
        }
        let rank = ManagedArrayType::rank_of(&array.ty);
        if rank >= 2 {
            return self.resolve_multi_dimensional(array, rank, address, access, evidence);
        }
        if !ManagedArrayType::is_single_dimensional(&array.ty) {
            return (None, Some("array-element-unknown".to_string()));
        }
        let parsed_element = match ManagedArrayType::try_element(&array.ty) {
            Some(e) => e,
            None => return (None, Some("array-element-unknown".to_string())),
        };
        let element = self.refine_value_element(&parsed_element);
        let Some(stride) = self.try_element_stride(&element) else {
            return (None, Some("array-element-unknown".to_string()));
        };
        if stride <= 0 {
            return (None, Some("array-element-unknown".to_string()));
        }

        let mut address = address.clone();
        // 下标拆成了几项：每项都是元素宽的整数倍时，下标就是它们按倍数的和。
        if address.terms.len() > 1 {
            if address
                .terms
                .iter()
                .any(|term| term.scale <= 0 || term.scale % stride != 0)
            {
                return (None, Some("array-multi-term".to_string()));
            }
            let mut summed: Option<Arc<SemanticExpression>> = None;
            for term in address.terms.iter() {
                let piece = if term.scale == stride {
                    term.index.clone()
                } else {
                    binary_arc(
                        "*",
                        term.index.clone(),
                        Arc::new(const_expr(
                            term.scale / stride,
                            term.index.ty.clone(),
                            evidence,
                        )),
                        term.index.ty.clone(),
                        evidence,
                    )
                };
                summed = Some(match summed {
                    None => piece,
                    Some(prev) => binary_arc("+", prev, piece.clone(), piece.ty.clone(), evidence),
                });
            }
            let summed = summed.unwrap();
            address.terms = Arc::from(vec![super::linear_address::ScaledTerm::new(summed, stride)]);
        }

        let relative = address.offset - ManagedArrayType::VECTOR_OFFSET as i64;
        let whole_div = relative.div_euclid(stride);
        let mut remainder = relative.rem_euclid(stride);
        let mut whole = whole_div;
        if remainder < 0 {
            whole -= 1;
            remainder += stride;
        }
        let index: Arc<SemanticExpression> = if address.terms.is_empty() {
            if whole < 0 {
                return (None, Some("array-header".to_string()));
            }
            Arc::new(const_i32_expr(whole as i32, evidence))
        } else {
            let term = &address.terms[0];
            if term.scale != stride {
                return (None, Some("array-stride".to_string()));
            }
            if whole == 0 {
                term.index.clone()
            } else {
                binary_arc(
                    if whole > 0 { "+" } else { "-" },
                    term.index.clone(),
                    Arc::new(const_expr(whole.abs(), term.index.ty.clone(), evidence)),
                    term.index.ty.clone(),
                    evidence,
                )
            }
        };
        let item = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: array.clone(),
                index,
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            ty: element.clone(),
            evidence: evidence.clone(),
        });
        if !self.aggregate
            && self.access_bytes > 0
            && let Some(element_bytes) = self.slot_bytes(&element)
            && self.access_bytes > element_bytes
        {
            return (None, Some("array-access-width".to_string()));
        }
        if remainder == 0 && self.fits_slot(&element, access) {
            return (Some(item), None);
        }
        if let TypeConstraint::ManagedValue { ty: value_type, .. } = &element
            && (remainder != 0 || !matches!(access, TypeConstraint::Unknown { .. }))
        {
            let value_type = value_type.clone();
            return self.resolve_field_inner(&item, &value_type, remainder, access, evidence, 1);
        }
        if let TypeConstraint::ManagedValue { ty: narrowed, .. } = &element
            && self.narrower_than(narrowed)
        {
            let narrowed = narrowed.clone();
            let (r, mut f) = self.resolve_field_inner(&item, &narrowed, 0, access, evidence, 1);
            let leaf = self.leaf_of_width(r.as_deref(), &mut f);
            return (leaf.map(|e| Arc::new(e.clone())), f);
        }
        if let TypeConstraint::ManagedValue { ty: entire, .. } = &element
            && remainder == 0
            && self.whole_width(entire)
        {
            return (Some(item), None);
        }
        let failure = if remainder == 0 {
            "array-access-type"
        } else {
            "array-interior"
        };
        (None, Some(failure.to_string()))
    }

    fn resolve_multi_dimensional(
        &mut self,
        array: &Arc<SemanticExpression>,
        rank: i32,
        address: &LinearAddress,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> (Option<Arc<SemanticExpression>>, Option<String>) {
        let parsed = match ManagedArrayType::try_element(&array.ty) {
            Some(e) => e,
            None => return (None, Some("array2d-element-unknown".to_string())),
        };
        let element = self.refine_value_element(&parsed);
        let Some(stride) = self.try_element_stride(&element) else {
            return (None, Some("array2d-element-unknown".to_string()));
        };
        if stride <= 0 {
            return (None, Some("array2d-element-unknown".to_string()));
        }
        let relative = address.offset - ManagedArrayType::VECTOR_OFFSET as i64;
        let mut whole = relative.div_euclid(stride);
        let mut within = relative.rem_euclid(stride);
        if within < 0 {
            whole -= 1;
            within += stride;
        }
        if (address.terms.is_empty() && whole < 0)
            || (within != 0 && !matches!(element, TypeConstraint::ManagedValue { .. }))
        {
            return (None, Some("array2d-offset".to_string()));
        }
        let mut dim_terms: Vec<Vec<(Option<Arc<SemanticExpression>>, i64)>> =
            vec![Vec::new(); rank as usize];
        for term in address.terms.iter() {
            if term.scale % stride != 0 {
                return (None, Some("array2d-stride".to_string()));
            }
            let count = term.scale / stride;
            if !self.classify_multi_dim_term(
                &term.index,
                count,
                array,
                rank,
                &mut dim_terms,
                evidence,
                0,
            ) {
                return (None, Some("array2d-dim-factor".to_string()));
            }
        }
        let mut dims: Vec<Arc<SemanticExpression>> = Vec::new();
        for d in 0..rank {
            let constant = if d == rank - 1 { whole } else { 0 };
            dims.push(Self::sum_parts(&dim_terms[d as usize], constant, evidence));
        }
        let first = dims[0].clone();
        let second = dims[1].clone();
        let extra: Vec<SemanticExpression> = dims.iter().skip(2).map(|d| (**d).clone()).collect();
        let item = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: array.clone(),
                index: first,
                second: Some(second),
                extra_indices: Arc::from(extra),
            },
            ty: element.clone(),
            evidence: evidence.clone(),
        });
        if !self.aggregate
            && self.access_bytes > 0
            && let Some(rect_bytes) = self.slot_bytes(&element)
            && self.access_bytes > rect_bytes
        {
            return (None, Some("array2d-access-width".to_string()));
        }
        if within == 0 && self.fits_slot(&element, access) {
            return (Some(item), None);
        }
        if let TypeConstraint::ManagedValue { ty: value_type, .. } = &element
            && (within != 0 || !matches!(access, TypeConstraint::Unknown { .. }))
        {
            let value_type = value_type.clone();
            return self.resolve_field_inner(&item, &value_type, within, access, evidence, 1);
        }
        if let TypeConstraint::ManagedValue { ty: narrowed, .. } = &element
            && self.narrower_than(narrowed)
        {
            let narrowed = narrowed.clone();
            let (r, mut f) = self.resolve_field_inner(&item, &narrowed, 0, access, evidence, 1);
            let leaf = self.leaf_of_width(r.as_deref(), &mut f);
            return (leaf.map(|e| Arc::new(e.clone())), f);
        }
        if let TypeConstraint::ManagedValue { ty: entire, .. } = &element
            && within == 0
            && self.whole_width(entire)
        {
            return (Some(item), None);
        }
        let failure = if within == 0 {
            "array2d-access-type"
        } else {
            "array2d-interior"
        };
        (None, Some(failure.to_string()))
    }

    fn classify_multi_dim_term(
        &mut self,
        expr: &Arc<SemanticExpression>,
        count: i64,
        array: &Arc<SemanticExpression>,
        rank: i32,
        dim_terms: &mut [Vec<(Option<Arc<SemanticExpression>>, i64)>],
        evidence: &EvidenceSet,
        depth: i32,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let unwrapped = self.unwrap_index_definition(expr);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &unwrapped.kind
            && matches!(operator.as_ref(), "+" | "-")
        {
            let right_count = if operator.as_ref() == "-" {
                -count
            } else {
                count
            };
            return self.classify_multi_dim_term(
                left,
                count,
                array,
                rank,
                dim_terms,
                evidence,
                depth + 1,
            ) && self.classify_multi_dim_term(
                right,
                right_count,
                array,
                rank,
                dim_terms,
                evidence,
                depth + 1,
            );
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &unwrapped.kind
            && operator.as_ref() == "*"
            && !self.classify_product_factor(
                left, right, count, array, rank, dim_terms, evidence, depth,
            )
        {
            // fallthrough to flatten path below (both sum sides try inside helper; if helper
            // returns false because neither side is a sum, flatten handles it)
            if !(matches!(&self.unwrap_index_definition(left).kind, SemanticExpressionKind::Binary { operator: o, .. } if matches!(o.as_ref(), "+" | "-"))
                || matches!(&self.unwrap_index_definition(right).kind, SemanticExpressionKind::Binary { operator: o, .. } if matches!(o.as_ref(), "+" | "-")))
            {
                // not a sum-expansion shape: flatten below
            } else {
                return false;
            }
        }
        let mut factors: Vec<Arc<SemanticExpression>> = Vec::new();
        self.flatten_product(&unwrapped, &mut factors, 0);
        let mut seen_dims: HashSet<i32> = HashSet::new();
        let mut remainder: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut factor_const: i64 = 1;
        for factor in &factors {
            if let Some(dim) = self.try_dimension_length(factor, array, rank)
                && dim >= 1
                && seen_dims.insert(dim)
            {
                continue;
            }
            if let Some(c) = AccessPathFacts::try_integer(factor) {
                factor_const = factor_const.wrapping_mul(c);
                continue;
            }
            remainder.push(factor.clone());
        }
        let target_dim = rank - 1 - seen_dims.len() as i32;
        if target_dim < 0 {
            return false;
        }
        for needed in target_dim + 1..rank {
            if !seen_dims.contains(&needed) {
                return false;
            }
        }
        let combined = match remainder.len() {
            0 => None,
            1 => Some(remainder[0].clone()),
            _ => {
                let mut acc = remainder[0].clone();
                for r in &remainder[1..] {
                    let acc_ty = acc.ty.clone();
                    acc = binary_arc("*", acc, r.clone(), acc_ty, evidence);
                }
                Some(acc)
            }
        };
        dim_terms[target_dim as usize].push((combined, count.wrapping_mul(factor_const)));
        true
    }

    /// 乘法一侧是和时展开（C# ClassifyMultiDimTerm 的 `*` 分支）；非和形状返回 false 让扁平化接手。
    fn classify_product_factor(
        &mut self,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        count: i64,
        array: &Arc<SemanticExpression>,
        rank: i32,
        dim_terms: &mut [Vec<(Option<Arc<SemanticExpression>>, i64)>],
        evidence: &EvidenceSet,
        depth: i32,
    ) -> bool {
        let unwrapped_left = self.unwrap_index_definition(left);
        if let SemanticExpressionKind::Binary {
            operator,
            left: lsum_left,
            right: lsum_right,
        } = &unwrapped_left.kind
            && matches!(operator.as_ref(), "+" | "-")
        {
            let right_count = if operator.as_ref() == "-" {
                -count
            } else {
                count
            };
            let a = binary_arc(
                "*",
                lsum_left.clone(),
                right.clone(),
                lsum_left.ty.clone(),
                evidence,
            );
            let b = binary_arc(
                "*",
                lsum_right.clone(),
                right.clone(),
                lsum_right.ty.clone(),
                evidence,
            );
            return self.classify_multi_dim_term(
                &a,
                count,
                array,
                rank,
                dim_terms,
                evidence,
                depth + 1,
            ) && self.classify_multi_dim_term(
                &b,
                right_count,
                array,
                rank,
                dim_terms,
                evidence,
                depth + 1,
            );
        }
        let unwrapped_right = self.unwrap_index_definition(right);
        if let SemanticExpressionKind::Binary {
            operator,
            left: rsum_left,
            right: rsum_right,
        } = &unwrapped_right.kind
            && matches!(operator.as_ref(), "+" | "-")
        {
            let right_count = if operator.as_ref() == "-" {
                -count
            } else {
                count
            };
            let a = binary_arc(
                "*",
                left.clone(),
                rsum_left.clone(),
                left.ty.clone(),
                evidence,
            );
            let b = binary_arc(
                "*",
                left.clone(),
                rsum_right.clone(),
                left.ty.clone(),
                evidence,
            );
            return self.classify_multi_dim_term(
                &a,
                count,
                array,
                rank,
                dim_terms,
                evidence,
                depth + 1,
            ) && self.classify_multi_dim_term(
                &b,
                right_count,
                array,
                rank,
                dim_terms,
                evidence,
                depth + 1,
            );
        }
        false
    }

    fn unwrap_index_definition(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..4 {
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && matches!(
                    operator.as_ref(),
                    "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
                )
            {
                current = operand.clone();
                continue;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(defined) = self.definition_of(*id)
                && !Arc::ptr_eq(&defined, &current)
                && (matches!(&defined.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "*" | "+" | "-"))
                    || matches!(&defined.kind, SemanticExpressionKind::Call { display_name, .. } if display_name.as_ref() == "GetLength")
                    || matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                    || matches!(&defined.kind, SemanticExpressionKind::Unary { operator, .. } if matches!(operator.as_ref(), "sign_extend" | "zero_extend" | "int_convert" | "uint_convert")))
            {
                current = defined;
                continue;
            }
            break;
        }
        current
    }

    fn flatten_product(
        &self,
        expression: &Arc<SemanticExpression>,
        factors: &mut Vec<Arc<SemanticExpression>>,
        depth: i32,
    ) {
        if depth > 8 {
            factors.push(expression.clone());
            return;
        }
        let unwrapped = self.unwrap_index_definition(expression);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &unwrapped.kind
            && operator.as_ref() == "*"
        {
            self.flatten_product(left, factors, depth + 1);
            self.flatten_product(right, factors, depth + 1);
            return;
        }
        factors.push(expression.clone());
    }

    fn try_dimension_length(
        &self,
        expression: &Arc<SemanticExpression>,
        array: &Arc<SemanticExpression>,
        rank: i32,
    ) -> Option<i32> {
        let expression = self.unwrap_index_definition(expression);
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &expression.kind
            && display_name.as_ref() == "GetLength"
            && !arguments.is_empty()
            && let Some(which) = AccessPathFacts::try_integer(&arguments[0])
            && which >= 0
            && which < rank as i64
            && AccessPathFacts::same_value(receiver, array)
        {
            return Some(which as i32);
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && arguments.len() >= 1
            && arguments.len() <= 2
        {
            let length_offset = if arguments.len() == 2 {
                AccessPathFacts::try_integer(&arguments[1]).unwrap_or(0)
            } else {
                0
            };
            if length_offset >= 0 && length_offset % ManagedArrayType::BOUNDS_STRIDE as i64 == 0 {
                let dim = length_offset / ManagedArrayType::BOUNDS_STRIDE as i64;
                if dim < rank as i64 {
                    let bounds_expr = Arc::new(arguments[0].clone());
                    let bounds = match &bounds_expr.kind {
                        SemanticExpressionKind::Local { id, .. } => self
                            .definition_of(*id)
                            .unwrap_or_else(|| bounds_expr.clone()),
                        _ => bounds_expr.clone(),
                    };
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name: bn,
                        arguments: ba,
                        ..
                    } = &bounds.kind
                        && (bn.as_ref() == "load.unknown" || bn.as_ref() == "load.compound")
                        && ba.len() >= 2
                        && AccessPathFacts::try_integer(&ba[1])
                            == Some(ManagedArrayType::BOUNDS_OFFSET as i64)
                    {
                        let owner = Arc::new(ba[0].clone());
                        if AccessPathFacts::same_value(&owner, array) {
                            return Some(dim as i32);
                        }
                    }
                }
            }
        }
        None
    }

    fn sum_parts(
        parts: &[(Option<Arc<SemanticExpression>>, i64)],
        constant: i64,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let int32 = int_ty(32, Signedness::Signed, evidence);
        let mut constant = constant;
        let mut total: Option<Arc<SemanticExpression>> = None;
        for (factor, count) in parts {
            let Some(factor) = factor else {
                constant = constant.wrapping_add(*count);
                continue;
            };
            let part = if *count == 1 {
                factor.clone()
            } else {
                binary_arc(
                    "*",
                    factor.clone(),
                    Arc::new(const_expr(*count, int32.clone(), evidence)),
                    int32.clone(),
                    evidence,
                )
            };
            total = Some(match total {
                None => part,
                Some(prev) => binary_arc("+", prev, part, int32.clone(), evidence),
            });
        }
        match total {
            None => Arc::new(const_expr(constant, int32.clone(), evidence)),
            Some(total) => {
                if constant == 0 {
                    total
                } else {
                    binary_arc(
                        "+",
                        total,
                        Arc::new(const_expr(constant, int32.clone(), evidence)),
                        int32,
                        evidence,
                    )
                }
            }
        }
    }

    pub fn offset_of_field(&self, owner: &TypeKey, field: &FieldKey) -> Option<i64> {
        let object_offset = if !self.is_value_owner(owner) {
            self.lookup
                .instance_field_offset_for(owner, field, self.context.as_ref())
                .or_else(|| self.lookup.instance_field_offset(field))
        } else {
            None
        };
        object_offset.or_else(|| self.offset_of_name(owner, &field.name))
    }

    pub fn offset_of_name(&self, owner: &TypeKey, name: &str) -> Option<i64> {
        if !self.is_value_owner(owner)
            && let Some(object_offset) = self.lookup.instance_field_offset_for(
                owner,
                &FieldKey::new(owner.clone(), name),
                self.context.as_ref(),
            )
        {
            return Some(object_offset);
        }
        let size = self.value_size(owner)?;
        for offset in 0..size as i64 {
            if let Some(binding) =
                self.lookup
                    .find_instance_field(owner, offset, self.context.as_ref())
                && binding.key.name.as_ref() == name
            {
                return Some(offset);
            }
            if self
                .lookup
                .instance_fields_at(owner, offset, self.context.as_ref())
                .iter()
                .any(|member| member.key.name.as_ref() == name)
            {
                return Some(offset);
            }
        }
        None
    }

    pub fn extent_of(&self, owner: &TypeKey, name: &str) -> Option<(i64, i32)> {
        let key = (owner.clone(), name.to_string());
        if let Some(cached) = self.extent_cache.borrow().get(&key) {
            return *cached;
        }
        let computed = self.extent_of_uncached(owner, name);
        self.extent_cache.borrow_mut().insert(key, computed);
        computed
    }

    fn extent_of_uncached(&self, owner: &TypeKey, name: &str) -> Option<(i64, i32)> {
        let size = self.value_size(owner)?;
        for offset in 0..size as i64 {
            let binding =
                match self
                    .lookup
                    .find_instance_field(owner, offset, self.context.as_ref())
                {
                    Some(sole) if sole.key.name.as_ref() == name => Some(sole),
                    _ => self
                        .lookup
                        .instance_fields_at(owner, offset, self.context.as_ref())
                        .into_iter()
                        .find(|member| member.key.name.as_ref() == name),
                };
            let Some(binding) = binding else {
                continue;
            };
            let width = match &binding.ty {
                TypeConstraint::ManagedValue { ty: inner, .. } => self.value_size(inner),
                _ => FrameSlotPromotion::width(&binding.ty),
            };
            return width.filter(|w| *w > 0).map(|w| (offset, w));
        }
        None
    }

    fn field_width_of(&self, binding: &InstanceFieldBinding) -> Option<i32> {
        match &binding.ty {
            TypeConstraint::ManagedValue { ty: inner, .. } => self.value_size(inner),
            _ => FrameSlotPromotion::width(&binding.ty),
        }
    }

    pub fn fields_in_span(
        &self,
        owner: &TypeKey,
        start: i64,
        width: i32,
    ) -> Option<Vec<InstanceFieldBinding>> {
        let size = self.value_size(owner)?;
        let mut fields = Vec::new();
        let end = start + width as i64;
        let mut cursor = start;
        while cursor < end && cursor < size as i64 {
            if let Some(binding) =
                self.lookup
                    .find_instance_field(owner, cursor, self.context.as_ref())
            {
                let known = self.field_width_of(&binding);
                if !known.is_some_and(|k| k > 0) || cursor + known.unwrap() as i64 > end {
                    return None;
                }
                cursor += known.unwrap() as i64;
                fields.push(binding);
                continue;
            }
            if self
                .lookup
                .find_enclosing_value_field(owner, cursor, self.context.as_ref())
                .is_some()
            {
                return None;
            }
            cursor += 1;
        }
        if fields.is_empty() {
            None
        } else {
            Some(fields)
        }
    }

    pub fn leaves_in_span(
        &mut self,
        owner: &TypeKey,
        start: i64,
        width: i32,
    ) -> Option<Vec<Vec<InstanceFieldBinding>>> {
        self.pieces_in_span(owner, start, width, 0)
            .map(|pieces| pieces.into_iter().map(|p| p.path).collect())
    }

    pub fn find_field_covering(
        &self,
        owner: &TypeKey,
        offset: i64,
    ) -> Option<(InstanceFieldBinding, i64, i32)> {
        if let Some(direct) = self
            .lookup
            .find_instance_field(owner, offset, self.context.as_ref())
        {
            let width = self.field_width_of(&direct);
            return width.filter(|w| *w > 0).map(|w| (direct, offset, w));
        }
        if let Some((enclosing_field, enclosing_start)) =
            self.lookup
                .find_enclosing_value_field(owner, offset, self.context.as_ref())
            && let TypeConstraint::ManagedValue { ty: enclosing, .. } = &enclosing_field.ty
            && let Some(enclosing_width) = self.value_size(enclosing)
            && enclosing_width > 0
        {
            return Some((enclosing_field, enclosing_start, enclosing_width));
        }
        for probe in (offset - 16..offset).rev() {
            if probe < 0 {
                continue;
            }
            if let Some(before) =
                self.lookup
                    .find_instance_field(owner, probe, self.context.as_ref())
            {
                let width = self.field_width_of(&before);
                if width.is_some_and(|w| w > 0 && probe + w as i64 > offset) {
                    return Some((before, probe, width.unwrap()));
                }
                break;
            }
        }
        None
    }

    pub fn is_padding(&self, owner: &TypeKey, start: i64, end: i64) -> bool {
        if self.is_value_owner(owner)
            && let Some(size) = self.value_size(owner)
            && end > size as i64
        {
            return false;
        }
        for offset in start..end {
            if self
                .lookup
                .find_instance_field(owner, offset, self.context.as_ref())
                .is_some()
                || !self
                    .lookup
                    .instance_fields_at(owner, offset, self.context.as_ref())
                    .is_empty()
                || self
                    .lookup
                    .find_enclosing_value_field(owner, offset, self.context.as_ref())
                    .is_some()
            {
                return false;
            }
        }
        true
    }

    pub fn used_extent(&self, owner: &TypeKey) -> i64 {
        let Some(size) = self.value_size(owner).filter(|s| *s > 0) else {
            return i64::MAX;
        };
        for offset in (0..size as i64).rev() {
            if let Some(binding) =
                self.lookup
                    .find_instance_field(owner, offset, self.context.as_ref())
            {
                let width: i64 = match &binding.ty {
                    TypeConstraint::ManagedValue { ty: inner, .. } => self.used_extent(inner),
                    _ => FrameSlotPromotion::width(&binding.ty)
                        .map(|w| w as i64)
                        .unwrap_or(i64::MAX),
                };
                return if width == i64::MAX {
                    width
                } else {
                    offset + width
                };
            }
        }
        size as i64
    }

    pub fn pieces_in_span(
        &mut self,
        owner: &TypeKey,
        start: i64,
        width: i32,
        depth: i32,
    ) -> Option<Vec<SpanPiece>> {
        if depth > MAX_NESTING || width <= 0 {
            return None;
        }
        let known_size = self
            .value_size(owner)
            .or_else(|| self.homogeneous_float_size(owner));
        let unknown_class_size = known_size.is_none() && depth == 0 && !self.is_value_owner(owner);
        if known_size.is_none() && !unknown_class_size {
            return None;
        }
        let size = known_size.map(|s| s as i64).unwrap_or(start + width as i64);
        if let Some(value_limit) = known_size
            && start > 0
            && start + width as i64 > value_limit as i64
        {
            return None;
        }
        for probe in (start - 16..start).rev() {
            if probe < 0 {
                continue;
            }
            if let Some(before) =
                self.lookup
                    .find_instance_field(owner, probe, self.context.as_ref())
            {
                if !matches!(before.ty, TypeConstraint::ManagedValue { .. })
                    && let Some(before_width) = FrameSlotPromotion::width(&before.ty)
                    && probe + before_width as i64 > start
                {
                    return None;
                }
                break;
            }
        }
        let mut pieces: Vec<SpanPiece> = Vec::new();
        let end = start + width as i64;
        let mut union_end = start;
        let mut last_piece_end = start;
        let mut cursor = start;
        while cursor < end && cursor < size {
            let mut member = self
                .lookup
                .find_instance_field(owner, cursor, self.context.as_ref());
            if member.is_none()
                && (depth > 0 || self.is_value_owner(owner))
                && cursor >= 0
                && cursor % 4 == 0
                && let Some(parts) = &self.value_type_parts
                && let Some(hfa) = parts.find_instance_field_by_layout_index(
                    owner,
                    (cursor / 4) as i32,
                    self.context.as_ref(),
                )
                && matches!(hfa.ty, TypeConstraint::Float { width: 32, .. })
            {
                member = Some(hfa);
            }
            if member.is_none() {
                let overlapping =
                    self.lookup
                        .instance_fields_at(owner, cursor, self.context.as_ref());
                if !overlapping.is_empty() {
                    let mut widths: Vec<(InstanceFieldBinding, i32)> = Vec::new();
                    for field in &overlapping {
                        let w = match &field.ty {
                            TypeConstraint::ManagedValue { ty: inner, .. } => {
                                self.value_size(inner)
                            }
                            _ => FrameSlotPromotion::width(&field.ty),
                        };
                        match w {
                            Some(w) if w > 0 => widths.push((field.clone(), w)),
                            _ => return None,
                        }
                    }
                    union_end = union_end
                        .max(cursor + widths.iter().map(|(_, w)| *w as i64).max().unwrap_or(0));
                    let chosen = widths
                        .iter()
                        .filter(|(_, w)| cursor + *w as i64 <= end)
                        .min_by_key(|(_, w)| *w)
                        .map(|(f, _)| f.clone());
                    match chosen {
                        Some(c) => member = Some(c),
                        None => return None,
                    }
                }
            }
            if let Some(binding) = member {
                let field_width = match &binding.ty {
                    TypeConstraint::ManagedValue { ty: inner, .. } => self
                        .value_size(inner)
                        .or_else(|| self.homogeneous_float_size(inner)),
                    _ => FrameSlotPromotion::width(&binding.ty),
                };
                let Some(known) = field_width.filter(|w| *w > 0) else {
                    return None;
                };
                if cursor + known as i64 <= end
                    || matches!(&binding.ty, TypeConstraint::ManagedValue { ty: padded, .. } if { let u = self.used_extent(padded); u < i64::MAX && cursor + u <= end })
                {
                    pieces.push(SpanPiece {
                        offset: cursor,
                        width: known,
                        path: vec![binding],
                    });
                    cursor += known as i64;
                    last_piece_end = cursor;
                    continue;
                }
                let TypeConstraint::ManagedValue { ty: nested, .. } = &binding.ty else {
                    return None;
                };
                let nested = nested.clone();
                let Some(partial) =
                    self.pieces_in_span(&nested, 0, (end - cursor) as i32, depth + 1)
                else {
                    return None;
                };
                let at = cursor;
                for piece in partial {
                    let mut path = vec![binding.clone()];
                    path.extend(piece.path.iter().cloned());
                    pieces.push(SpanPiece {
                        offset: at + piece.offset,
                        width: piece.width,
                        path,
                    });
                }
                cursor = end;
                last_piece_end = end;
                continue;
            }
            if let Some((container, field_start)) =
                self.lookup
                    .find_enclosing_value_field(owner, cursor, self.context.as_ref())
                && let TypeConstraint::ManagedValue { ty: enclosing, .. } = &container.ty
            {
                let enclosing = enclosing.clone();
                let Some(enclosing_size) = self.value_size(&enclosing) else {
                    return None;
                };
                if enclosing_size <= 0 {
                    return None;
                }
                let inner_width = (end.min(field_start + enclosing_size as i64) - cursor) as i32;
                let Some(inner) =
                    self.pieces_in_span(&enclosing, cursor - field_start, inner_width, depth + 1)
                else {
                    return None;
                };
                for piece in inner {
                    let mut path = vec![container.clone()];
                    path.extend(piece.path.iter().cloned());
                    pieces.push(SpanPiece {
                        offset: field_start + piece.offset,
                        width: piece.width,
                        path,
                    });
                }
                cursor = end.min(field_start + enclosing_size as i64);
                last_piece_end = cursor;
                continue;
            }
            if cursor < union_end {
                return None;
            }
            cursor += 1;
        }
        if pieces.is_empty() {
            return None;
        }
        if unknown_class_size && end - last_piece_end >= 4 {
            return None;
        }
        Some(pieces)
    }

    fn homogeneous_float_size(&self, owner: &TypeKey) -> Option<i32> {
        let parts = self.value_type_parts.as_ref()?;
        let mut count = 0;
        while count < 4 {
            match parts.find_instance_field_by_layout_index(owner, count, self.context.as_ref()) {
                Some(b) if matches!(b.ty, TypeConstraint::Float { width: 32, .. }) => count += 1,
                _ => break,
            }
        }
        if count > 0 { Some(count * 4) } else { None }
    }

    pub fn static_pieces_in_span(
        &mut self,
        owner: &TypeKey,
        start: i64,
        width: i32,
    ) -> Option<Vec<SpanPiece>> {
        if width <= 0 || start < 0 {
            return None;
        }
        let statics = self.static_lookup.as_ref()?;
        let layout = statics.complete_static_fields(owner)?;
        if layout.is_empty() {
            return None;
        }
        let end = start + width as i64;
        let mut pieces: Vec<SpanPiece> = Vec::new();
        // 需要 &mut pieces_in_span 的下钻：此处先收集条目，嵌套下钻在下方循环内以临时克隆处理。
        for entry in layout.iter() {
            let field_width = match &entry.ty {
                TypeConstraint::ManagedValue { ty: inner, .. } => self.value_size(inner),
                _ => FrameSlotPromotion::width(&entry.ty),
            };
            let Some(known) = field_width.filter(|w| *w > 0) else {
                if entry.offset as i64 >= end {
                    continue;
                }
                return None;
            };
            let field_end = entry.offset as i64 + known as i64;
            if field_end <= start || entry.offset as i64 >= end {
                continue;
            }
            let binding = InstanceFieldBinding {
                key: entry.key.clone(),
                ty: entry.ty.clone(),
            };
            if entry.offset as i64 >= start && field_end <= end {
                pieces.push(SpanPiece {
                    offset: entry.offset as i64,
                    width: known,
                    path: vec![binding],
                });
                continue;
            }
            let TypeConstraint::ManagedValue { ty: nested, .. } = &entry.ty else {
                return None;
            };
            let nested = nested.clone();
            let inner_start = start.max(entry.offset as i64) - entry.offset as i64;
            let inner_end = end.min(field_end) - entry.offset as i64;
            let Some(nested_pieces) =
                self.pieces_in_span(&nested, inner_start, (inner_end - inner_start) as i32, 1)
            else {
                return None;
            };
            if nested_pieces.is_empty() {
                return None;
            }
            for piece in nested_pieces {
                let mut path = vec![binding.clone()];
                path.extend(piece.path.iter().cloned());
                pieces.push(SpanPiece {
                    offset: entry.offset as i64 + piece.offset,
                    width: piece.width,
                    path,
                });
            }
        }
        if pieces.is_empty() {
            None
        } else {
            pieces.sort_by_key(|p| p.offset);
            Some(pieces)
        }
    }

    pub fn resolve_field(
        &mut self,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
        nesting: i32,
        failure: &mut Option<String>,
    ) -> Option<Arc<SemanticExpression>> {
        let (r, f) = self.resolve_field_inner(receiver, owner, offset, access, evidence, nesting);
        *failure = f;
        r
    }

    fn resolve_field_inner(
        &mut self,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
        nesting: i32,
    ) -> (Option<Arc<SemanticExpression>>, Option<String>) {
        if nesting > MAX_NESTING {
            return (None, Some("nesting".to_string()));
        }
        if let Some(fixed) =
            self.try_resolve_fixed_buffer_element(receiver, owner, offset, access, evidence)
        {
            return (Some(fixed), None);
        }
        if let Some(binding) = self
            .lookup
            .find_instance_field(owner, offset, self.context.as_ref())
        {
            let field = self.field_with_proof(&binding, receiver, owner, offset, evidence);
            if self.fits_slot(&binding.ty, access) {
                if self.spills_past_leaf(owner, offset, &binding.ty) {
                    if let Some(wider) =
                        self.try_overlapping_field(receiver, owner, offset, access, evidence, 0)
                    {
                        return (Some(wider), None);
                    }
                    return (None, Some("wider-than-field".to_string()));
                }
                return (Some(field), None);
            }
            if let TypeConstraint::ManagedValue { ty: inner, .. } = &binding.ty
                && !matches!(access, TypeConstraint::Unknown { .. })
            {
                let inner = inner.clone();
                if let Some(underlying) = self
                    .lookup
                    .find_instance_field(&inner, 0, self.context.as_ref())
                    .filter(|b| b.key.name.as_ref() == "value__")
                    .map(|b| b.ty.clone())
                    && AccessPathTyping::fits(&underlying, access)
                {
                    return (Some(field), None);
                }
                let (r, f) =
                    self.resolve_field_inner(&field, &inner, 0, access, evidence, nesting + 1);
                if r.is_some() {
                    return (r, f);
                }
                if self.exact_width && self.whole_width(&inner) {
                    return (Some(field), f);
                }
                return (None, f);
            }
            if let TypeConstraint::ManagedValue { ty: narrowed, .. } = &binding.ty
                && self.narrower_than(narrowed)
            {
                let narrowed = narrowed.clone();
                let (r, mut f) =
                    self.resolve_field_inner(&field, &narrowed, 0, access, evidence, nesting + 1);
                let leaf = self.leaf_of_width(r.as_deref(), &mut f);
                return (leaf.map(|e| Arc::new(e.clone())), f);
            }
            if let TypeConstraint::ManagedValue { ty: whole, .. } = &binding.ty
                && matches!(access, TypeConstraint::Unknown { .. })
                && self.whole_width(whole)
            {
                return (Some(field), None);
            }
            if let Some(matched) =
                self.try_overlapping_field(receiver, owner, offset, access, evidence, 0)
            {
                return (Some(matched), None);
            }
            return (None, Some("field-access-type".to_string()));
        }

        if let Some((enclosing, start)) =
            self.lookup
                .find_enclosing_value_field(owner, offset, self.context.as_ref())
            && let TypeConstraint::ManagedValue { ty: nested, .. } = &enclosing.ty
        {
            let nested = nested.clone();
            if !matches!(access, TypeConstraint::Unknown { .. }) {
                let alternatives = self.union_enclosers(owner, offset, &enclosing);
                if !alternatives.is_empty() {
                    let mut candidates: Vec<(InstanceFieldBinding, i64, TypeKey)> =
                        vec![(enclosing.clone(), start, nested.clone())];
                    candidates.extend(alternatives);
                    for (candidate, candidate_start, candidate_type) in candidates {
                        let outer = self.field_with_proof(
                            &candidate,
                            receiver,
                            owner,
                            candidate_start,
                            evidence,
                        );
                        let (attempt, attempt_failure) = self.resolve_field_inner(
                            &outer,
                            &candidate_type,
                            offset - candidate_start,
                            access,
                            evidence,
                            nesting + 1,
                        );
                        if let Some(attempt) = attempt
                            && AccessPathTyping::fits(&attempt.ty, access)
                        {
                            return (Some(attempt), attempt_failure);
                        }
                    }
                }
            }
            let outer = self.field_with_proof(&enclosing, receiver, owner, start, evidence);
            return self.resolve_field_inner(
                &outer,
                &nested,
                offset - start,
                access,
                evidence,
                nesting + 1,
            );
        }

        if let Some(overlapping) =
            self.try_overlapping_field(receiver, owner, offset, access, evidence, 0)
        {
            return (Some(overlapping), None);
        }

        (None, Some("field-missing".to_string()))
    }

    fn try_overlapping_field(
        &mut self,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
        nesting: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let overlapping = self
            .lookup
            .instance_fields_at(owner, offset, self.context.as_ref());
        if overlapping.len() < 2 {
            return None;
        }
        if let Some(member) = self.overlapping_member(&overlapping, access) {
            return Some(self.field_with_proof(&member, receiver, owner, offset, evidence));
        }
        if !matches!(access, TypeConstraint::Unknown { .. }) && nesting < MAX_NESTING {
            let mut exact_match: Option<Arc<SemanticExpression>> = None;
            let mut exact_count = 0;
            let mut fit_match: Option<Arc<SemanticExpression>> = None;
            let mut fit_count = 0;
            for candidate in &overlapping {
                let TypeConstraint::ManagedValue { ty: nested, .. } = &candidate.ty else {
                    continue;
                };
                let nested = nested.clone();
                let outer = self.field_with_proof(candidate, receiver, owner, offset, evidence);
                let (attempt, _) =
                    self.resolve_field_inner(&outer, &nested, 0, access, evidence, nesting + 1);
                let Some(attempt) = attempt else {
                    continue;
                };
                if !matches!(attempt.kind, SemanticExpressionKind::Field { .. })
                    || !AccessPathTyping::fits(&attempt.ty, access)
                {
                    continue;
                }
                fit_match = Some(attempt.clone());
                fit_count += 1;
                if Self::is_same_concrete_type(&attempt.ty, access) {
                    exact_match = Some(attempt);
                    exact_count += 1;
                }
            }
            if exact_count == 1 {
                return exact_match;
            }
            if fit_count == 1 {
                return fit_match;
            }
        }
        None
    }

    fn is_same_concrete_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => same_type(Some(a), Some(b)),
            (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::Enum { ty: b, .. }) => {
                same_type(Some(a), Some(b))
            }
            (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::ManagedValue { ty: b, .. }) => {
                same_type(Some(a), Some(b))
            }
            (TypeConstraint::ManagedValue { ty: a, .. }, TypeConstraint::Enum { ty: b, .. }) => {
                same_type(Some(a), Some(b))
            }
            (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => {
                a == b
            }
            (
                TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    is_character: ac,
                    ..
                },
                TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    is_character: bc,
                    ..
                },
            ) => aw == bw && asg == bsg && ac == bc,
            _ => false,
        }
    }

    fn union_enclosers(
        &self,
        owner: &TypeKey,
        offset: i64,
        first: &InstanceFieldBinding,
    ) -> Vec<(InstanceFieldBinding, i64, TypeKey)> {
        let mut found = Vec::new();
        let Some(fields) = self
            .lookup
            .complete_unboxed_instance_fields(owner, self.context.as_ref())
        else {
            return found;
        };
        for (field_start, field) in &fields {
            if field.key == first.key || *field_start > offset {
                continue;
            }
            let TypeConstraint::ManagedValue { ty: ty_key, .. } = &field.ty else {
                continue;
            };
            let Some(size) = self.value_size(ty_key) else {
                continue;
            };
            if offset >= *field_start + size as i64 {
                continue;
            }
            found.push((field.clone(), *field_start, ty_key.clone()));
        }
        found
    }

    fn overlapping_member(
        &self,
        fields: &[InstanceFieldBinding],
        access: &TypeConstraint,
    ) -> Option<InstanceFieldBinding> {
        let width = if self.access_bytes > 0 {
            self.access_bytes
        } else {
            self.access_width(access)
        };
        if width <= 0 {
            return None;
        }
        let fitting: Vec<&InstanceFieldBinding> = fields
            .iter()
            .filter(|field| {
                self.fits_slot(&field.ty, access) && self.slot_bytes(&field.ty) == Some(width)
            })
            .collect();
        if fitting.len() == 1 {
            return Some(fitting[0].clone());
        }
        if fitting.len() > 1 && !matches!(access, TypeConstraint::Unknown { .. }) {
            let exact: Vec<&&InstanceFieldBinding> = fitting
                .iter()
                .filter(|field| Self::is_same_concrete_type(&field.ty, access))
                .collect();
            if exact.len() == 1 {
                return Some((*exact[0]).clone());
            }
        }
        None
    }

    fn try_get_fixed_buffer_element(
        &self,
        owner: &TypeKey,
    ) -> Option<(TypeConstraint, i32, Option<i32>)> {
        if !owner.name.contains("e__FixedBuffer") {
            return None;
        }
        let elem = self
            .lookup
            .find_instance_field(owner, 0, self.context.as_ref())
            .filter(|b| b.key.name.as_ref() == "FixedElementField")?
            .ty
            .clone();
        let elem_bytes = self.slot_bytes(&elem).filter(|b| *b > 0)?;
        Some((elem, elem_bytes, self.value_size(owner)))
    }

    fn try_resolve_fixed_buffer_element(
        &self,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if offset < 0 {
            return None;
        }
        let (elem_type, elem_size, total_size) = self.try_get_fixed_buffer_element(owner)?;
        if offset % elem_size as i64 != 0
            || total_size.is_some_and(|t| offset + elem_size as i64 > t as i64)
            || !self.fits_slot(&elem_type, access)
        {
            return None;
        }
        let index = (offset / elem_size as i64) as i32;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: receiver.clone(),
                index: Arc::new(const_i32_expr(index, evidence)),
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            ty: elem_type,
            evidence: evidence.clone(),
        }))
    }

    fn try_resolve_fixed_buffer_indexed(
        &self,
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        address: &LinearAddress,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if address.terms.is_empty() || address.offset < 0 {
            return None;
        }
        let (buffer_expr, buffer_type, base_offset): (Arc<SemanticExpression>, TypeKey, i64) =
            if owner.name.contains("e__FixedBuffer") {
                (receiver.clone(), owner.clone(), address.offset)
            } else if let Some(direct) =
                self.lookup
                    .find_instance_field(owner, address.offset, self.context.as_ref())
                && matches!(&direct.ty, TypeConstraint::ManagedValue { ty: t, .. } if t.name.contains("e__FixedBuffer"))
            {
                let direct_type = match &direct.ty {
                    TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                    _ => unreachable!(),
                };
                (
                    field_arc(
                        direct.key.clone(),
                        Some(receiver.clone()),
                        false,
                        direct.ty.clone(),
                        evidence.clone(),
                    ),
                    direct_type,
                    0,
                )
            } else if let Some((enclosing, field_start)) =
                self.lookup
                    .find_enclosing_value_field(owner, address.offset, self.context.as_ref())
                && matches!(&enclosing.ty, TypeConstraint::ManagedValue { ty: t, .. } if t.name.contains("e__FixedBuffer"))
            {
                let enc_type = match &enclosing.ty {
                    TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                    _ => unreachable!(),
                };
                (
                    field_arc(
                        enclosing.key.clone(),
                        Some(receiver.clone()),
                        false,
                        enclosing.ty.clone(),
                        evidence.clone(),
                    ),
                    enc_type,
                    address.offset - field_start,
                )
            } else {
                return None;
            };
        let (elem_type, elem_size, total_size) = self.try_get_fixed_buffer_element(&buffer_type)?;
        if base_offset < 0
            || base_offset % elem_size as i64 != 0
            || total_size.is_some_and(|t| base_offset >= t as i64)
            || !self.fits_slot(&elem_type, access)
            || address
                .terms
                .iter()
                .any(|term| term.scale % elem_size as i64 != 0)
        {
            return None;
        }
        let int32 = int_ty(32, Signedness::Signed, evidence);
        let mut index_expr: Option<Arc<SemanticExpression>> = None;
        for term in address.terms.iter() {
            let factor = term.scale / elem_size as i64;
            let piece = if factor == 1 {
                term.index.clone()
            } else {
                binary_arc(
                    "*",
                    term.index.clone(),
                    Arc::new(const_expr(factor, int32.clone(), evidence)),
                    int32.clone(),
                    evidence,
                )
            };
            index_expr = Some(match index_expr {
                None => piece,
                Some(prev) => binary_arc("+", prev, piece, int32.clone(), evidence),
            });
        }
        if base_offset > 0
            && let Some(current) = index_expr.clone()
        {
            index_expr = Some(binary_arc(
                "+",
                current,
                Arc::new(const_i32_expr(
                    (base_offset / elem_size as i64) as i32,
                    evidence,
                )),
                int32,
                evidence,
            ));
        }
        index_expr.map(|index_expr| {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: buffer_expr,
                    index: index_expr,
                    second: None,
                    extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                },
                ty: elem_type,
                evidence: evidence.clone(),
            })
        })
    }

    pub fn access_width(&self, access: &TypeConstraint) -> i32 {
        match access {
            TypeConstraint::Integer { width, .. } if *width > 0 => (width + 7) / 8,
            TypeConstraint::Float { width, .. } if *width > 0 => (width + 7) / 8,
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::FunctionPointer { .. } => 8,
            TypeConstraint::ManagedValue { ty: key, .. } => self
                .lookup
                .unboxed_instance_size(key, self.context.as_ref())
                .unwrap_or(0),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => (width + 7) / 8,
                _ => 0,
            },
            _ => 0,
        }
    }
}

fn with_ty(expression: &Arc<SemanticExpression>, ty: TypeConstraint) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: expression.kind.clone(),
        ty,
        evidence: expression.evidence.clone(),
    })
}
