//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.Resolution.cs`.
//!
//! resolver 调用、字段/元数据解析、类型推断传播（`InferManagedTypes` 家族在 C#
//! Arrays partial，本文件按本轮分工一并收录，见方法头 NOTE）与调用参数打包。
//!
//! NOTE(port): 核心会话在 `semantic_lowering_session.rs`（lead），同级 partial
//! （expressions / arrays / nested_fields / lane_broadcast / load_extension /
//! linear_pointers / coalescing）由各自文件提供 `value` / `value_with_type` /
//! `inputs` / `unknown` / `output_type` / `try_attribute_int` / `access_size` /
//! `representative` / `definition` / `intrinsic` 等方法；本文件只调用不重定义。
//! `IL2CPP_TRACE_*` 诊断输出省略（与前波约定一致）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ConstValue, MachineOpcode, ManagedArrayType, MemoryRegion, SemanticExpression,
    SemanticExpressionKind, SemanticStatement, SemanticStatementKind, Signedness, SsaOperation,
    SsaValueId, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::load_unknown_trace::LoadUnknownTrace;
use super::register_lanes::RegisterLanes;
use super::runtime_operations::{HelperIdentity, RuntimeOperation};
use super::semantic_lowering_session::{C_LD_ARRAY_ALLOC_SLOT, C_LD_ARRAY_ELEM_ADDR, C_LD_ARRAY_ELEM_SCALED, C_LD_ARRAY_LENGTH, C_LD_CREATE_FIELD, C_LD_FLOATLIT, C_LD_NESTED_VALUE, C_LD_RESOLVE_FIELD, C_LD_TYPED_ARRAY_ELEM, C_LD_USAGE, SemanticLoweringSession, is_void_type};
use super::semantic_resolvers::{
    CallTargetBinding, FieldOffsetBinding, IInstanceFieldLookup, MetadataUsageBinding,
    MetadataUsageKind, SemanticConstantValue,
};
use super::wide_access_evidence::{PartialReadEvidence, WideAccessEvidence};

fn const_value_of(value: &SemanticConstantValue) -> ConstValue {
    match value {
        SemanticConstantValue::None => ConstValue::Undef,
        SemanticConstantValue::Bool(b) => ConstValue::Bool(*b),
        SemanticConstantValue::Int32(v) => ConstValue::I32(*v),
        SemanticConstantValue::Int64(v) => ConstValue::I64(*v),
        SemanticConstantValue::UInt64(v) => ConstValue::U64(*v),
        SemanticConstantValue::Float32(v) => ConstValue::F32(*v),
        SemanticConstantValue::Float64(v) => ConstValue::F64(*v),
        SemanticConstantValue::Text(s) => ConstValue::Str(s.clone()),
    }
}

fn intrinsic_expr(
    name: Arc<str>,
    arguments: Arc<[SemanticExpression]>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name,
            arguments,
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
        ty,
        evidence,
    }
}

fn attribute<'a>(operation: &'a SsaOperation, key: &str) -> Option<&'a str> {
    operation
        .attributes
        .as_ref()
        .and_then(|attrs| attrs.get(key))
        .map(|value| value.as_ref())
}

fn mark_slot_address(expr: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    if matches!(expr.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) {
        let mut rebuilt = (**expr).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            is_slot_address: slot,
            ..
        } = &mut rebuilt.kind
        {
            *slot = true;
        }
        Arc::new(rebuilt)
    } else {
        expr.clone()
    }
}

impl<'a> SemanticLoweringSession<'a> {
    pub(crate) fn lower_address(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let usage = self
            .resolvers
            .metadata_usages
            .as_ref()
            .and_then(|resolver| resolver.resolve_usage(self.source, operation));
        if let Some(usage) = &usage {
            if usage.can_rewrite() {
                let evidence = operation.evidence.union(&usage.evidence);
                if usage.value.kind == MetadataUsageKind::StringLiteral {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: const_value_of(&usage.value.constant),
                            written_to_register: false,
                        },
                        ty: Self::string_type(&evidence),
                        evidence,
                    });
                }
                // adrp + add 算的是槽地址；ldr 读出来的才是槽里的值（LowerLoad 同名）。
                let lowered = self.usage_expression(operation, usage, &evidence);
                return mark_slot_address(&lowered);
            }
            if usage.confidence == EvidenceConfidence::Candidate {
                return self.intrinsic_with_evidence(
                    operation,
                    Arc::from(format!("metadata.candidate:{}", usage.value.display_name)),
                    Some(&usage.evidence),
                );
            }
        }

        let got = self
            .resolvers
            .got
            .as_ref()
            .and_then(|resolver| resolver.resolve_got(self.source, operation));
        if let Some(got) = &got {
            if got.can_rewrite() {
                return self.intrinsic_with_evidence(
                    operation,
                    Arc::from(format!("got.{}", got.value.display_name)),
                    Some(&got.evidence),
                );
            }
            if got.confidence == EvidenceConfidence::Candidate {
                return self.intrinsic_with_evidence(
                    operation,
                    Arc::from(format!("got.candidate:{}", got.value.display_name)),
                    Some(&got.evidence),
                );
            }
        }

        self.intrinsic_with_evidence(operation, Arc::from("address.unknown"), None)
    }

    /// usage 槽的 intrinsic 名字。只写 kind 的话，读者面对 `metadata.method(0x61EE000)`
    /// 无从判断这一步取的是谁——而它往往正是紧随其后那次调用要打的靶子。名字已经落地
    /// （`CanRewrite` 要求它落地）就一并写出来。
    /// Type 类 usage 已经带着实例化后的 `TypeKey`（含泛型实参），写到
    /// intrinsic 的 `Type` 上，后面 `object_new` 才能折成
    /// `new List<OreEntity>`。方法 inst 恰好一个 T 时同样挂上，
    /// `GetComponent<T>` 才能从 usage 拿到返回类型；`Singleton<T>.Instance`
    /// 的 T 在 class_inst，也走同一条通道。
    fn usage_expression(
        &mut self,
        operation: &SsaOperation,
        usage: &khymics_core::evidence::ProvenFact<MetadataUsageBinding>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let binding = &usage.value;
        if binding.kind == MetadataUsageKind::Type {
            if let Some(ty) = &binding.ty {
                return Arc::new(intrinsic_expr(
                    Arc::from(Self::usage_name(binding)),
                    self.inputs(operation),
                    TypeConstraint::ManagedReference {
                        ty: Some(ty.clone()),
                        evidence: evidence.clone(),
                    },
                    evidence.clone(),
                ));
            }
        }

        // Unity 2021.2–6000 kIl2CppMetadataUsageFieldRva（fieldData[n]）：
        // libil2cpp GlobalMetadata.cpp 把静态 HasFieldRVA 字段的数据指针直接填进 GOT 槽；
        // Load 操作解引用槽得到 void* 数据指针，语义上等价于取该静态字段存储地址。
        if binding.kind == MetadataUsageKind::Field {
            if let Some(usage_field) = &binding.field {
                if binding.display_name.starts_with("fieldData[") {
                    if operation.opcode == MachineOpcode::Load {
                        let mut expr = intrinsic_expr(
                            Arc::from("metadata.field_data"),
                            Arc::from(Vec::new()),
                            TypeConstraint::NativePointer {
                                pointee: None,
                                address_space: MemoryRegion::UnknownHeap,
                                evidence: evidence.clone(),
                            },
                            evidence.clone(),
                        );
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            usage_field: slot, ..
                        } = &mut expr.kind
                        {
                            *slot = Some(usage_field.clone());
                        }
                        return Arc::new(expr);
                    }
                    let lowered_arc = self.intrinsic_with_evidence(
                        operation,
                        Arc::from(Self::usage_name(binding)),
                        Some(&usage.evidence),
                    );
                    let lowered = {
                        let mut rebuilt = (*lowered_arc).clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            usage_field: slot, ..
                        } = &mut rebuilt.kind
                        {
                            *slot = Some(usage_field.clone());
                        }
                        Arc::new(rebuilt)
                    };
                    return lowered;
                }
            }
        }

        // 方法 usage 说的实例（MethodSpec 的声明类型实参、方法实参）跟着值走：名字里只有方法定义（见 RuntimeIntrinsic.UsageMethod）。
        // 值本身是 MethodInfo*（运行时结构）：以前恰好一个类型实参的实例把那个实参写进类型格（`ref T`），降层与字段解析按 T 的布局读它，
        // 泛型虚派发前奏的 `M->slot` 成了 `T.某字段`（MoreMountains FindAutomatedTarget<MMWiggle>）。调用要的那个实参改从 UsageMethod 取
        // （SharedGenericUseFolding.UsageInstantiationArgument）。
        let instance = binding
            .method
            .as_ref()
            .filter(|spec| spec.is_constructed() || spec.declaring_type.is_constructed())
            .cloned();
        let lowered_arc = self.intrinsic_with_evidence(
            operation,
            Arc::from(Self::usage_name(binding)),
            Some(&usage.evidence),
        );
        let mut lowered = (*lowered_arc).clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            usage_method: slot, ..
        } = &mut lowered.kind
        {
            *slot = instance.clone();
        }
        if instance.is_some()
            && matches!(
                lowered.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
            )
        {
            lowered.ty = TypeConstraint::NativePointer {
                pointee: None,
                address_space: MemoryRegion::UnknownHeap,
                evidence: evidence.clone(),
            };
        }
        Arc::new(lowered)
    }

    fn usage_name(usage: &MetadataUsageBinding) -> String {
        let kind = match usage.kind {
            MetadataUsageKind::Type => "type",
            MetadataUsageKind::Method => "method",
            MetadataUsageKind::Field => "field",
            MetadataUsageKind::StringLiteral => "stringliteral",
            MetadataUsageKind::RuntimeGenericContext => "runtimegenericcontext",
            MetadataUsageKind::Unknown => "unknown",
        };
        if usage.display_name.trim().is_empty() {
            format!("metadata.{kind}")
        } else {
            format!("metadata.{kind}:{}", usage.display_name)
        }
    }

    /// 只读段上读进浮点寄存器的 4 / 8 个字节，又被标量浮点指令当同样宽的操作数：那就是一颗 float / double 字面量。
    /// 判据是机器语义——标量浮点算术、比较、转换（ARM ARM C7.2 的 f* 指令，s / d 寄存器形式）按 IEEE 解释操作数——不看数值「像不像」
    /// 源码里会写的数（`(double)float.MaxValue` 有 17 位有效数字，照样是字面量）。只被整格存走 / 搬走的读（两颗 float 并成一次
    /// `ldr d`）不在此列：那几个字节是什么由存去的地方定。
    fn try_lower_scalar_float_literal(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        let size = self.access_size(operation);
        if operation.opcode != MachineOpcode::Load
            || operation.outputs.len() != 1
            || !matches!(size, 4 | 8)
        {
            return None;
        }
        let constants = self.resolvers.constants.as_ref()?;
        let address = self.try_rodata_address(operation.outputs[0], 0)?;
        if !constants.is_read_only(address, size) {
            return None;
        }
        let consumers = self.consumers_of(operation.outputs[0])?;
        if !consumers
            .iter()
            .any(|consumer| Self::reads_scalar_float(consumer, size))
        {
            return None;
        }
        let data = constants.try_read(address, size)?;
        if data.len() != size as usize {
            return None;
        }
        // 这颗字面量没经过常量池那一趟就定下了：来源记在证据里，那一趟据此知道本方法读过常量池（ConstantPoolFolding.LoweredLiteralRule）。
        // 不带地址：证据上的地址区间指的是指令，只读段的数据地址不往里放。
        let evidence = operation.evidence.add(EvidenceRef::new(
            EvidenceSourceKind::Instruction,
            EvidenceConfidence::Fact,
            super::constant_pool_folding::LOWERED_LITERAL_RULE,
            "只读段上的字节被标量浮点指令当操作数",
        ));
        if size == 8 {
            let bits = u64::from_le_bytes(data[..8].try_into().ok()?);
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F64(f64::from_bits(bits)),
                    written_to_register: false,
                },
                ty: TypeConstraint::Float {
                    width: 64,
                    evidence: operation.evidence.clone(),
                },
                evidence,
            }))
        } else {
            let bits = u32::from_le_bytes(data[..4].try_into().ok()?);
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::F32(f32::from_bits(bits)),
                    written_to_register: false,
                },
                ty: TypeConstraint::Float {
                    width: 32,
                    evidence: operation.evidence.clone(),
                },
                evidence,
            }))
        }
    }

    /// 这条指令是不是标量浮点运算、源操作数是 `size` 字节宽的浮点寄存器（8 → `d`，4 → `s`）。
    /// `fmov` / `fcsel` 只搬位不解释，不算；向量形式（`v0.2d`）不算。比较指令没有目的操作数，其余的第一个操作数是目的。
    fn reads_scalar_float(consumer: &SsaOperation, size: i32) -> bool {
        let Some(mnemonic) = attribute(consumer, "mnemonic") else {
            return false;
        };
        let arm32_vfp = khymics_frontend::disasm::call_abi::is_arm32()
            && mnemonic.starts_with('v')
            && !mnemonic.starts_with("vld")
            && !mnemonic.starts_with("vst")
            && !mnemonic.starts_with("vmov")
            && !mnemonic.starts_with("vpush")
            && !mnemonic.starts_with("vpop");
        if !arm32_vfp
            && (mnemonic.len() < 3 || !mnemonic.starts_with('f') || matches!(mnemonic, "fmov" | "fcsel"))
        {
            return false;
        }
        let Some(text) = attribute(consumer, "operand-text") else {
            return false;
        };
        let operands: Vec<&str> = text
            .split(',')
            .map(|item| item.trim())
            .filter(|item| !item.is_empty())
            .collect();
        if operands.iter().any(|operand| {
            let bytes = operand.as_bytes();
            bytes.len() >= 2
                && (bytes[0] == b'v' || bytes[0] == b'[')
                && (bytes[0] == b'[' || bytes[1].is_ascii_digit())
        }) {
            return false;
        }
        let view = if size == 8 { b'd' } else { b's' };
        let first = if matches!(
            mnemonic,
            "fcmp" | "fcmpe" | "fccmp" | "fccmpe" | "vcmp" | "vcmpe"
        ) {
            0
        } else {
            1
        };
        for operand in operands.iter().skip(first) {
            let bytes = operand.as_bytes();
            if bytes.len() >= 2 && bytes[0] == view && bytes[1..].iter().all(|b| b.is_ascii_digit())
            {
                return true;
            }
        }
        false
    }

    pub(crate) fn lower_load(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let usage = C_LD_USAGE.time(|| {
            self.resolvers
                .metadata_usages
                .as_ref()
                .and_then(|resolver| resolver.resolve_usage(self.source, operation))
        });
        if let Some(usage) = &usage {
            if usage.can_rewrite() {
                let evidence = operation.evidence.union(&usage.evidence);
                if usage.value.kind == MetadataUsageKind::StringLiteral {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: const_value_of(&usage.value.constant),
                            written_to_register: false,
                        },
                        ty: Self::string_type(&evidence),
                        evidence,
                    });
                }
                // ldr 落在 GOT 槽上读到的是 usage 槽地址（IsSlotAddress），落在 usage 槽上才是槽值。
                let loaded = self.usage_expression(operation, usage, &evidence);
                return if usage.value.is_slot_address {
                    mark_slot_address(&loaded)
                } else {
                    loaded
                };
            }
            if usage.confidence == EvidenceConfidence::Candidate {
                return self.intrinsic_with_evidence(
                    operation,
                    Arc::from(format!("metadata.candidate:{}", usage.value.display_name)),
                    Some(&usage.evidence),
                );
            }
        }

        if let Some(literal) = C_LD_FLOATLIT.time(|| self.try_lower_scalar_float_literal(operation)) {
            return literal;
        }

        let binding = C_LD_RESOLVE_FIELD.time(|| self.resolved_field(operation));
        if let Some(binding) = &binding {
            if binding.can_rewrite() {
                if let Some(field) = C_LD_CREATE_FIELD
                    .time(|| self.try_create_field(operation, &binding.value, &binding.evidence))
                {
                    // 枚举只有唯一的 `value__` 字段、不存在紧随其后的相邻字段：比 `value__` 更宽的访存（如 8 字节 `ldr x8, [x8]`
                    // 落在曾存过 4 字节枚举的复用栈槽指针上）说明基址是指针而非枚举值，绝不能按宽读折成 `.value__`。
                    let enum_violation = field_key_name(&field) == "value__"
                        && self.access_size(operation) > 0
                        && binding.value.stored_width > 0
                        && self.access_size(operation) > binding.value.stored_width;
                    if !enum_violation {
                        // 读比字段宽（相邻字段并成一次读，含 ldrh 一次读走相邻两个 bool/byte）：宽度和起点记进证据，同宽的那次写或 lane 读据此还原相邻字段。
                        let access = self.access_size(operation);
                        if matches!(access, 2 | 4 | 8 | 16)
                            && binding.value.stored_width > 0
                            && binding.value.stored_width < access
                        {
                            let mut tagged = (*field).clone();
                            tagged.evidence = WideAccessEvidence::tag(
                                &field.evidence,
                                access,
                                binding.value.offset,
                            );
                            return Arc::new(tagged);
                        }

                        let leaf = self.narrow_to_accessed_leaf(&field, access);
                        if Arc::ptr_eq(&leaf, &field)
                            && matches!(field.ty, TypeConstraint::ManagedValue { .. })
                            && matches!(access, 1 | 2 | 4)
                        {
                            let mnemonic = attribute(operation, "mnemonic");
                            if matches!(
                                mnemonic,
                                Some("ldrsb" | "ldrsh" | "ldursb" | "ldursh" | "ldrsw" | "ldursw")
                            ) {
                                if let Some(truncated) = self.truncated_leading_scalar(
                                    &field,
                                    access,
                                    matches!(
                                        mnemonic,
                                        Some(
                                            "ldrsb"
                                                | "ldrsh"
                                                | "ldursb"
                                                | "ldursh"
                                                | "ldrsw"
                                                | "ldursw"
                                        )
                                    ),
                                ) {
                                    return truncated;
                                }
                            }
                        }

                        if Arc::ptr_eq(&leaf, &field)
                            && matches!(access, 8 | 16)
                            && binding.value.stored_width > access
                            && matches!(field.ty, TypeConstraint::ManagedValue { .. })
                        {
                            let mut tagged = (*field).clone();
                            tagged.evidence = PartialReadEvidence::tag(&field.evidence, access);
                            return Arc::new(tagged);
                        }
                        return leaf;
                    }
                }
            }
        }

        // 数组长度没有字段定义可查（它是运行时头部的一部分），只能按布局认。
        if let Some(length) = C_LD_ARRAY_LENGTH.time(|| self.try_lower_array_length(operation)) {
            return length;
        }
        if let Some(element) = C_LD_ARRAY_ELEM_ADDR.time(|| self.try_lower_array_element_via_address(operation)) {
            return element;
        }
        // smaddl / umaddl / madd：arr + i * klass->element_size。值类型元素宽
        // 不是 2 次幂、或编译器选了有符号长乘时，不会发 lsl。
        if let Some(element) = C_LD_ARRAY_ELEM_SCALED.time(|| self.try_lower_array_element_via_scaled_product(operation)) {
            return element;
        }
        // 基址来自数组分配、偏移是常量：读的是元素里的某个字段。
        if let Some(read_slot) = C_LD_ARRAY_ALLOC_SLOT.time(|| self.try_lower_array_allocation_slot(operation)) {
            return read_slot;
        }
        // 基址的类型已经是数组（字段、参数、铺过类型的局部）、偏移是常量：写死下标的元素读。
        if let Some(typed_element) = C_LD_TYPED_ARRAY_ELEM.time(|| self.try_lower_typed_array_element(operation)) {
            return typed_element;
        }
        // 偏移落在某个值类型字段内部：`this.pos.x` 这种嵌套读。
        if binding.is_none() {
            if let Some(nested_read) = C_LD_NESTED_VALUE.time(|| self.try_nested_value_field(operation)) {
                return nested_read;
            }
        }

        let access = self.access_size(operation);

        // 宽读只用了 s 视图：`ldr q1, [sp, #32]` 把跨调用按 q 溢出的 float 读回，读出的值只给 `fadd s1, s1, s0` 用——
        // 用到的只是低 4 字节（ARM ARM 的 SIMD&FP 寄存器视图），其余 12 字节没人读，按 4 字节的 float 读降。
        // 按 16 字节读的话，这段帧被栈着色分给了另外几颗 float，帧变量恢复认不出「只取首 lane」，留下
        // `num2 = (float)load.compound(num2, 0) + …`（g3 WaveformGenerator.Generate）。与写方向的 WithZeroUpperLane 对称。
        if matches!(access, 8 | 16) && self.scalar_view_only(operation) {
            let mut expr = intrinsic_expr(
                Arc::from(LoadUnknownTrace::name("LowerLoad")),
                self.inputs(operation),
                TypeConstraint::Float {
                    width: 32,
                    evidence: operation.evidence.clone(),
                },
                operation.evidence.clone(),
            );
            if let SemanticExpressionKind::RuntimeIntrinsic {
                access_width: slot, ..
            } = &mut expr.kind
            {
                *slot = 4;
            }
            return Arc::new(expr);
        }

        let name = if access >= 16 {
            "load.compound".to_string()
        } else {
            LoadUnknownTrace::name("LowerLoad")
        };
        // 宽访存的语义载荷：解析结果挂在名字旁边。字段宽度取不到就给 0——0 永不等于访问宽度，
        // "宽度自洽"的谓词对所有消费者保持不命中，所以装载荷这一步在构造上零行为差异。
        let payload = if access >= 16 {
            binding
                .as_ref()
                .map(|bound| khymics_core::ir::ResolvedAccess {
                    field: bound.value.field.clone(),
                    field_width: bound.value.stored_width,
                    access_width: access,
                })
        } else {
            None
        };

        // 宽访存整体取用：判据只有一条——候选字段的【元数据存储宽度】与访问宽度相等。
        // 宽度相等是这条安全的原因，也是它不可能是"按形状补规则"的原因：它问的是
        // (声明类型, 位移) → 字段 → 布局宽度 这个三元，与脚本、类型名、指令形状都无关。
        // 上一季那次全程序同偏移假命中（XmlElement 上命中 4 字节的 m_underlineColorStack）
        // 在这里被宽度直接挡掉。
        if let Some(whole) = &payload {
            if whole.field_width > 0 && whole.field_width == whole.access_width {
                if let Some(bound) = &binding {
                    if bound.can_rewrite() {
                        if let Some(whole_field) = C_LD_CREATE_FIELD
                            .time(|| self.try_create_field(operation, &bound.value, &bound.evidence))
                        {
                            return whole_field;
                        }
                    }
                }
            }
        }

        // `ldr s` 的目的寄存器在 SSA 里常还是 Unknown。不标成 float，
        // Vector3 起点那一读就分不清是 .x 还是整颗 HFA。
        if let Some(scalar) = Self::scalar_float_access(operation, access) {
            if matches!(self.output_type(operation), TypeConstraint::Unknown { .. }) {
                let mut expr = intrinsic_expr(
                    Arc::from(name.clone()),
                    self.inputs(operation),
                    scalar,
                    operation.evidence.clone(),
                );
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    access_width: slot, ..
                } = &mut expr.kind
                {
                    *slot = access;
                }
                return Arc::new(expr);
            }
        }

        // `ldr d` 是两个 4 字节字面量或一颗 double，不是通用寄存器上的指针。
        // 标成 float64 之后，常量池才不会只取前 4 字节把后一半丢掉。
        // 访问宽度同样要带着：按 12 字节 Vector3 整颗读只读段时，读了几格由它定（x/y 是一个 ldr d，z 另读另存）。
        if access == 8
            && Self::is_simd_pair_load(operation)
            && matches!(self.output_type(operation), TypeConstraint::Unknown { .. })
        {
            let mut expr = intrinsic_expr(
                Arc::from(name.clone()),
                self.inputs(operation),
                TypeConstraint::Float {
                    width: 64,
                    evidence: operation.evidence.clone(),
                },
                operation.evidence.clone(),
            );
            if let SemanticExpressionKind::RuntimeIntrinsic {
                access_width: slot, ..
            } = &mut expr.kind
            {
                *slot = access;
            }
            return Arc::new(expr);
        }

        let lowered_arc = self.intrinsic_with_evidence(operation, Arc::from(name), None);
        {
            let mut rebuilt = (*lowered_arc).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { access: slot, .. } = &mut rebuilt.kind
            {
                *slot = payload;
            }
            return Arc::new(rebuilt);
        }
    }

    /// `ldr s` 的访问宽度是 4，目的名仍是 `vN`。`ldr w` 也是 4 字节，
    /// 但是通用寄存器，不能标成 float。8 字节的 `ldr d` 是 xy 对，不收成 double。
    fn scalar_float_access(operation: &SsaOperation, access: i32) -> Option<TypeConstraint> {
        if access != 4
            || operation.outputs.len() != 1
            || attribute(operation, "pair") == Some("true")
            || !Self::is_scalar_float_operand(attribute(operation, "operand-text"))
        {
            return None;
        }
        Some(TypeConstraint::Float {
            width: 32,
            evidence: operation.evidence.clone(),
        })
    }

    /// `ldr d0, [xN, #off]` 的目的寄存器是向量，不是 `x`/`w`。
    fn is_simd_pair_load(operation: &SsaOperation) -> bool {
        let Some(text) = attribute(operation, "operand-text") else {
            return false;
        };
        let head = text.trim_start();
        let bytes = head.as_bytes();
        bytes.len() >= 2 && matches!(bytes[0], b'd' | b'q' | b'v') && bytes[1].is_ascii_digit()
    }

    /// `ldr s0, [xN, xM]` 的操作数文本以 `s` 寄存器开头。
    fn is_scalar_float_operand(text: Option<&str>) -> bool {
        let Some(text) = text else { return false };
        let head = text.trim_start();
        let bytes = head.as_bytes();
        bytes.len() >= 2 && bytes[0] == b's' && bytes[1].is_ascii_digit()
    }

    pub(crate) fn lower_store(
        &mut self,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) {
        // 栈槽上的 lane 一致性：存进去的是"每条 lane 同值"的标量时记下来，
        // 之后从同一个槽读回来时装回值上（同时处理 stp 第二条 lane 与重叠字节区间失效）。
        let is_pair_store = self.try_attribute_int(operation, "addressInput") == Some(2)
            && operation.inputs.len() >= 3;
        if is_pair_store {
            let first = self.value(operation.inputs[0]);
            let second = self.value(operation.inputs[1]);
            self.note_slot_broadcast(operation, Some(&first), Some(&second));
        } else if let Some(broadcast_value) = self.value_input(operation) {
            let value = self.value(broadcast_value);
            self.note_slot_broadcast(operation, Some(&value), None);
        } else {
            self.note_slot_broadcast(operation, None, None);
        }

        if attribute(operation, "compound") == Some("true") {
            // 载荷只能顺手记：这里再调一次 ResolveField 会改动解析器的内部状态
            // （实测 g1 残差 212→216），所以宽存储的载荷留到解析侧统一补。

            // 基址来自数组分配、偏移是常量：一条成对存储写的是元素里连续的两个字段。
            if let Some(element_slots) = self.try_lower_array_allocation_slots(operation) {
                statements.extend(element_slots.iter().cloned());
                return;
            }

            // `str q0, [arr, x21, lsl #4]`：16 字节元素的下标寻址，和标量的下标写是同一回事——下标按指令移位、先减掉 32 字节的数组头
            // （`arr[x21 - 2]`）。落成 store.compound 时下标寄存器顶在位移的位置上、移位丢了，后面折成 `arr[x21]`，整段错开两个元素
            // （PopShaderEffectManager.LateUpdate 清零的循环写成了 `for (i = 2; i - 2 < shaderPopData.Length; i++) shaderPopData[i] = …`）。
            if let Some(indexed_compound) = self.try_lower_array_element_store_indexed(operation) {
                statements.push(indexed_compound);
                return;
            }

            // 同一条 `str q0, [p, xi, lsl #4]`，p 却是数组之外的派生地址（循环外提的 `&arr[K]` = arr + K·16 + 32，g3 MeshUtility.MakeDoublesidedHalf
            // 的 `tangents[half + i] = tangents[i]`）：和标量的下标写一样把移位留在 store.unknown 里按字节位移去折。退成 store.compound 时
            // 下标顶在位移的位置上、移位丢了，元素号与字节位移混在一起（写成 `(num4 + tangents)[num]`）。
            if let Some(scaled_compound) = self.try_lower_scaled_index_store(operation) {
                statements.push(scaled_compound);
                return;
            }

            // 这里退成 intrinsic 不只是「暂时认不出」：下游有 pass 按 compound 的形状认东西
            // （`CollectionCountFolding` 剥 `List<T>.Clear()` 内联留下的
            // `Array.Clear` 就是一例）。把成对存储拆成两条字段赋值试过一次——判据本身
            // 是安全的（偏移精确压在字段起点才折），但语句形态一变，那些 pass 的匹配就失效，
            // 反而放出了错误的 `Array.Clear`。要动这条路得先把依赖 compound 形状的
            // pass 一起改。
            let compound_arguments = self.with_zero_upper_lane(
                operation,
                self.expand_replicated_vectors(
                    self.narrow_pair_float_slots(operation),
                    self.access_size(operation),
                ),
            );
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: Arc::from("store.compound"),
                    value_count: Self::stored_value_count(
                        operation,
                        compound_arguments.len() as i32,
                    ),
                    arguments: compound_arguments.clone(),
                    access_width: self.access_size(operation),
                    zero_from: self.zero_from_of(operation),
                },
                evidence: Self::pair_stride_evidence(operation),
            });
            return;
        }

        // 元素赋值先认：下标寻址的地址不属于任何字段，交给字段解析只会落成 unknown。
        if let Some(indexed_store) = self.try_lower_array_element_store_indexed(operation) {
            statements.push(indexed_store);
            return;
        }
        if let Some(element_store) = self.try_lower_array_element_store(operation) {
            statements.push(element_store);
            return;
        }
        if let Some(element_store) =
            self.try_lower_array_element_store_via_scaled_product(operation)
        {
            statements.push(element_store);
            return;
        }

        // 基址还不是托管数组时，str [buf, i, lsl #k] 仍要留下移位。
        // 字段解析会把这次写收成偏移 0 的字段（NativeArray.m_Buffer 就是这样）。
        // 移位留在 store.unknown 里，后面按元素宽收成 buf[i] = v。
        if let Some(scaled_store) = self.try_lower_scaled_index_store(operation) {
            statements.push(scaled_store);
            return;
        }

        // 基址来自数组分配、偏移是常量：写的是元素里的某个字段。
        if let Some(slot_value_index) = self.try_attribute_int(operation, "valueInput") {
            if let Some(slot_value) = self.try_input(operation, slot_value_index, None) {
                if let Some(written_slot) = self.try_lower_array_allocation_slot(operation) {
                    let stored = self.stored_lane(operation, &slot_value);
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: written_slot,
                            value: stored,
                        },
                        evidence: operation.evidence.clone(),
                    });
                    return;
                }
            }
        }

        // 基址的类型已经是数组、偏移是常量：写死下标的元素写。
        if let Some(typed_value_index) = self.try_attribute_int(operation, "valueInput") {
            if let Some(typed_value) = self.try_input(operation, typed_value_index, None) {
                if let Some(typed_target) = self.try_lower_typed_array_element(operation) {
                    let stored = self.stored_lane(operation, &typed_value);
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: typed_target,
                            value: stored,
                        },
                        evidence: operation.evidence.clone(),
                    });
                    return;
                }
            }
        }

        let binding = self.resolved_field(operation);
        if let Some(binding) = &binding {
            if binding.can_rewrite() {
                if let Some(value_index) = binding.value.value_input_index {
                    if let Some(value) = self.try_input(operation, value_index, None) {
                        if let Some(field) =
                            self.try_create_field(operation, &binding.value, &binding.evidence)
                        {
                            let field_expr = (*field).clone();
                            let evidence = operation.evidence.union(&binding.evidence);
                            if let Some(split) = self.try_split_packed_byte_stores(
                                operation,
                                &binding.value,
                                &field_expr,
                                &value,
                                &evidence,
                            ) {
                                statements.extend(split);
                                return;
                            }
                            // ldr d / str d 一次搬两个相邻 int，再 smax v.2s。只写成第一个字段会丢掉下一个。
                            if let Some(clamps) = self.try_split_vector_integer_clamp(
                                operation,
                                &binding.value,
                                &field_expr,
                                &value,
                                &evidence,
                                statements,
                            ) {
                                statements.extend(clamps);
                                return;
                            }
                            // 同宽的一次读、一次写整段搬运横跨好几个相邻字段（clang 把相邻字段的拷贝并成 ldr d / str d、ldr q / str q）：
                            // 只写成第一个字段会丢掉后面的。
                            if let Some(copies) = self.try_split_wide_field_copy(
                                operation,
                                &binding.value,
                                value_index,
                                &field_expr,
                                &value,
                                &evidence,
                                statements,
                            ) {
                                statements.extend(copies);
                                return;
                            }
                            if let Some(literals) = self.try_split_instance_image_store(
                                operation,
                                &binding.value,
                                &field_expr,
                                &value,
                                &evidence,
                            ) {
                                statements.extend(literals);
                                return;
                            }
                            if let Some(pieces) = self.try_split_wide_field_store(
                                operation,
                                &binding.value,
                                &field_expr,
                                &value,
                                &evidence,
                            ) {
                                statements.extend(pieces);
                                return;
                            }
                            if let Some(statics) = self.try_split_static_image_store(
                                operation,
                                &binding.value,
                                &field_expr,
                                &value,
                                &evidence,
                            ) {
                                statements.extend(statics);
                                return;
                            }
                            if let Some(image) = self.try_value_image_field_store(
                                operation,
                                &self.narrow_to_accessed_leaf(&field, self.access_size(operation)),
                                &value,
                                &evidence,
                            ) {
                                statements.extend(image.iter().cloned());
                                return;
                            }
                            // 一次清零比起点字段宽、又盖到后面字段的一部分（clang 把相邻字段的清零并成不按字段边界对齐的宽写，
                            // `stur xzr, [x19, #0x34]` 盖 int 的 position 和引用 target 的低半）：只写成起点字段会把后面几个字节的清零悄悄丢掉。
                            // 留成原样，由 UnknownStoreFolding 把同一对象上的一串清零按字节区间合起来对回字段。
                            if Self::is_integer_zero(&value)
                                && self.overruns_into_another_field(
                                    operation,
                                    &binding.value,
                                    &field_expr,
                                )
                            {
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::StoreIntrinsic {
                                        name: Arc::from("store.unknown"),
                                        value_count: Self::stored_value_count(
                                            operation,
                                            operation.inputs.len() as i32,
                                        ),
                                        arguments: self.stored_lane_arguments(operation),
                                        access_width: self.access_size(operation),
                                        zero_from: 0,
                                    },
                                    evidence,
                                });
                                return;
                            }
                            if let Some(lanes) = self.try_split_partial_aggregate_lane_store(
                                operation,
                                &field_expr,
                                &value,
                                &evidence,
                            ) {
                                statements.extend(lanes);
                                return;
                            }
                            // 上面哪种拆法都不认、写又比起点字段宽、盖到了后面的字段（`ldr d0, [rodata]; stur d0, [static_fields, #0xa4]` 一次写两个
                            // 相邻静态 int）：值在这里常常还说不清（寄存器要等代入、常量池才落成字面量），写成起点字段就把后面字段的写悄悄丢了。
                            // 留成原样，由 UnknownStoreFolding 按字节区间对回字段；对不回就是看得见的残留，不是丢掉的写。
                            if self.overruns_into_another_field(
                                operation,
                                &binding.value,
                                &field_expr,
                            ) {
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::StoreIntrinsic {
                                        name: Arc::from("store.unknown"),
                                        value_count: Self::stored_value_count(
                                            operation,
                                            operation.inputs.len() as i32,
                                        ),
                                        arguments: self.stored_lane_arguments(operation),
                                        access_width: self.access_size(operation),
                                        zero_from: 0,
                                    },
                                    evidence,
                                });
                                return;
                            }
                            let accessed =
                                self.narrow_to_accessed_leaf(&field, self.access_size(operation));
                            // 写比落点上的值类型字段窄、又不是正好盖住它开头的某一层（`str x8, [this, #12]` 写 12 字节 { float x, y, z } 的前 8 字节）：
                            // 不是整颗赋值，写成整颗就把宽度丢了——后面只能猜它是首字段还是整颗（g1 FoodObjectSerializationData..ctor 的 FoodRotEuler 丢了 y）。
                            // 留成原样（带宽度），由 UnknownStoreFolding 按字节区间逐叶子对回字段。
                            if self.writes_part_of_an_aggregate(operation, &accessed, &value) {
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::StoreIntrinsic {
                                        name: Arc::from("store.unknown"),
                                        value_count: Self::stored_value_count(
                                            operation,
                                            operation.inputs.len() as i32,
                                        ),
                                        arguments: self.stored_lane_arguments(operation),
                                        access_width: self.access_size(operation),
                                        zero_from: 0,
                                    },
                                    evidence,
                                });
                                return;
                            }
                            let stored = self.stored_lane(operation, &value);
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: accessed,
                                    value: stored,
                                },
                                evidence,
                            });
                            return;
                        }
                    }
                }
            }
        }

        // 偏移落在某个值类型字段内部：`this.pos.x = v` 这种嵌套写。
        if binding.is_none() {
            if let Some(nested_value_index) = self.try_attribute_int(operation, "valueInput") {
                if let Some(nested_value) = self.try_input(operation, nested_value_index, None) {
                    if let Some(nested_target) = self.try_nested_value_field(operation) {
                        // 落在嵌套值类型里的 `stur d3, [_bounds.m_Extents]` 也只写两条 lane，和直接字段同一条判据：整颗赋值后面补 0，先写好的 z 就被清了。
                        let nested_lanes =
                            if let SemanticExpressionKind::Field { .. } = &nested_target.kind {
                                self.try_split_partial_aggregate_lane_store(
                                    operation,
                                    &nested_target,
                                    &nested_value,
                                    &operation.evidence,
                                )
                            } else {
                                None
                            };
                        if let Some(lanes) = nested_lanes {
                            statements.extend(lanes);
                            return;
                        }
                        let stored = self.stored_lane(operation, &nested_value);
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: nested_target,
                                value: stored,
                            },
                            evidence: operation.evidence.clone(),
                        });
                        return;
                    }
                }
            }
        }

        let evidence_unknown = match &binding {
            None => operation.evidence.clone(),
            Some(bound) => operation.evidence.union(&bound.evidence),
        };
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: Arc::from("store.unknown"),
                value_count: Self::stored_value_count(operation, operation.inputs.len() as i32),
                arguments: self.stored_lane_arguments(operation),
                access_width: self.access_size(operation),
                zero_from: 0,
            },
            evidence: evidence_unknown,
        });
    }

    /// 写下去的值在实参表里占前几个：地址之前的输入个数（`addressInput`，写指令内存操作数之前的数据寄存器数；`str` 1、`stp` 2），
    /// 实参表按 lane 展开过时多出来的也是值。量不出为 0。
    fn stored_value_count(operation: &SsaOperation, arguments: i32) -> i32 {
        // NOTE(port): C# 调用静态 AccessSize 风格的 TryAttributeInt（此处以自由函数经
        // 操作属性直读等价实现，实例方法 `try_attribute_int` 由核心提供）。
        match attribute_int_of(operation, "addressInput") {
            Some(address) if address > 0 && address <= operation.inputs.len() as i32 => {
                (arguments - (operation.inputs.len() as i32 - address)).max(0)
            }
            _ => 0,
        }
    }

    /// `st1 {v.s}[i], [addr]` 的值输入是整颗向量。写出去的只有第 i 条 lane。
    fn stored_lane(
        &self,
        operation: &SsaOperation,
        value: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        let Some(text) = attribute(operation, "vector-lane") else {
            return Arc::new(value.clone());
        };
        let Ok(lane) = text.parse::<i64>() else {
            return Arc::new(value.clone());
        };
        if lane < 0 {
            return Arc::new(value.clone());
        }
        let bits = attribute(operation, "element-width")
            .and_then(|width_text| width_text.parse::<i32>().ok())
            .filter(|parsed| matches!(parsed, 8 | 16 | 32 | 64))
            .unwrap_or(32);
        let ty = if bits >= 32 {
            TypeConstraint::Float {
                width: bits,
                evidence: operation.evidence.clone(),
            }
        } else {
            TypeConstraint::Integer {
                width: bits,
                signedness: Signedness::Unknown,
                evidence: operation.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        Arc::new(intrinsic_expr(
            Arc::from(LoadUnknownTrace::name_with_site(
                "StoredLane",
                "load.compound_part",
            )),
            Arc::from(vec![
                value.clone(),
                SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(lane),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: operation.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: operation.evidence.clone(),
                },
            ]),
            ty,
            operation.evidence.clone(),
        ))
    }

    fn stored_lane_arguments(&self, operation: &SsaOperation) -> Arc<[SemanticExpression]> {
        let arguments = self.inputs(operation);
        if attribute(operation, "vector-lane").is_none() {
            return arguments;
        }
        let Some(index) = self.try_attribute_int(operation, "valueInput") else {
            return arguments;
        };
        if index < 0 || index as usize >= arguments.len() {
            return arguments;
        }
        let mut next: Vec<SemanticExpression> = arguments.iter().cloned().collect();
        let replacement = self.stored_lane(operation, &next[index as usize]);
        next[index as usize] = (*replacement).clone();
        Arc::from(next)
    }

    /// `stp` 两条寄存器等宽。值的语义类型经常比寄存器窄
    /// （`mov s` 只改低 lane，后面仍按 `q` 存），步长必须以指令宽度为准。
    fn pair_stride_evidence(operation: &SsaOperation) -> EvidenceSet {
        let evidence = operation.evidence.clone();
        if attribute(operation, "pair") != Some("true") {
            return evidence;
        }
        // NOTE(port): AccessSize 为实例方法（核心提供），此处经属性直读等价量宽。
        let size = attribute_int_of(operation, "size").unwrap_or(0);
        if !matches!(size, 8 | 16 | 32) {
            return evidence;
        }
        evidence.add(EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            "abi.pair-stride",
            (size / 2).to_string(),
        ))
    }

    /// `dup` / `movi` / `mvni` 的多通道结果再整寄存器存出去。
    /// 两条 float lane 是 `new Vector2(s, s)`，四条是 `Vector4`。
    /// 存不下全部通道的窄写保持原样，标量读取仍能剥回这一条。
    fn expand_replicated_vectors(
        &self,
        arguments: Arc<[SemanticExpression]>,
        store_bytes: i32,
    ) -> Arc<[SemanticExpression]> {
        if store_bytes < 8 {
            return arguments;
        }
        let mut next: Vec<SemanticExpression> = arguments.iter().cloned().collect();
        let mut changed = false;
        for item in next.iter_mut() {
            if let Some(vector) = Self::replicated_vector_for_store(item, store_bytes) {
                *item = vector;
                changed = true;
            }
        }
        if changed { Arc::from(next) } else { arguments }
    }

    // NOTE(port): C# 的 `ReplicatedVector(value, storeBytes)`（Resolution）
    // 与 core 的 `ReplicatedVector(value)`（SemanticLoweringSession.cs）
    // 同名异参；集成时改名 `replicated_vector_for_store` 保留双面。
    fn replicated_vector_for_store(
        value: &SemanticExpression,
        store_bytes: i32,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup") || arguments.len() != 1 {
            return None;
        }
        let lanes = match &value.ty {
            TypeConstraint::Float { width, .. } if *width >= 128 => 4,
            TypeConstraint::Float { width, .. } if *width >= 64 => 2,
            _ => 0,
        };
        if lanes == 0 || store_bytes < lanes * 4 {
            return None;
        }
        let scalar = Self::float_lane_scalar(&arguments[0]);
        if !matches!(scalar.ty, TypeConstraint::Float { width, .. } if width <= 32) {
            return None;
        }
        let type_name = if lanes == 2 { "Vector2" } else { "Vector4" };
        let key = TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", type_name);
        Some(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: key.clone(),
                arguments: Arc::from((0..lanes).map(|_| scalar.clone()).collect::<Vec<_>>()),
                parameter_types: Arc::from(Vec::new()),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: TypeConstraint::ManagedValue {
                ty: key,
                evidence: value.evidence.clone(),
            },
            evidence: value.evidence.clone(),
        })
    }

    pub(crate) fn float_lane_scalar(scalar: &SemanticExpression) -> SemanticExpression {
        if matches!(scalar.ty, TypeConstraint::Float { width, .. } if width <= 32)
            || matches!(
                &scalar.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(_),
                    ..
                }
            )
        {
            return scalar.clone();
        }
        // NOTE(port): C# 调 ConstantPoolFolding.TryIntegerBitsForEmit/TryNiceFloat，
        // Rust 常量池文件未提供该对函数；整数位串按 f32 位型直读（bits==0 时为 0f，
        // 与 C# TryNiceFloat 的 0 特例一致），非有限/非整数位串保留原值。
        if let SemanticExpressionKind::Constant { value, .. } = &scalar.kind {
            if let Some(bits) = const_int_bits(value) {
                let nice = f32::from_bits(bits as u32);
                if nice.is_finite() {
                    return SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::F32(nice),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Float {
                            width: 32,
                            evidence: scalar.evidence.clone(),
                        },
                        evidence: scalar.evidence.clone(),
                    };
                }
            }
        }
        scalar.clone()
    }

    fn with_zero_upper_lane(
        &self,
        operation: &SsaOperation,
        arguments: Arc<[SemanticExpression]>,
    ) -> Arc<[SemanticExpression]> {
        // 只认 d 寄存器（8 字节 = 这颗 float 加一条 0f）。q 寄存器的写多半是跨调用把标量按整条寄存器溢出（`fsqrt s3; str q3, [sp]`），
        // 高 12 字节是填充：写成三条 0f 就成了这段帧上「四个 float 的一颗值」的类型证据，与同一段栈先后装的别的值
        // （`str d0` 放下的 pos.xy）搅在一起（bdg BulletBase.OnUpdate、TranslateMoveAction.OnUpdate）。读回那一侧另按 s 视图窄化（ScalarViewOnly）。
        let lanes = match attribute(operation, "operand-text") {
            Some(text) => {
                let head = text.trim_start();
                let bytes = head.as_bytes();
                if bytes.len() >= 2 && bytes[0] == b'd' && bytes[1].is_ascii_digit() {
                    2
                } else {
                    0
                }
            }
            None => 0,
        };
        if lanes == 0
            || attribute(operation, "pair") == Some("true")
            || self.access_size(operation) != lanes * 4
        {
            return arguments;
        }
        let Some(first) = self.try_attribute_int(operation, "valueInput") else {
            return arguments;
        };
        if first < 0
            || first as usize >= operation.inputs.len()
            || first as usize >= arguments.len()
            || !self.upper_zero_at_every_definition(operation.inputs[first as usize])
        {
            return arguments;
        }
        let evidence = operation.evidence.clone();
        let first_index = first as usize;
        let low = if matches!(
            &arguments[first_index].ty,
            TypeConstraint::Float { width: 32, .. }
        ) {
            arguments[first_index].clone()
        } else {
            self.low_float_lane(&arguments[first_index], &evidence)
        };
        if !matches!(low.ty, TypeConstraint::Float { width: 32, .. }) {
            return arguments;
        }
        let mut next: Vec<SemanticExpression> = arguments.iter().cloned().collect();
        next[first_index] = low;
        let zero = SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::F32(0.0),
                written_to_register: false,
            },
            ty: TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence,
        };
        for _ in 1..lanes {
            next.insert(first_index + 1, zero.clone());
        }
        Arc::from(next)
    }

    /// `str q`（单寄存器、16 字节）写的寄存器每个到达定义都只写了 s 视图：第 4 个字节起都是 0（`SemanticStatement.StoreIntrinsic.ZeroFrom`）。
    /// 不像 d 寄存器那样展开成几路（`WithZeroUpperLane`）：高 12 字节多半是溢出的填充，写成三条 0f 就成了类型证据。
    fn zero_from_of(&self, operation: &SsaOperation) -> i32 {
        let is_q = match attribute(operation, "operand-text") {
            Some(text) => {
                let head = text.trim_start();
                let bytes = head.as_bytes();
                bytes.len() >= 2 && bytes[0] == b'q' && bytes[1].is_ascii_digit()
            }
            None => false,
        };
        if attribute(operation, "pair") != Some("true") && self.access_size(operation) == 16 && is_q
        {
            if let Some(first) = self.try_attribute_int(operation, "valueInput") {
                if first >= 0 && first as usize <= operation.inputs.len() {
                    if self.upper_zero_at_every_definition(operation.inputs[first as usize]) {
                        return 4;
                    }
                }
            }
        }
        0
    }

    /// 单寄存器的 d / q 读（`ldr q1`、`ldr d1`），读出的值的使用者里有只读 s 视图的（标量浮点指令，升层记的 `fp-source-width` 是 32；
    /// 或 4 字节的 `str s`），其余都是这种、或调用 / 返回 / 间接跳转的 ABI 寄存器快照。φ、按 d / q / 向量读它的指令都不算——那里可能用到更宽的部分。
    fn scalar_view_only(&self, operation: &SsaOperation) -> bool {
        if operation.outputs.len() != 1 || attribute(operation, "pair") == Some("true") {
            return false;
        }
        let Some(text) = attribute(operation, "operand-text") else {
            return false;
        };
        let head = text.trim_start();
        let bytes = head.as_bytes();
        if bytes.len() < 2 || !matches!(bytes[0], b'd' | b'q') || !bytes[1].is_ascii_digit() {
            return false;
        }
        let Some(consumers) = self.consumers_of(operation.outputs[0]) else {
            return false;
        };
        if consumers.is_empty() {
            return false;
        }

        // 调用 / 返回 / 间接跳转按 ABI 抄下整排寄存器（TranslateMoveAction.OnUpdate：`ldr q1` 读回的 float 比完之后还活到一次虚调用前）：
        // 它们真读这颗值时也只按它本身的类型读——一颗值不会既当 float（那个 s 视图的使用者）又当 double / 向量。
        // 汇合处的 φ（这条路上寄存器没变、在汇合点与别处的同一寄存器合流）按它的使用者接着看。至少要有一个确定只读 s 视图的使用者。
        fn scalar_reader(
            session: &SemanticLoweringSession,
            consumer: &SsaOperation,
            value: SsaValueId,
        ) -> bool {
            if session.float_source_width(consumer) == Some(32) {
                return true;
            }
            if consumer.opcode != MachineOpcode::Store
                || session.access_size(consumer) != 4
                || attribute(consumer, "pair") == Some("true")
            {
                return false;
            }
            let Some(text) = attribute(consumer, "operand-text") else {
                return false;
            };
            let head = text.trim_start();
            let bytes = head.as_bytes();
            if bytes.len() < 2 || bytes[0] != b's' || !bytes[1].is_ascii_digit() {
                return false;
            }
            let Some(value_input) = session.try_attribute_int(consumer, "valueInput") else {
                return false;
            };
            value_input >= 0
                && (value_input as usize) < consumer.inputs.len()
                && consumer.inputs[value_input as usize] == value
                && consumer
                    .inputs
                    .iter()
                    .filter(|input| **input == value)
                    .count()
                    == 1
        }

        fn only_scalar(
            session: &SemanticLoweringSession,
            value: SsaValueId,
            seen: &mut HashSet<SsaValueId>,
            scalar_readers: &mut i32,
        ) -> bool {
            if !seen.insert(value) || seen.len() > 64 {
                return seen.len() <= 64;
            }
            let Some(readers) = session.consumers_of(value) else {
                return true;
            };
            for consumer in &readers {
                if scalar_reader(session, consumer, value) {
                    *scalar_readers += 1;
                    continue;
                }
                if matches!(
                    consumer.opcode,
                    MachineOpcode::Call
                        | MachineOpcode::TailCall
                        | MachineOpcode::Return
                        | MachineOpcode::IndirectBranch
                ) {
                    continue;
                }
                if consumer.opcode != MachineOpcode::Phi
                    || !consumer
                        .outputs
                        .iter()
                        .all(|output| only_scalar(session, *output, seen, scalar_readers))
                {
                    return false;
                }
            }
            true
        }

        let mut seen: HashSet<SsaValueId> = HashSet::new();
        let mut scalar_readers: i32 = 0;
        only_scalar(self, operation.outputs[0], &mut seen, &mut scalar_readers)
            && scalar_readers > 0
    }

    /// 到达这颗值的每个机器定义都把 v 寄存器 32 位以上清零：写 `sN` / `hN` 的标量浮点指令（含 `ldr s`、`fmov s, w`、`fmov s, s`），
    /// 或常数 0。调用（返回 float 的 s0 之上未定义）、按 lane 改写的 `ins` / `mov v.s[k]`、整颗向量搬运都不算。
    fn upper_zero_at_every_definition(&self, id: SsaValueId) -> bool {
        let definition = |value: SsaValueId| self.definition(value).cloned();
        let source = self.source;
        khymics_core::ir::PhiWeb::all(
            id,
            definition,
            |value, def| {
                let described = source.values.get(&value);
                let constant_zero = described.is_some_and(|d| d.constant == Some(0));
                constant_zero
                    || def.is_some_and(|operation| {
                        !matches!(
                            operation.opcode,
                            MachineOpcode::Call | MachineOpcode::TailCall
                        ) && matches!(
                            scalar_float_destination_width(operation),
                            Some(32) | Some(16)
                        )
                    })
            },
            None::<fn(SsaValueId, Option<&SsaOperation>) -> Option<SsaValueId>>,
        )
    }

    /// `stp s, s` 一次写 8 字节，两个操作数各 4 字节。s 寄存器是所在 v 寄存器的
    /// lane 0；SSA 里那颗值经常还是整颗 Vector3 / f128。按访问宽度只留低 lane。
    fn narrow_pair_float_slots(&self, operation: &SsaOperation) -> Arc<[SemanticExpression]> {
        let arguments = self.inputs(operation);
        if attribute(operation, "pair") != Some("true") || self.access_size(operation) != 8 {
            return arguments;
        }
        let Some(first) = self.try_attribute_int(operation, "valueInput") else {
            return arguments;
        };
        if first < 0 || first as usize + 1 >= arguments.len() {
            return arguments;
        }
        let first = first as usize;
        let mut next: Vec<SemanticExpression> = arguments.iter().cloned().collect();
        let low0 = self.low_float_lane(&next[first], &operation.evidence);
        let low1 = self.low_float_lane(&next[first + 1].clone(), &operation.evidence);
        next[first] = low0;
        next[first + 1] = low1;
        Arc::from(next)
    }

    fn low_float_lane(
        &self,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        if !self.is_wide_float_slot(value) {
            return value.clone();
        }
        intrinsic_expr(
            Arc::from(LoadUnknownTrace::name_with_site(
                "LowFloatLane2",
                "load.compound_part",
            )),
            Arc::from(vec![
                value.clone(),
                SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(0),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: evidence.clone(),
                },
            ]),
            TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence.clone(),
        )
    }

    fn is_wide_float_slot(&self, value: &SemanticExpression) -> bool {
        if matches!(value.ty, TypeConstraint::Float { width, .. } if width > 32) {
            return true;
        }
        let TypeConstraint::ManagedValue { ty, .. } = &value.ty else {
            return false;
        };
        let context = &self.source.method.declaring_type;
        if let Some(abi) = self.resolvers.abi.as_ref() {
            let classified = abi.classify(&value.ty);
            if classified.is_homogeneous_floating_aggregate()
                && classified.homogeneous_element_kind
                    == Some(khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Float32)
            {
                return true;
            }
        }
        // NOTE(port): C# 经 `_resolvers.Fields as IInstanceFieldLookup` 字段表判首字段与体积；
        // Rust 侧字段解析器接口为 IFieldOffsetResolver，实例字段查询在 IInstanceFieldLookup 上，
        // 以 fields_adapter（核心提供的向下转型点）取得。
        if let Some(fields) = self.resolvers.fields_adapter() {
            if let Some(first) = fields.find_instance_field(ty, 0, Some(context)) {
                if matches!(first.ty, TypeConstraint::Float { .. })
                    && fields
                        .unboxed_instance_size(ty, Some(context))
                        .is_some_and(|size| size > 4)
                {
                    return true;
                }
            }
        }
        false
    }

    /// `stp x0, x1, [obj, #off]` 一次写两个相邻的槽。源码里是两个字段各自赋值，
    /// clang 见它们地址相邻就并成一条成对存储——这是 ARM64 后端的常规做法，
    /// 与 Unity 版本、metadata 版本都无关。
    ///
    /// 整条当成 compound 发出来，两个字段就都成了 `store.compound(值, 值, 对象, 偏移)`，
    /// 谁被写了完全看不出来。两个槽的偏移是确定的（第一个在 `off`，第二个在
    /// `off + 槽宽`），按偏移查回字段即可还原成两条赋值。
    ///
    /// 只认成对指令：`str q0` 那种单寄存器 16 字节是一个值占两槽，拆开无从表达。
    /// 两个槽都得查到字段，只查到一个就整条退回 compound——宁可留着不可读的 intrinsic，
    /// 也不能只发一半、把另一半的赋值悄悄丢掉。
    /// `strh wzr, [this, #bool]` 一次写两个相邻 1 字节字段。il2cpp 常把
    /// `a = false; b = false` 收成半字清零。访问宽度大于字段宽度时按偏移
    /// 拆开，不能只留第一个字段。
    fn try_split_packed_byte_stores(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
        field: &SemanticExpression,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticStatement>> {
        let access_size = self.access_size(operation);
        let field_size = Self::byte_size(&field.ty);
        if access_size <= field_size
            || field_size != 1
            || !Self::is_integer_or_bool(&field.ty)
            || !Self::is_integer_zero(value)
        {
            return None;
        }
        let fields = self.resolvers.fields_adapter()?;
        let owner = binding.field.declaring_type.clone();
        let mut statements: Vec<SemanticStatement> = Vec::new();
        for index in 0..access_size {
            let target = if index == 0 {
                field.clone()
            } else {
                let next = fields.find_instance_field(
                    &owner,
                    binding.offset + index as i64,
                    Some(&owner),
                )?;
                if Self::byte_size(&next.ty) != 1 || !Self::is_integer_or_bool(&next.ty) {
                    return None;
                }
                field_expr(
                    &next.key,
                    field_receiver(field),
                    false,
                    next.ty.clone(),
                    evidence,
                )
            };
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(target.clone()),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: target.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                evidence: evidence.clone(),
            });
        }
        if statements.len() >= 2 {
            Some(statements)
        } else {
            None
        }
    }

    /// 这次写在起点字段之后还盖到别的字段的起点（宽于起点字段、后面的字节不全是填充）。
    fn overruns_into_another_field(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
        field: &SemanticExpression,
    ) -> bool {
        let access_size = self.access_size(operation);
        let Some(fields) = self.resolvers.fields_adapter() else {
            return false;
        };
        let (is_static, _) = field_parts(field);
        if is_static && self.resolvers.fields.is_none() {
            return false;
        }
        let owner = binding.field.declaring_type.clone();
        let field_size = match &field.ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => if khymics_frontend::disasm::call_abi::is_arm32() { 4 } else { 8 },
            // 枚举常被建成值类型：体积按 metadata 量。
            TypeConstraint::ManagedValue { ty, .. } => {
                fields.unboxed_instance_size(ty, Some(&owner)).unwrap_or(0)
            }
            _ => Self::byte_size(&field.ty),
        };
        if field_size <= 0 || access_size <= field_size {
            return false;
        }
        for offset in field_size..access_size {
            if is_static {
                if self
                    .resolvers
                    .static_fields_adapter()
                    .and_then(|statics| {
                        statics.find_static_field(&owner, binding.offset + offset as i64)
                    })
                    .is_some()
                {
                    return true;
                }
            } else if fields
                .find_instance_field(&owner, binding.offset + offset as i64, Some(&owner))
                .is_some()
            {
                return true;
            }
        }
        false
    }

    /// 一次写比起点字段宽（`str d0` 写两个相邻 float、`str x8` 写两个相邻 int）：只写成起点字段会把后面字段的写悄悄丢掉。
    /// 按布局把这几个字节分给从起点起依次铺满 [off, off+写宽) 的字段，第 k 个字段拿寄存器里第 k 条同宽 lane（小端：低地址是低位）。
    /// 字段宽度必须一致、恰好铺满；铺不满、宽度不一或寄存器带 lane 号的写（st1）都不拆。
    /// 静态字段同理，按 `klass->static_fields` 里的布局找下一个（DOTween TweenManager.PurgePools 的
    /// `totTweeners -= totPooledTweeners; totSequences -= totPooledSequences;` 并成一次 `sub v0.2s` / `str d0`，以前只写出了第一句）。
    fn try_split_wide_field_store(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
        field: &SemanticExpression,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticStatement>> {
        let access_size = self.access_size(operation);
        let field_size = Self::byte_size(&field.ty);
        if field_size <= 0
            || access_size <= field_size
            || access_size % field_size != 0
            || attribute(operation, "vector-lane").is_some()
        {
            return None;
        }
        let fields = self.resolvers.fields_adapter()?;
        let (is_static, _) = field_parts(field);
        let owner = binding.field.declaring_type.clone();
        let lanes = access_size / field_size;
        let mut pieces: Vec<SemanticStatement> = Vec::new();
        for lane in 0..lanes {
            let target = if lane == 0 {
                field.clone()
            } else {
                let offset = binding.offset + (lane * field_size) as i64;
                let next = if is_static {
                    self.resolvers
                        .static_fields_adapter()
                        .and_then(|statics| statics.find_static_field(&owner, offset))?
                } else {
                    fields.find_instance_field(&owner, offset, Some(&owner))?
                };
                if Self::byte_size(&next.ty) != field_size {
                    return None;
                }
                field_expr(
                    &next.key,
                    if is_static {
                        None
                    } else {
                        field_receiver(field)
                    },
                    is_static,
                    next.ty.clone(),
                    evidence,
                )
            };
            let lane_value = Self::constant_lane(value, lane, field_size, &target.ty, evidence)
                .unwrap_or_else(|| {
                    let mut part = intrinsic_expr(
                        Arc::from("load.compound_part"),
                        Arc::from(vec![
                            value.clone(),
                            SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(lane as i64),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Signed,
                                    evidence: evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: evidence.clone(),
                            },
                        ]),
                        target.ty.clone(),
                        evidence.clone(),
                    );
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        access_width: slot, ..
                    } = &mut part.kind
                    {
                        *slot = field_size;
                    }
                    part
                });
            pieces.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(target),
                    value: Arc::new(lane_value),
                },
                evidence: evidence.clone(),
            });
        }
        Some(pieces)
    }

    /// 一次 8 / 16 字节的 SIMD 寄存器写（`str d0` / `str q0`）落在一个更宽的值类型字段的起点
    /// （`str d0, [x19, #m_Center]`，Bounds.m_Center 是 12 字节的 Vector3）：写到的只是前两 / 四个 4 字节 float，
    /// 不是整颗赋值——写成 `m_Center = v0` 会连没写到的 z 一起盖掉，紧接着单独写 z 的那条也就排错了先后。
    /// 按 metadata 布局把写到的每个 4 字节 float 叶子各写一条 `field.leaf = load.compound_part(v, k)`；
    /// 落到的不是 4 字节 float、或布局量不出就不拆。
    fn try_split_partial_aggregate_lane_store(
        &self,
        operation: &SsaOperation,
        field: &SemanticExpression,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticStatement>> {
        let access = self.access_size(operation);
        // 寄存器里的值是从内存整颗读进来的一颗值类型（`ldr d0, [Vector3.zero]` 降成 `v0:val Vector3`）的不拆：HFA 打包认得整颗赋值，
        // 拆成 `.x = v0[0]; .y = v0[1]` 之后它会按「只用了两条 lane」把 v0 改定成 Vector2。只拆 SIMD 里算出来的那种——
        // 算出来的值经类型传播同样会定成值类型（`ldur d0, [this, #toInternal]` 之后的 `fsub v0.2s`、`fmul v2.2s`），类型不能当判据：
        // tr LTDescr.setFrom 先 `str s3, [x19, #0x8c]` 写 diffDiv2.z、再 `stur d2, [x19, #0x84]` 写 x、y，以前整颗赋值把刚写好的 z
        // 又盖成了没乘 0.5 的 diff.z（错码，同形状六个输入里 26 处）。
        let (is_static, _) = field_parts(field);
        if !matches!(access, 8 | 16)
            || is_static
            || (matches!(value.ty, TypeConstraint::ManagedValue { .. })
                && self.stores_loaded_value(operation))
            || attribute(operation, "vector-lane").is_some()
            || attribute(operation, "pair") == Some("true")
            || !Self::stores_simd_register(operation)
        {
            return None;
        }
        let TypeConstraint::ManagedValue { ty, .. } = &field.ty else {
            return None;
        };
        let fields = self.resolvers.fields_adapter()?;
        let size = fields.unboxed_instance_size(ty, Some(&self.source.method.declaring_type))?;
        if size <= access {
            return None;
        }
        let mut pieces: Vec<SemanticStatement> = Vec::new();
        for lane in 0..access / 4 {
            let leaf = Self::float_leaf_at(field, 4 * lane, &*fields)?;
            pieces.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(leaf),
                    value: Arc::new(self.compound_lane_res(value, lane, evidence)),
                },
                evidence: evidence.clone(),
            });
        }
        Some(pieces)
    }

    // NOTE(port): 与 Expressions 的 `CompoundLane` 同名异形（此处为裸
    // `load.compound_part` 内在函数）；集成时改名 `compound_lane_res`。
    fn compound_lane_res(
        &self,
        value: &SemanticExpression,
        lane: i32,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        // NOTE(port): C# 同名小助手在 Expressions/LoadExtension 家族；此处按 load.compound_part 同形构造。
        intrinsic_expr(
            Arc::from(LoadUnknownTrace::name_with_site(
                "CompoundLane",
                "load.compound_part",
            )),
            Arc::from(vec![
                value.clone(),
                SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(lane as i64),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: evidence.clone(),
                },
            ]),
            TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence.clone(),
        )
    }

    /// 这次写比 `target` 这颗值类型窄，只写到它开头的一段，写进去的值又没有定成这颗值类型本身。
    /// 定成了它本身的是「首寄存器就是整颗值」的约定（`ldr d0, [Vector3.zero]; str d0, [this, #f]`、两寄存器结构体的 x0）：整颗赋值，
    /// 后面那一截的写是重复的，HFA 打包和帧拷贝都按这个认。静态字段不走这条：静态 Vector3 上 `str d0` 的两条算出来的 lane 交给存储折叠会写成
    /// `T.f = new Vector2(…); T.f.z = …`（g3 CameraFollow.currentPosition），照旧整颗赋值由 HFA 打包并成 `new Vector3(…)`。
    fn writes_part_of_an_aggregate(
        &self,
        operation: &SsaOperation,
        target: &SemanticExpression,
        value: &SemanticExpression,
    ) -> bool {
        let (is_static, _) = field_parts(target);
        if is_static {
            return false;
        }
        let TypeConstraint::ManagedValue { ty, .. } = &target.ty else {
            return false;
        };
        if let TypeConstraint::ManagedValue { ty: held, .. } = &value.ty {
            if TypeKey::same_definition(held, ty) {
                return false;
            }
        }
        let Some(fields) = self.resolvers.fields_adapter() else {
            return false;
        };
        fields
            .unboxed_instance_size(ty, Some(&self.source.method.declaring_type))
            .is_some_and(|size| size > self.access_size(operation))
    }

    /// 值类型 `whole` 里相对起点 `offset` 处那个 4 字节 float 叶子（逐层往嵌套值类型里找）。
    fn float_leaf_at(
        whole: &SemanticExpression,
        offset: i32,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<SemanticExpression> {
        let mut current = whole.clone();
        let mut relative = offset;
        for _depth in 0..6 {
            let TypeConstraint::ManagedValue { ty, .. } = &current.ty else {
                return None;
            };
            let fields = lookup.value_type_instance_fields(ty, None)?;
            if fields.is_empty() {
                return None;
            }
            let containing = fields.iter().find(|candidate| {
                candidate.offset <= relative
                    && Self::resolution_field_width(&candidate.ty, lookup)
                        .is_some_and(|width| relative < candidate.offset + width)
            })?;
            let next = field_expr(
                &containing.key,
                Some(current.clone()),
                false,
                containing.ty.clone(),
                &current.evidence,
            );
            if matches!(containing.ty, TypeConstraint::Float { width: 32, .. }) {
                return if containing.offset == relative {
                    Some(next)
                } else {
                    None
                };
            }
            relative -= containing.offset;
            current = next;
        }
        None
    }

    // NOTE(port): Resolution 的 `FieldWidth` 与 NestedFields 同名异形
    // （i32 vs i64）；集成时改名为 `resolution_field_width`。
    fn resolution_field_width(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(if khymics_frontend::disasm::call_abi::is_arm32() { 4 } else { 8 })
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                lookup.unboxed_instance_size(key, Some(key))
            }
            _ => {
                let bytes = Self::byte_size(ty);
                if bytes > 0 { Some(bytes) } else { None }
            }
        }
    }

    /// 写进去的寄存器值就是一次内存读的结果，不是 SIMD 运算算出来的。
    fn stores_loaded_value(&self, operation: &SsaOperation) -> bool {
        self.value_input(operation)
            .and_then(|input| self.definition(input))
            .is_some_and(|def| def.opcode == MachineOpcode::Load)
    }

    /// 写的是一整颗 d / q 寄存器（指令文本里第一个操作数是 `dN` / `qN`）。
    fn stores_simd_register(operation: &SsaOperation) -> bool {
        let Some(text) = attribute(operation, "operand-text") else {
            return false;
        };
        let end = text.find(',').unwrap_or(text.len());
        let register = text[..end].trim();
        register.len() > 1
            && matches!(register.as_bytes(), [b'd' | b'q', rest @ ..] if rest.iter().all(|b| b.is_ascii_digit()))
    }

    /// 静态存储上一次比起点字段宽的立即数写（静态构造把相邻的 bool / byte / float 初值并成一次
    /// `mov x9, #0xff010000; movk x9, #0x3f80, lsl #48; str x9, [static_fields]`）：只写成起点字段会把 8 字节塞进一个 bool、
    /// 后面几个字段的初值全丢。按静态存储的完整字段表把立即数的字节（小端）分给它盖住的每个字段，各按类型解字面量
    /// （`ValueImageDecoding`）。字段跨出这一段、不属于字段的字节不是 0、字段表不完整都不拆。
    fn try_split_static_image_store(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
        field: &SemanticExpression,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticStatement>> {
        let access = self.access_size(operation);
        let (is_static, _) = field_parts(field);
        let first = Self::byte_size(&field.ty);
        if !is_static
            || !matches!(access, 2 | 4 | 8)
            || first <= 0
            || first >= access
            || attribute(operation, "vector-lane").is_some()
        {
            return None;
        }
        let fields = self.resolvers.fields_adapter()?;
        let statics = self.resolvers.static_fields_adapter()?;
        let field_key = field_key_of(field).cloned()?;
        let start = statics.static_field_offset(&field_key)?;
        if start != binding.offset {
            return None;
        }
        let (image, defined) = super::value_image_decoding::ValueImageDecoding::try_image(value)?;
        if defined < access {
            return None;
        }
        let layout = statics.complete_static_fields(&field_key.declaring_type)?;
        let leaves = super::value_image_decoding::ValueImageDecoding::window_layout(
            &layout,
            start as i32,
            &image[..access as usize],
            &*fields,
            None,
            evidence,
        )?;
        if leaves.is_empty() {
            return None;
        }
        Some(
            leaves
                .iter()
                .map(|leaf| {
                    let mut target = field_expr(
                        &leaf.path[0].key,
                        None,
                        true,
                        leaf.path[0].ty.clone(),
                        evidence,
                    );
                    for nested in leaf.path.iter().skip(1) {
                        target = field_expr(
                            &nested.key,
                            Some(target.clone()),
                            false,
                            nested.ty.clone(),
                            evidence,
                        );
                    }
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(target),
                            value: leaf.value.clone(),
                        },
                        evidence: evidence.clone(),
                    }
                })
                .collect(),
        )
    }

    /// 实例字段上一次比起点字段宽的整数立即数写（构造把相邻字段的初值并成一个立即数：
    /// `mov x8, #0x3f800000; movk x8, #5, lsl #32; stur x8, [x0, #pointerLoopDelay]` 是
    /// `pointerLoopDelay = 1f; pointerMoveEase = (Ease)5`）：只写成起点字段会把 8 字节塞进一个 float、后面字段的初值全丢。
    /// 立即数的字节（小端）按布局分给从起点起紧挨着的字段，各按类型解字面量（`ValueImageDecoding.Adjacent`：
    /// float 按位型、枚举 / bool / 整数按宽度）；铺不满、位型对不上就不拆。
    fn try_split_instance_image_store(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
        field: &SemanticExpression,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticStatement>> {
        let access = self.access_size(operation);
        let (is_static, _) = field_parts(field);
        if is_static
            || !matches!(access, 2 | 4 | 8)
            || attribute(operation, "vector-lane").is_some()
        {
            return None;
        }
        let fields = self.resolvers.fields_adapter()?;
        let first = Self::field_bytes(&field.ty, &*fields)?;
        if first >= access {
            return None;
        }
        let (image, defined) = super::value_image_decoding::ValueImageDecoding::try_image(value)?;
        if defined < access {
            return None;
        }
        let field_key = field_key_of(field).cloned()?;
        let leaves = super::value_image_decoding::ValueImageDecoding::adjacent(
            &field_key.declaring_type,
            binding.offset,
            &image[..access as usize],
            &*fields,
            evidence,
        )?;
        if leaves.len() <= 1 {
            return None;
        }
        Some(
            leaves
                .iter()
                .map(|leaf| {
                    let mut target = field_expr(
                        &leaf.path[0].key,
                        field_receiver(field),
                        false,
                        leaf.path[0].ty.clone(),
                        evidence,
                    );
                    for nested in leaf.path.iter().skip(1) {
                        target = field_expr(
                            &nested.key,
                            Some(target.clone()),
                            false,
                            nested.ty.clone(),
                            evidence,
                        );
                    }
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(target),
                            value: leaf.value.clone(),
                        },
                        evidence: evidence.clone(),
                    }
                })
                .collect(),
        )
    }

    /// 常量的第 k 条 lane 就是它的第 k 段位（小端：低地址是低位）：`str xzr, [x, #off]` 清零两个相邻 int，两段都是 0。
    /// 零对任何 lane、任何字段类型都是零；非零只拆整数字段、且只在 64 位常量之内（再往后的位常量里没有）。
    fn constant_lane(
        value: &SemanticExpression,
        lane: i32,
        lane_bytes: i32,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let bits = super::semantic_constants::SemanticConstants::try_int64(value)?;
        if bits == 0 {
            return Some(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(0),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            });
        }
        let TypeConstraint::Integer { signedness, .. } = ty else {
            return None;
        };
        if lane_bytes >= 8 || (lane + 1) * lane_bytes > 8 {
            return None;
        }
        let width = lane_bytes * 8;
        let mask: u64 = (1u64 << width) - 1;
        let mut piece = (bits as u64 >> (lane * width)) & mask;
        if *signedness == Signedness::Signed && (piece >> (width - 1)) != 0 {
            piece |= !mask;
        }
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(piece as i64),
                written_to_register: false,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        })
    }

    /// `movi v.2s, #imm; ldr d; smax v.2s; str d` 把两个相邻 int 一起夹到下界。
    /// 访问宽度大于字段宽度，而且夹取的就是刚读出来的这一对。每个字段各写一次
    /// `Math.Max` / `Math.Min`。对不齐就不拆，仍按原来的单字段写。
    fn try_split_vector_integer_clamp(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
        field: &SemanticExpression,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
        statements: &[SemanticStatement],
    ) -> Option<Vec<SemanticStatement>> {
        let access_size = self.access_size(operation);
        let field_size = Self::byte_size(&field.ty);
        let (is_static, _) = field_parts(field);
        if is_static
            || !matches!(field_size, 2 | 4 | 8)
            || access_size <= field_size
            || access_size % field_size != 0
            || !(2..=4).contains(&(access_size / field_size))
        {
            return None;
        }
        let (bits, unsigned) = Self::is_plain_integer(&field.ty)?;
        let fields = self.resolvers.fields_adapter()?;
        let clamped = Self::defined_value(value, statements);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &clamped.kind
        else {
            return None;
        };
        let method = Self::clamp_method(name, unsigned)?;
        if arguments.len() < 2 {
            return None;
        }
        let source = Self::defined_value(&arguments[0], statements);
        let SemanticExpressionKind::Field { .. } = &source.kind else {
            return None;
        };
        if !Self::same_field(&source, field) {
            return None;
        }
        let immediate_expr = Self::defined_value(&arguments[1], statements);
        let immediate = super::semantic_constants::SemanticConstants::try_int64(&immediate_expr)?;
        if !Self::fits_integer(immediate, bits, unsigned) {
            return None;
        }
        let lane_count = access_size / field_size;
        let mut lanes: Vec<SemanticExpression> = vec![field.clone()];
        let field_key = field_key_of(field).cloned()?;
        for index in 1..lane_count {
            let next = fields.find_instance_field(
                &field_key.declaring_type,
                binding.offset + (index * field_size) as i64,
                Some(&field_key.declaring_type),
            )?;
            if !Self::same_integer(&next.ty, &field.ty) {
                return None;
            }
            lanes.push(field_expr(
                &next.key,
                field_receiver(field),
                false,
                next.ty.clone(),
                evidence,
            ));
        }
        let math = TypeKey::new("mscorlib.dll", "System", "Math");
        Some(
            lanes
                .iter()
                .map(|lane| SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(lane.clone()),
                        value: Arc::new(call_expr(
                            Some(MethodKey::new(math.clone(), method)),
                            Arc::from(method),
                            None,
                            Arc::from(vec![
                                lane.clone(),
                                Self::fitted_constant(immediate, &lane.ty, evidence),
                            ]),
                            lane.ty.clone(),
                            evidence.clone(),
                        )),
                    },
                    evidence: evidence.clone(),
                })
                .collect(),
        )
    }

    /// 一次 W 字节写，值就是另一处同样 W 字节的一次读；写的位置上第一个字段比 W 窄。两边的 [偏移, 偏移+W) 都按 metadata 布局
    /// 切成相邻字段，逐个宽度、种类对得上，就是逐字段拷贝 `dst.f_i = src.g_i`。中途落进字段、宽度或种类对不上就不拆。
    fn try_split_wide_field_copy(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
        value_index: i32,
        field: &SemanticExpression,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
        statements: &[SemanticStatement],
    ) -> Option<Vec<SemanticStatement>> {
        let access_size = self.access_size(operation);
        let (is_static, _) = field_parts(field);
        if is_static || !matches!(access_size, 8 | 16) {
            return None;
        }
        let fields = self.resolvers.fields_adapter()?;
        let first_width = Self::field_bytes(&field.ty, &*fields)?;
        if first_width >= access_size
            || value_index < 0
            || value_index as usize >= operation.inputs.len()
        {
            return None;
        }
        let load = self.definition(operation.inputs[value_index as usize])?;
        if load.opcode != MachineOpcode::Load || self.access_size(&load) != access_size {
            return None;
        }
        let source_binding = self.resolved_field(&load)?;
        if !source_binding.can_rewrite() || source_binding.value.is_static {
            return None;
        }
        let source = Self::defined_value(value, statements);
        let SemanticExpressionKind::Field {
            key: source_key,
            receiver: Some(source_receiver),
            is_static: source_is_static,
            ..
        } = &source.kind
        else {
            return None;
        };
        if *source_is_static || source_key.name.as_ref() != source_binding.value.field.name.as_ref()
        {
            return None;
        }
        let field_key = field_key_of(field).cloned()?;
        let mut copies: Vec<SemanticStatement> = Vec::new();
        let mut covered: i64 = 0;
        while covered < access_size as i64 {
            let target = fields.find_instance_field(
                &field_key.declaring_type,
                binding.offset + covered,
                Some(&field_key.declaring_type),
            )?;
            let origin = fields.find_instance_field(
                &source_key.declaring_type,
                source_binding.value.offset + covered,
                Some(&source_key.declaring_type),
            )?;
            let width = Self::field_bytes(&target.ty, &*fields)?;
            if Self::field_bytes(&origin.ty, &*fields) != Some(width)
                || !TypeConstraintShape::same(Some(&target.ty), Some(&origin.ty))
                || covered + width as i64 > access_size as i64
            {
                return None;
            }
            copies.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(field_expr(
                        &target.key,
                        field_receiver(field),
                        false,
                        target.ty.clone(),
                        evidence,
                    )),
                    value: Arc::new(field_expr(
                        &origin.key,
                        Some((**source_receiver).clone()),
                        false,
                        origin.ty.clone(),
                        evidence,
                    )),
                },
                evidence: evidence.clone(),
            });
            covered += width as i64;
        }
        if copies.len() > 1 { Some(copies) } else { None }
    }

    fn field_bytes(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(if khymics_frontend::disasm::call_abi::is_arm32() { 4 } else { 8 })
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                lookup.unboxed_instance_size(key, Some(key))
            }
            _ => {
                let bytes = Self::byte_size(ty);
                if bytes > 0 { Some(bytes) } else { None }
            }
        }
    }

    fn defined_value(
        expression: &SemanticExpression,
        statements: &[SemanticStatement],
    ) -> SemanticExpression {
        let mut current = expression.clone();
        for _depth in 0..4 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let local_id = *id;
            let mut defined: Option<SemanticExpression> = None;
            for statement in statements.iter().rev() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: t, .. } if *t == local_id)
                    {
                        defined = Some((**value).clone());
                        break;
                    }
                }
            }
            match defined {
                Some(value) => current = value,
                None => return current,
            }
        }
        current
    }

    fn clamp_method(name: &str, unsigned: bool) -> Option<&'static str> {
        match (name, unsigned) {
            ("arm64.smax", false) => Some("Max"),
            ("arm64.smin", false) => Some("Min"),
            ("arm64.umax", true) => Some("Max"),
            ("arm64.umin", true) => Some("Min"),
            _ => None,
        }
    }

    fn is_plain_integer(ty: &TypeConstraint) -> Option<(i32, bool)> {
        if let TypeConstraint::Integer {
            width, signedness, ..
        } = ty
        {
            if matches!(width, 16 | 32 | 64) {
                return Some((*width, *signedness == Signedness::Unsigned));
            }
        }
        None
    }

    fn same_integer(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    ..
                },
                TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    ..
                },
            ) => aw == bw && asg == bsg,
            _ => false,
        }
    }

    fn same_field(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let (lk, lr) = field_parts(left);
        let (rk, rr) = field_parts(right);
        lk == rk && Self::same_receiver(lr.as_ref(), rr.as_ref())
    }

    fn same_receiver(
        left: Option<&SemanticExpression>,
        right: Option<&SemanticExpression>,
    ) -> bool {
        match (left, right) {
            (
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Parameter { index: a, .. },
                    ..
                }),
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Parameter { index: b, .. },
                    ..
                }),
            ) => a == b,
            _ => left == right,
        }
    }

    fn fits_integer(bits: i64, width: i32, unsigned: bool) -> bool {
        if width >= 64 {
            return true;
        }
        if unsigned {
            return bits >= 0 && (bits as u64) < (1u64 << width);
        }
        let limit = 1i64 << (width - 1);
        bits >= -limit && bits < limit
    }

    fn fitted_constant(
        bits: i64,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let value = match ty {
            TypeConstraint::Integer {
                width,
                signedness: Signedness::Unsigned,
                ..
            } if *width <= 32 => ConstValue::U32(bits as u32),
            TypeConstraint::Integer { width, .. } if *width <= 32 => ConstValue::I32(bits as i32),
            _ => ConstValue::I64(bits),
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value,
                written_to_register: false,
            },
            ty: ty.clone(),
            evidence: evidence.clone(),
        }
    }

    fn byte_size(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Integer { width, .. } if *width > 0 => ((width + 7) / 8).max(1),
            TypeConstraint::Enum { underlying, .. } => Self::byte_size(underlying),
            TypeConstraint::Float { width, .. } if *width > 0 => ((width + 7) / 8).max(1),
            _ => 0,
        }
    }

    fn is_integer_or_bool(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        )
    }

    fn is_integer_zero(value: &SemanticExpression) -> bool {
        super::semantic_constants::SemanticConstants::try_int64(value) == Some(0)
    }

    fn try_create_field(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
        proof: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let receiver: Option<Arc<SemanticExpression>> = if !binding.is_static {
            // 地址链分解出真宿主时用它当接收者：原值可能是"字段指针"局部
            // （`str x0, [x19, #96]!` 的写回结果 x19 = this + 96），而字段是按名字发射的，
            // 名字已经决定地址——继续用那个局部会写出 `x20._tileParts` 这种
            // "指针指向字段而不是对象"的成员访问。
            if let Some(base_receiver) = binding.base_receiver {
                Some(self.value(base_receiver))
            } else {
                let receiver_index = binding.receiver_input_index?;
                self.try_input(operation, receiver_index, None)
            }
        } else {
            None
        };
        // 静态字段无接收者也成立。
        let field_ty = binding
            .field_type
            .clone()
            .unwrap_or_else(|| self.field_type_from_operation(operation, binding));
        Some(Arc::new(field_expr(
            &binding.field,
            receiver.as_deref().cloned().map(|expr| expr.clone()),
            binding.is_static,
            field_ty,
            &operation.evidence.union(proof),
        )))
    }

    fn field_type_from_operation(
        &self,
        operation: &SsaOperation,
        binding: &FieldOffsetBinding,
    ) -> TypeConstraint {
        if !operation.outputs.is_empty() {
            return self.output_type(operation).clone();
        }
        if let Some(value_index) = binding.value_input_index {
            if value_index >= 0 && (value_index as usize) < operation.inputs.len() {
                if let Some(value) = self
                    .source
                    .values
                    .get(&operation.inputs[value_index as usize])
                {
                    return value.ty.clone();
                }
            }
        }
        TypeConstraint::Unknown {
            evidence: operation.evidence.clone(),
        }
    }

    /// 诊断（`IL2CPP_TRACE_ARRAY=1`）：重放数组元素写路径的判定链。
    /// `pre` 在各数组路径尝试之前、`post` 在全部拒绝之后；同一 store 的
    /// 前后两行与成功样本的一行一对照，就能看出是哪一步（属性缺失 / 类型没铺到 /
    /// 元素认不出）把它推给了字段解析。
    /// NOTE(port): landed 前半未收此成员（C# Resolution.cs:899），此处补齐；
    /// `IL2CPP_TRACE_*` 在本仓其余 partial 里多作省略，但本方法无副作用、可独立落地，故按 C# 原样写。
    #[allow(dead_code)]
    fn trace_array_state(&self, operation: &SsaOperation, phase: &str) {
        if operation.opcode != MachineOpcode::Store {
            return;
        }
        let receiver_index = self
            .try_attribute_int(operation, "addressInput")
            .unwrap_or(0);
        if receiver_index < 0 || receiver_index as usize >= operation.inputs.len() {
            return;
        }
        let value_index = self
            .try_attribute_int(operation, "valueInput")
            .unwrap_or(-1);
        let displacement = self
            .try_attribute_int(operation, "displacement")
            .unwrap_or(-1);
        let base_expression = self.value(operation.inputs[receiver_index as usize]);
        let single = ManagedArrayType::is_single_dimensional(&base_expression.ty);
        let allocated = self.allocated_array_base(
            operation.inputs[receiver_index as usize],
            &operation.evidence,
        );
        let effective = allocated.as_deref().unwrap_or(&base_expression);
        let element = ManagedArrayType::try_element(&effective.ty);
        let stride = element
            .as_ref()
            .and_then(|element| self.element_stride(element));
        let attrs = match &operation.attributes {
            Some(map) if !map.is_empty() => map
                .iter()
                .map(|(key, value)| format!("{key}={value}"))
                .collect::<Vec<_>>()
                .join(","),
            _ => "-".to_string(),
        };
        eprintln!(
            "[arr] {phase} {:?}\tdisp={displacement}\tvi={value_index}\tbaseIdx={receiver_index}\tsingle={single}\talloc={}\tbaseType={}\teffType={}\telem={}\tstride={}\tattrs={attrs}",
            operation.source_operation,
            if allocated.is_some() { "yes" } else { "no" },
            Self::format_trace_type(&base_expression.ty),
            Self::format_trace_type(&effective.ty),
            element
                .as_ref()
                .map(|element| Self::format_trace_type(element))
                .unwrap_or_else(|| "-".to_string()),
            stride
                .map(|size| size.to_string())
                .unwrap_or_else(|| "-".to_string()),
        );
    }

    /// 归因用：这次宽访存的宿主类型（实例字段表按它查）。
    /// NOTE(port): landed 前半未收此成员（C# Resolution.cs:941），此处补齐。
    #[allow(dead_code)]
    fn describe_owner_for_trace(&self, receiver: Option<&SemanticExpression>) -> String {
        let Some(receiver) = receiver else {
            return "-".to_string();
        };
        let mut current = receiver.clone();
        for _depth in 0..4 {
            if let TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } = &current.ty
            {
                return reference.name.to_string();
            }
            if let TypeConstraint::ManagedValue { ty: value, .. } = &current.ty {
                return format!("val {}", value.name);
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                let defined = {
                    self.known_values_cell
                        .borrow()
                        .get(&SsaValueId(*id))
                        .cloned()
                };
                if let Some(defined) = defined {
                    current = (*defined).clone();
                    continue;
                }
            }
            break;
        }
        format!("?{}", Self::type_constraint_kind_name(&current.ty))
    }

    /// NOTE(port): C# `FormatTraceType`（Resolution.cs:974）；`type.GetType().Name`
    /// 在 Rust 无对应，用变体名近似（仅诊断字符串）。
    #[allow(dead_code)]
    fn format_trace_type(ty: &TypeConstraint) -> String {
        match ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => {
                format!("ref {}", reference.name)
            }
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref), ..
            } => {
                format!("byref {}", by_ref.name)
            }
            TypeConstraint::ManagedValue { ty: value, .. } => format!("val {}", value.name),
            TypeConstraint::Integer {
                width, signedness, ..
            } => {
                format!("i{width}/{signedness:?}")
            }
            TypeConstraint::Unknown { .. } => "?".to_string(),
            other => Self::type_constraint_kind_name(other).to_string(),
        }
    }

    fn type_constraint_kind_name(ty: &TypeConstraint) -> &'static str {
        match ty {
            TypeConstraint::Unknown { .. } => "Unknown",
            TypeConstraint::Integer { .. } => "Integer",
            TypeConstraint::Float { .. } => "Float",
            TypeConstraint::NativePointer { .. } => "NativePointer",
            TypeConstraint::ManagedReference { .. } => "ManagedReference",
            TypeConstraint::ManagedByRef { .. } => "ManagedByRef",
            TypeConstraint::ManagedValue { .. } => "ManagedValue",
            TypeConstraint::Enum { .. } => "Enum",
            TypeConstraint::FunctionPointer { .. } => "FunctionPointer",
            TypeConstraint::Conflict { .. } => "Conflict",
        }
    }

    /// 诊断（`IL2CPP_TRACE_NARROW=1`）：比目标值类型窄的写收成了整颗赋值。后面补 0 就把别的分量清了（`x.y = a; x = new Vector2(b, 0f)`）。
    /// NOTE(port): landed 前半未收此成员（C# Resolution.cs:1616），此处补齐。
    #[allow(dead_code)]
    fn trace_narrow_write(
        &self,
        operation: &SsaOperation,
        target: &SemanticExpression,
        value: &SemanticExpression,
        nested: bool,
    ) {
        if crate::cached_env!("IL2CPP_TRACE_NARROW") != Some("1") {
            return;
        }
        let TypeConstraint::ManagedValue { ty, .. } = &target.ty else {
            return;
        };
        let Some(fields) = self.resolvers.fields_adapter() else {
            return;
        };
        let Some(size) = fields.unboxed_instance_size(ty, None) else {
            return;
        };
        let access = self.access_size(operation);
        if size > access {
            eprintln!(
                "[narrow-write] {} {} size={size} access={access} value={}{} {}",
                self.source.method,
                ty.name,
                Self::type_constraint_kind_name(&value.ty),
                if nested { " nested" } else { "" },
                attribute(operation, "operand-text").unwrap_or(""),
            );
        }
    }

    pub(crate) fn lower_call(
        &mut self,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) {
        self.dropped_frame_structure_return.set(false);
        self.dropped_structure_return = None;
        // 目标只有一条 ret：调用没有返回值，也没有副作用。寄存器效果已在提升时保留。
        if attribute(operation, "empty-ret") == Some("true") {
            return;
        }

        let target = self.resolved_call(operation);
        if let Some(target_fact) = &target
            && target_fact.can_rewrite()
            && let Some(managed_call) =
                self.try_create_managed_call(operation, &target_fact.value, &target_fact.evidence)
        {
            let via_shared_buffer = target_fact
                .value
                .shared_generic_return_input_index
                .is_some()
                || target_fact
                    .value
                    .shared_generic_return_stack_offset
                    .is_some();
            self.emit_call_result(operation, managed_call, statements, via_shared_buffer);
            return;
        }

        if let Some((helper, helper_evidence)) = self.try_resolve_helper(operation) {
            // 描出的 4×4 浮点乘法不是普通 helper 表达式；形状对不上再退回 unknown call。
            if helper.operation == RuntimeOperation::FloatAggregateMultiply {
                if let Some(multiply) =
                    self.try_lower_outlined_float_multiply(operation, &helper, &helper_evidence)
                {
                    self.emit_call_result(operation, multiply, statements, false);
                    return;
                }
            } else {
                if helper.operation == RuntimeOperation::Throw {
                    let proof = operation.evidence.union(&helper_evidence);
                    let mapped = helper.map_arguments(&operation.inputs);
                    // 抛出 helper 自己造异常（il2cpp_codegen_raise_null_reference_exception）→ `throw new T()`，这才是「运行时抛出」；
                    // 把调用方给的异常对象交给 Raise（il2cpp_codegen_raise_exception(ex, method)）→ `throw ex`，那是源码里的 throw
                    // （或 finally 之后的 RETHROW_IF_UNHANDLED），不论 ex 是怎么算出来的。两种以前都标成运行时抛出，用的地方只好按值的形状猜：
                    // catch 里的 `throw Factory.Create(…, ex)`（值是一次调用）被当成展开残渣剥掉，处理器成了空的 `catch { }`（Newtonsoft 十几处）。
                    let raised = helper
                        .managed_type
                        .as_ref()
                        .filter(|_| helper.argument_count == Some(0) || mapped.is_empty())
                        .map(|exception_type| {
                            Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::NewObject {
                                    object_type: exception_type.clone(),
                                    arguments: Self::exception_message_arguments(&helper, &proof),
                                    parameter_types: Arc::from(Vec::new()),
                                    members: Arc::from(Vec::new()),
                                    collection_items: Arc::from(Vec::new()),
                                },
                                ty: TypeConstraint::ManagedReference {
                                    ty: Some(exception_type.clone()),
                                    evidence: proof.clone(),
                                },
                                evidence: proof.clone(),
                            })
                        });
                    let thrown: Option<Arc<SemanticExpression>> = match raised.clone() {
                        Some(raised) => Some(raised),
                        None if !mapped.is_empty() => Some(self.value(mapped[0])),
                        None => None,
                    };
                    if let Some(thrown) = thrown {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Throw {
                                value: thrown,
                                runtime_raised: raised.is_some(),
                                is_rethrow: false,
                            },
                            evidence: proof,
                        });
                        return;
                    }
                }

                // 数组分配按形状降层更准：单维读 (klass, n)，多维（GenArrayNew）回头读帧上的 dims 数组。
                // helper 只告诉我们"这是 array_new"，尺寸还得从调用点读。
                if helper.operation == RuntimeOperation::ArrayNew
                    && let Some(bound_array_allocation) = self.try_lower_array_allocation(operation)
                {
                    self.emit_call_result(operation, bound_array_allocation, statements, false);
                    return;
                }

                let helper_expression =
                    self.lower_helper_expression(operation, &helper, &helper_evidence);
                self.emit_call_result(operation, helper_expression, statements, false);
                return;
            }
        }

        // 数组分配的 helper 在 stripped 镜像里没有符号，按名字授权的 helper 表绑不上。
        // 它的两个实参已经把「建一个多长的什么数组」说清楚了，不该退化成占位调用。
        if let Some(array_allocation) = self.try_lower_array_allocation(operation) {
            self.emit_call_result(operation, array_allocation, statements, false);
            return;
        }

        // 间接调用（blr）静态解析不出目标，但它通常是虚方法 / 接口方法分发的内联代码。
        // 用可识别的名字标出、并让 target（methodPtr）留在参数末尾（ArityUnknownArguments
        // 保序、target 是最大索引的输入且必有定义），交给 VirtualDispatchFolding 在拥有完整
        // CFG 的地方识别、命名，并把整段分发内联折叠成一次方法调用。
        if attribute(operation, "indirect") == Some("true") {
            let (indirect_arguments, indirect_elided) = self.arity_unknown_arguments(operation);
            let indirect_structure_return = self.dropped_structure_return.clone();
            let mut intrinsic = SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("call.indirect"),
                    arguments: indirect_arguments,
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: indirect_structure_return,
                    calls_resolved_method: false,
                    float_registers: self.dropped_float_registers.clone(),
                    argument_registers: self.argument_registers.clone(),
                    usage_method: None,
                    usage_field: None,
                },
                ty: self.output_type(operation).clone(),
                evidence: EvidenceSet::empty(),
            };
            intrinsic.evidence = self.with_elision_note(&operation.evidence, indirect_elided);
            self.emit_call_result(operation, Arc::new(intrinsic), statements, false);
            return;
        }

        let (display_name, display_evidence) = self.candidate_call_name(operation, target.as_ref());
        if khymics_frontend::disasm::call_abi::is_arm32()
            && let Some(lowered) =
                self.try_lower_arm32_named_native(operation, display_name.as_ref(), &display_evidence)
        {
            self.emit_call_result(operation, lowered, statements, false);
            return;
        }
        let (arguments, elided) = self.arity_unknown_arguments(operation);
        let unknown_structure_return = self.dropped_structure_return.clone();
        let unresolved_target = if display_name.as_ref() == "unknown" {
            self.resolvers
                .addresses
                .as_ref()
                .and_then(|resolver| resolver.resolve_address(self.source, operation))
        } else {
            None
        };
        if let Some(census) = super::unknown_call_census::UnknownCallCensus::current()
            && let Some(census_target) = &unresolved_target
            && census_target.confidence != EvidenceConfidence::Unknown
        {
            let result_used = operation
                .outputs
                .iter()
                .any(|output| self.used_values.contains(output));
            census.record(
                census_target.value,
                &self.source.method.to_string(),
                arguments.len() as i32,
                result_used,
                &super::unknown_call_census::UnknownCallCensus::site_addresses(&operation.evidence),
            );
        }

        // 名字都认出来了还发成占位调用，是最值得追的一类降级：读者看到的不是
        // `x.M()` 而是一句 intrinsic。如实记下卡在哪一步，免得只能靠猜。
        if display_name.as_ref() != "unknown" {
            let message = match &target {
                None => "只认出名字，没有调用绑定".to_string(),
                Some(target_fact) => format!(
                    "置信度 {:?}，接收者寄存器 {}，实参寄存器 [{}]，调用点入参 {} 个",
                    target_fact.confidence,
                    target_fact
                        .value
                        .receiver_input_index
                        .map(|index| index.to_string())
                        .unwrap_or_else(|| "无".to_string()),
                    target_fact
                        .value
                        .argument_input_indices
                        .iter()
                        .map(|index| index.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    operation.inputs.len(),
                ),
            };
            self.source.diagnostics.info(
                Arc::from("SEM_CALL_PLACEHOLDER"),
                Arc::from(format!("{display_name} 发成占位调用：{message}")),
                None,
            );
        }

        let mut call_evidence =
            self.with_elision_note(&operation.evidence.union(&display_evidence), elided);
        // 目标不在 script.json（描出去的 finally 清理函数就是这样）时把地址留下。
        // 名字仍是 call.unknown，后面的趟才能按函数体把清理调用展开。
        if let Some(unresolved) = &unresolved_target
            && unresolved.confidence != EvidenceConfidence::Unknown
        {
            let target_address = unresolved.value;
            let mut ev = EvidenceRef::new(
                EvidenceSourceKind::Instruction,
                unresolved.confidence,
                Arc::from("call.target"),
                Arc::from(format!("0x{target_address:X}")),
            );
            ev.address_start = Some(target_address);
            ev.address_end = Some(target_address + 4);
            call_evidence = call_evidence.add(ev);
        }
        // The decoder's direct branch target is a stronger fact than an
        // address-resolver candidate (which may come from a stripped script
        // row).  Preserve it independently so the native provenance gate can
        // reject the whole-program signature fan-out when the address has no
        // unique managed metadata row.
        if let Some(instruction_target) = Self::try_instruction_target(operation) {
            // The decoder has an exact PC-relative branch destination even when
            // the metadata/address resolver cannot find a script.json row (for
            // example stripped shared-generic entries).  Preserve that native
            // identity on the RuntimeIntrinsic so MethodInfoCallFolding can
            // consult INamedMethodResolver.MethodAt before falling back to the
            // cartesian signature index.  This is instruction-level fact, not
            // an AI guess; MethodAt still requires a unique metadata row and
            // TryMatch must prove the ABI map.
            let mut ev = EvidenceRef::new(
                EvidenceSourceKind::Instruction,
                EvidenceConfidence::Fact,
                Arc::from("call.target"),
                Arc::from(format!("0x{instruction_target:X}")),
            );
            ev.address_start = Some(instruction_target);
            ev.address_end = Some(instruction_target + 4);
            call_evidence = call_evidence.add(ev);
        }

        let native_arity = Self::native_import_arity(&display_name);
        let native_operation = Self::native_import_operation(&display_name);
        let trimmed_arguments: Arc<[SemanticExpression]> = match native_arity {
            Some(arity) if arguments.len() > arity as usize => {
                Arc::from(&arguments[..arity as usize])
            }
            _ => arguments.clone(),
        };
        let is_mem_block = matches!(display_name.as_ref(), "memcpy" | "memmove" | "memset");
        let intrinsic = SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(format!("call.{display_name}")),
                arguments: trimmed_arguments.clone(),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: if is_mem_block {
                    None
                } else {
                    unknown_structure_return
                },
                calls_resolved_method: false,
                float_registers: if native_arity.is_none() {
                    self.dropped_float_registers.clone()
                } else {
                    Arc::from(Vec::new())
                },
                argument_registers: if native_arity.is_none()
                    && !self.argument_registers.is_empty()
                    && self.argument_registers.len() == trimmed_arguments.len()
                {
                    self.argument_registers.clone()
                } else {
                    Arc::from(Vec::new())
                },
                usage_method: None,
                usage_field: None,
            },
            ty: self.output_type(operation).clone(),
            evidence: call_evidence,
        };
        let _ = native_operation;
        self.emit_call_result(operation, Arc::new(intrinsic), statements, false);
    }

    /// 签名由平台 ABI 定死的原生导入各收几个实参。libc 的内存块函数三个；Itanium C++ 异常 ABI 的几个入口按它的原型——
    /// `__cxa_begin_catch(void* exc)` 那一个实参是展开器交给落地点的异常对象指针（x0），不是本方法算出来的值，
    /// 记成零个：留着的话落地点入口上搬 x0 / x1 的拷贝一直有人读，蹦床合不掉，同一个处理器被认成好几个。
    fn native_import_arity(name: &str) -> Option<i32> {
        match name {
            "memcpy" | "memmove" | "memset" => Some(3),
            "__cxa_begin_catch"
            | "__cxa_end_catch"
            | "__cxa_rethrow"
            | "__clang_call_terminate"
            | "_ZSt9terminatev" => Some(0),
            "__cxa_allocate_exception" | "__cxa_free_exception" | "_Unwind_Resume" => Some(1),
            "__cxa_throw" => Some(3),
            _ => None,
        }
    }

    fn native_import_operation(name: &str) -> Option<RuntimeOperation> {
        match name {
            "_Unwind_Resume" => Some(RuntimeOperation::UnwindResume),
            "__clang_call_terminate" | "_ZSt9terminatev" => Some(RuntimeOperation::Terminate),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_pack_arm32_split_argument(
        &self,
        operation: &SsaOperation,
        input_index: i32,
        declared: &TypeConstraint,
        stack_offset: i32,
        size: i32,
        register_words: i32,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let mut words: Vec<SemanticExpression> = Vec::new();
        for offset in 0..register_words {
            let value = self.try_input(operation, input_index + offset, None)?;
            words.push((*value).clone());
        }
        let word_ty = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Unsigned,
            evidence: operation.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let remaining = size - register_words * 4;
        let mut offset = stack_offset;
        while offset < stack_offset + remaining {
            words.push(
                super::stack_argument_binding::StackArgumentBinding::placeholder(
                    offset,
                    4,
                    word_ty.clone(),
                    &operation.evidence,
                    false,
                    false,
                ),
            );
            offset += 4;
        }
        super::integer_aggregate_argument_packing::IntegerAggregateArgumentPacking::try_pack_arm32_words(
            declared,
            size,
            &words,
            fields,
            None,
            &operation.evidence,
        )
    }

    pub(crate) fn try_instruction_target(operation: &SsaOperation) -> Option<u64> {
        let text = attribute(operation, "target")?;
        if text.is_empty() {
            return None;
        }
        let normalized = if text.len() >= 2 && text[..2].eq_ignore_ascii_case("0x") {
            &text[2..]
        } else {
            text
        };
        u64::from_str_radix(normalized, 16)
            .ok()
            .filter(|target| *target != 0)
    }

    fn try_create_managed_call(
        &mut self,
        operation: &SsaOperation,
        target: &CallTargetBinding,
        proof: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let mut receiver: Option<Arc<SemanticExpression>> = None;
        if let Some(receiver_index) = target.receiver_input_index {
            // 先把接收者是否已绑定的判定克隆出来放掉借用，再走下面的适配器查询链：
            // `&&` 审视式的临时借用会活过整条链（同 `this` 克隆出的先例）。
            let receiver_bound = self.method_model.receiver_value.is_some_and(|own| {
                let bound = { self.known_values_cell.borrow().contains_key(&own) };
                bound
            });
            let can_revive_self = receiver_bound
                && target.method.as_ref().is_some_and(|method| {
                    TypeKey::same_definition(
                        &self.source.method.declaring_type,
                        &method.declaring_type,
                    ) || self
                        .resolvers
                        .fields_adapter()
                        .and_then(|fields| {
                            fields.is_assignable_to(
                                &self.source.method.declaring_type,
                                &method.declaring_type,
                                Some(&self.source.method.declaring_type),
                            )
                        })
                        .unwrap_or(false)
                });
            let needed = target
                .method
                .as_ref()
                .map(|method| TypeConstraint::ManagedReference {
                    ty: Some(method.declaring_type.clone()),
                    evidence: operation.evidence.clone(),
                });
            if let Some(eliminated) = self.try_eliminated_argument(
                operation,
                receiver_index,
                1,
                needed.as_ref(),
                can_revive_self,
            ) {
                receiver = Some(self.eliminated_receiver(operation, target));
                if Self::trace_eliminated_enabled() {
                    eprintln!(
                        "[dead-arg]   接收者 {:?} 写成 {}",
                        target.method,
                        if matches!(
                            receiver.as_ref().map(|expr| &expr.kind),
                            Some(SemanticExpressionKind::Unknown { .. })
                        ) {
                            "未知"
                        } else {
                            "this"
                        },
                    );
                }
                let _ = eliminated;
            } else if let Some(input) = self.try_input(operation, receiver_index, None) {
                receiver = Some(input);
            } else {
                return None;
            }
        }

        // 形参类型是被调用方的事实，比"这个寄存器看起来是什么"更可靠。传进去以后 `1` 会按
        // bool 写成 `true`、按枚举写成枚举成员，实参局部也能收到被调用方要求的类型。
        let declared: Arc<[TypeConstraint]> = target.parameter_types.clone();
        let arm32_split: Vec<Option<(i32, i32, i32)>> =
            if khymics_frontend::disasm::call_abi::is_arm32() {
                let mut result = vec![None; declared.len()];
                if let Some(fields) = self.resolvers.fields_adapter() {
                    let abi_types: Vec<khymics_frontend::disasm::aapcs64_models::Aapcs64Type> =
                        declared
                            .iter()
                            .map(|ty| fields.classify_parameter(ty))
                            .collect();
                    let return_type = target
                        .return_type
                        .as_ref()
                        .and_then(|ty| fields.try_classify_value_type_return(ty))
                        .unwrap_or_else(
                            khymics_frontend::disasm::aapcs64_models::Aapcs64Type::pointer,
                        );
                    let parameters: Vec<
                        khymics_frontend::disasm::aapcs64_models::Aapcs64Parameter,
                    > = abi_types
                        .iter()
                        .enumerate()
                        .map(|(index, ty)| {
                            khymics_frontend::disasm::aapcs64_models::Aapcs64Parameter::new(
                                format!("p{index}"),
                                ty.clone(),
                            )
                        })
                        .collect();
                    let signature =
                        khymics_frontend::disasm::aapcs64_models::Aapcs64MethodSignature::full(
                            return_type,
                            parameters,
                            target.receiver_input_index.is_some(),
                            false,
                            false,
                        );
                    let layout = khymics_frontend::disasm::call_abi::classify(&signature);
                    let mut parameter_index = 0usize;
                    for parameter in &layout.parameters {
                        if parameter.parameter.hidden_kind
                            != khymics_frontend::disasm::aapcs64_models::Aapcs64HiddenArgumentKind::None
                        {
                            continue;
                        }
                        if parameter_index >= result.len() {
                            break;
                        }
                        let location = &parameter.location;
                        let register_words = location.registers.len() as i32;
                        if location.kind
                            == khymics_frontend::disasm::aapcs64_models::Aapcs64LocationKind::GeneralRegisters
                            && let Some(stack_offset) = location.stack_offset
                            && location.size > register_words * 4
                            && register_words > 0
                        {
                            result[parameter_index] =
                                Some((stack_offset, location.size, register_words));
                        }
                        parameter_index += 1;
                    }
                }
                result
            } else {
                Vec::new()
            };
        let mut arguments: Vec<SemanticExpression> = Vec::new();
        for (index, input_index) in target.argument_input_indices.iter().enumerate() {
            let declared_type: Option<&TypeConstraint> = declared.get(index);
            let is_unknown_or_conflict = declared_type.is_some_and(|ty| {
                matches!(
                    ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            });
            if declared_type.is_some() && !is_unknown_or_conflict {
                let ty = declared_type.unwrap();
                if let Some(surviving) = self.try_eliminated_argument(
                    operation,
                    *input_index,
                    self.argument_register_count(ty),
                    Some(ty),
                    false,
                ) {
                    arguments.push(match surviving {
                        Some(expression) => (*expression).clone(),
                        None => SemanticExpression {
                            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
                            ty: ty.clone(),
                            evidence: operation.evidence.clone(),
                        },
                    });
                    continue;
                }
            }
            if let Some(Some((stack_offset, size, register_words))) =
                arm32_split.get(index).copied()
                && let Some(declared_type) = declared.get(index)
                && matches!(declared_type, TypeConstraint::ManagedValue { .. })
                && let Some(fields) = self.resolvers.fields_adapter()
                && let Some(packed) = self.try_pack_arm32_split_argument(
                    operation,
                    *input_index,
                    declared_type,
                    stack_offset,
                    size,
                    register_words,
                    fields.as_ref(),
                )
            {
                arguments.push((*packed).clone());
                continue;
            }
            match self.try_argument(operation, *input_index, declared_type) {
                Some(argument) => arguments.push((*argument).clone()),
                None => return None,
            }
        }

        let name: Arc<str> = if target.display_name.trim().is_empty() {
            match &target.method {
                Some(method) => Arc::from(method.to_string()),
                None => Arc::from("unknown"),
            }
        } else {
            target.display_name.clone()
        };
        let instance = self.proven_instance(operation, target);
        let instance_return = self.proven_instance_return(Some(target), instance.as_ref());
        let mut shared_return_buffer: Option<Arc<SemanticExpression>> = None;
        if let Some(shared_ret_index) = target.shared_generic_return_input_index
            && let Some(shared_slot) = self.try_input(operation, shared_ret_index, None)
        {
            shared_return_buffer = Some(
                if matches!(shared_slot.kind, SemanticExpressionKind::Local { .. })
                    && self.is_frame_address(&shared_slot, 0)
                {
                    self.frame_address_expression(&shared_slot)
                } else {
                    shared_slot
                },
            );
        } else if let Some(shared_ret_stack) = target.shared_generic_return_stack_offset {
            let stack_proof = operation.evidence.union(proof);
            let int_type = TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                evidence: stack_proof.clone(),
                is_character: false,
                is_zero_literal: false,
            };
            shared_return_buffer = Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("stack.argument"),
                    arguments: Arc::from(vec![SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: khymics_core::ir::ConstValue::I64(shared_ret_stack),
                            written_to_register: false,
                        },
                        ty: int_type.clone(),
                        evidence: stack_proof.clone(),
                    }]),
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
                ty: int_type,
                evidence: stack_proof,
            }));
        }
        let call_name: Arc<str> = if instance
            .as_ref()
            .is_some_and(|found| found.is_constructed())
        {
            Arc::from(
                super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                    &name,
                ),
            )
        } else {
            name.clone()
        };

        let return_type = if let Some(instance_return) = &instance_return
            && (Self::same_abi_class(target.return_type.as_ref(), Some(instance_return))
                || self
                    .closes_declared_register_value(target.return_type.as_ref(), instance_return)
                || self.reference_only_instance_of_undeclared(
                    target,
                    instance.as_ref(),
                    instance_return,
                )
                || shared_return_buffer.is_some())
        {
            instance_return.clone()
        } else if let Some(declared_return) = &target.return_type {
            declared_return.clone()
        } else {
            self.output_type(operation).clone()
        };

        let instance_value_return = match &instance_return {
            Some(TypeConstraint::ManagedValue { ty, .. }) => Some(ty.clone()),
            _ => None,
        };
        let bound_arguments: Arc<[SemanticExpression]> = Arc::from(arguments.clone());
        let parameter_types = self.instance_parameter_types(
            &declared,
            instance.as_ref(),
            Some(&bound_arguments),
            target.shared_generic_pointer_param_mask,
        );
        let receiver_read = target
            .receiver_input_index
            .map(|read| self.receiver_register_read(operation, read))
            .unwrap_or(None);

        let mut call = SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Self::with_proven_instance(target.method.clone(), instance.clone()),
                display_name: call_name,
                receiver,
                arguments: Arc::from(arguments),
                dispatch: target.dispatch,
                parameter_types,
                structure_return: shared_return_buffer,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
                inlined_field: None,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return,
                usage_instance: None,
                receiver_read,
                limited_argument: None,
                is_fully_shared_callee: target.is_fully_shared_callee,
                shared_generic_pointer_param_mask: target.shared_generic_pointer_param_mask,
            },
            ty: return_type,
            evidence: operation.evidence.union(proof),
        };

        let hidden_type_arguments = self.hidden_method_type_arguments(operation, target);
        if !hidden_type_arguments.is_empty() {
            let known_return = self
                .literal_return(target, instance.as_ref())
                .or_else(|| instance_return.clone());
            call = (*super::method_info_call_folding::MethodInfoCallFolding::with_method_type_arguments(
                Arc::new(call),
                &hidden_type_arguments,
                known_return,
            ))
            .clone();
        }

        if instance.is_none()
            && let Some(hidden) = self.ambiguous_method_info(operation, target)
        {
            if let SemanticExpressionKind::Call {
                hidden_method_info, ..
            } = &mut call.kind
            {
                *hidden_method_info = Some(self.value(hidden));
            }
        } else if instance.is_none()
            && let Some(stated) = self.stated_object_instance(operation, target)
        {
            if let SemanticExpressionKind::Call {
                method,
                display_name,
                generic_arguments_proven,
                ..
            } = &mut call.kind
            {
                *method = Some(stated);
                *display_name = Arc::from(
                    super::shared_generic_use_folding::SharedGenericUseFolding::strip_shared_suffix(
                        display_name,
                    ),
                );
                *generic_arguments_proven = true;
            }
        } else if instance.is_none()
            && let Some(on_stack) = target.runtime_method_stack_offset
            && operation.opcode != MachineOpcode::TailCall
            && !Self::disabled_stack_passed_instance()
        {
            // 隐藏的 MethodInfo* 按签名排在出参区里，输入寄存器里找不到它：这次调用的实例等出参区那一格的值认出来再定。
            // 尾调用（b）的出参区是本方法自己的入参区，不在这套坐标里，不记。
            if let SemanticExpressionKind::Call {
                runtime_method_stack_offset,
                ..
            } = &mut call.kind
            {
                *runtime_method_stack_offset = Some(on_stack);
            }
        }

        Some(Arc::new(call))
    }

    /// 被调方的机器码读不读接收者那颗寄存器（`SemanticExpression.Call.ReceiverRead`）。原样带回、调用之后调用方又读的也算读：
    /// 值经被调方流到了结果里。判不出（间接调用、栈上的、没有入口事实）为 null。
    fn receiver_register_read(
        &mut self,
        operation: &SsaOperation,
        input_index: i32,
    ) -> Option<bool> {
        if input_index < 0
            || khymics_frontend::disasm::call_abi::is_any_stack_input(input_index).is_some()
            || self.callee_entry_use(operation).is_none()
        {
            return None;
        }
        let slots =
            Self::argument_slot_registers(operation, Self::indirect_target_input_index(operation))?;
        if input_index as usize >= slots.len() {
            return None;
        }
        let use_ = self.callee_entry_use(operation)?;
        let slot = slots[input_index as usize].as_str();
        Some(
            use_.reads(slot)
                || (use_.returns(slot)
                    && !use_.only_preserves(slot)
                    && self.reads_after_call_deep(operation, slot)),
        )
    }

    /// `IL2CPP_TRACE_DEADARG=1`：每个按机器码认成「调用点没给值」的实参（被调方、寄存器、那颗寄存器里留着什么）。
    fn trace_eliminated_enabled() -> bool {
        crate::cached_env!("IL2CPP_TRACE_DEADARG") == Some("1")
    }

    /// `IL2CPP_NO_STACK_PASSED_METHOD_INSTANCE=1`：经栈传的隐藏 `MethodInfo*` 不再记成调用的实例（开关验证用）。
    fn disabled_stack_passed_instance() -> bool {
        crate::cached_env!("IL2CPP_NO_STACK_PASSED_METHOD_INSTANCE") == Some("1")
    }

    /// <summary>这个实参在机器码里不存在：被调方按它自己的机器码不读这几颗传参寄存器（原样带回的也没人读），调用点上它们里面又不是一颗能当这个实参的值——
    /// 上一次调用留下的寄存器，而那次调用没有结果（写屏障、类初始化、返回 void 的方法）或结果的类型当不了这个形参；或者根本没有值。
    /// 链接时的死实参消除就是这样：定义可见的外部函数里用不到的形参，调用点上不再给它准备值（LLVM DeadArgumentElimination 对非本地函数的做法：
    /// 实参换成 poison）。<c>bl 写屏障; bl GenerateReward</c>：GenerateReward 不碰 this，x0 里是写屏障留下的。照寄存器里的东西去绑，
    /// 接收者就成了「写屏障的返回值」，那次写屏障也因此配不回它的字段写。
    /// 两类不算：调用点上专门算过值的寄存器（上一次调用之后有指令写它）——没开这种优化的构建里那就是源码的实参，被调方读不读都照写；
    /// 上一次调用的结果正好当得了这个实参（<c>GetFoo().Bar()</c>：结果留在 x0 里直接当接收者）——同样照写。
    /// registers：这个形参连着占几颗寄存器（HFA 的各个元素、两寄存器值的两格）；
    /// needed：这个实参要的类型（接收者是被调方的声明类型）；不知道为 None。
    /// 返回 Some(surviving) 表示已消除（surviving 为部分死亡 φ 中恢复出的同形参，None 表示落 Default）；None 表示未判定为可消除。
    /// NOTE(port): C# `IsEliminatedArgument` 是本方法的薄封装（丢弃 out 参数），Rust 侧以同一入口返回 Option 替代双门面。
    fn try_eliminated_argument(
        &mut self,
        operation: &SsaOperation,
        input_index: i32,
        registers: i32,
        needed: Option<&TypeConstraint>,
        allow_self_on_phi: bool,
    ) -> Option<Option<Arc<SemanticExpression>>> {
        let trace = Self::trace_eliminated_enabled();
        if input_index < 0
            || registers <= 0
            || khymics_frontend::disasm::call_abi::is_any_stack_input(input_index).is_some()
        {
            if trace {
                eprintln!(
                    "[dead-arg?] {} → {} 第 {} 路判不了：入口事实={} 传参寄存器={} 输入={}",
                    self.source.method,
                    attribute(operation, "target").unwrap_or(""),
                    input_index,
                    if self.callee_entry_use(operation).is_none() {
                        "无"
                    } else {
                        "有"
                    },
                    Self::argument_slot_registers(
                        operation,
                        Self::indirect_target_input_index(operation),
                    )
                    .map(|slots| slots.len().to_string())
                    .unwrap_or_else(|| "无".to_string()),
                    operation.inputs.len(),
                );
            }
            return None;
        }
        let Some(use_) = self.callee_entry_use(operation) else {
            if trace {
                eprintln!(
                    "[dead-arg?] {} → {} 第 {} 路判不了：入口事实=无 传参寄存器={} 输入={}",
                    self.source.method,
                    attribute(operation, "target").unwrap_or(""),
                    input_index,
                    Self::argument_slot_registers(
                        operation,
                        Self::indirect_target_input_index(operation),
                    )
                    .map(|slots| slots.len().to_string())
                    .unwrap_or_else(|| "无".to_string()),
                    operation.inputs.len(),
                );
            }
            return None;
        };
        let Some(slots) =
            Self::argument_slot_registers(operation, Self::indirect_target_input_index(operation))
        else {
            if trace {
                eprintln!(
                    "[dead-arg?] {} → {} 第 {} 路判不了：入口事实=有 传参寄存器=无 输入={}",
                    self.source.method,
                    attribute(operation, "target").unwrap_or(""),
                    input_index,
                    operation.inputs.len(),
                );
            }
            return None;
        };
        if input_index + registers > slots.len() as i32
            || input_index + registers > operation.inputs.len() as i32
        {
            if trace {
                eprintln!(
                    "[dead-arg?] {} → {} 第 {} 路判不了：入口事实=有 传参寄存器={} 输入={}",
                    self.source.method,
                    attribute(operation, "target").unwrap_or(""),
                    input_index,
                    slots.len(),
                    operation.inputs.len(),
                );
            }
            return None;
        }

        let mut all_left_over = true;
        let mut any_definitely_dead = false;
        let mut surviving_parameter: Option<Arc<SemanticExpression>> = None;
        for index in input_index..input_index + registers {
            let slot = slots[index as usize].as_str();
            if use_.reads(slot) {
                if trace {
                    eprintln!(
                        "[dead-arg?] {} → {} {} 被调方读",
                        self.source.method,
                        attribute(operation, "target").unwrap_or(""),
                        slot,
                    );
                }
                return None;
            }
            let handed_back = use_.returns(slot)
                && !use_.only_preserves(slot)
                && self.reads_after_call_deep(operation, slot);
            if handed_back {
                if trace {
                    eprintln!(
                        "[dead-arg?] {} → {} {} 被调方不读，照绑：原样带回、调用之后有人读",
                        self.source.method,
                        attribute(operation, "target").unwrap_or(""),
                        slot,
                    );
                }
                return None;
            }
            if self.is_definitely_killed_or_unbound(operation.inputs[index as usize]) {
                any_definitely_dead = true;
            }
            if self.is_left_over(
                operation.inputs[index as usize],
                needed,
                &mut indexmap::IndexSet::new(),
                allow_self_on_phi,
            ) {
                continue;
            }
            // 被调方不读该寄存器，而到达这里的 Phi 中至少有一臂被调用杀掉或未定义：
            // 合法代码绝不会在被调方真读该寄存器时任由一条路径留下死值。若其余有效臂全部指向同一形参（例如透传的枚举/对象形参），
            // 直接恢复该形参；否则落成 Default(needed)。
            if registers == 1
                && needed.is_some()
                && !allow_self_on_phi
                && let Some(one) =
                    self.try_partial_killed_phi(operation.inputs[index as usize], needed.unwrap())
            {
                surviving_parameter = one;
                continue;
            }
            all_left_over = false;
        }

        // 多寄存器形参（如 2 寄存器 HFA Vector2）：当被调方对全部通道均不读，且至少有一通道是已证被破坏/未绑定的死寄存器时
        // （例如 memcpy 破坏 v0 而 v1 仍留着 0f），调用点显然没有准备该实参（LLVM DAE），整颗实参落成 default。
        if !all_left_over && !(registers > 1 && any_definitely_dead) {
            if trace {
                eprintln!(
                    "[dead-arg?] {} → {} {} 被调方不读，照绑：里面是值 {}",
                    self.source.method,
                    attribute(operation, "target").unwrap_or(""),
                    slots[input_index as usize],
                    super::semantic_dump::type_name(
                        &self.value(operation.inputs[input_index as usize]).ty
                    ),
                );
            }
            return None;
        }

        if trace {
            eprintln!(
                "[dead-arg] {} → {} {} 里是 {}",
                self.source.method,
                attribute(operation, "target").unwrap_or(""),
                slots[input_index as usize..(input_index + registers) as usize].join(","),
                super::semantic_dump::type_name(
                    &self.value(operation.inputs[input_index as usize]).ty
                ),
            );
        }
        Some(surviving_parameter)
    }

    fn try_partial_killed_phi(
        &mut self,
        value: SsaValueId,
        needed: &TypeConstraint,
    ) -> Option<Option<Arc<SemanticExpression>>> {
        let phi = self.definition(value)?;
        if phi.opcode != MachineOpcode::Phi || phi.phi_inputs.is_empty() {
            return None;
        }
        let mut has_definitely_dead_arm = false;
        let mut common_parameter: Option<Arc<SemanticExpression>> = None;
        let mut all_non_dead_same_parameter = true;
        let mut visited: std::collections::HashSet<SsaValueId> =
            std::collections::HashSet::from([value]);
        let mut work: Vec<SsaValueId> = phi.phi_inputs.iter().map(|input| input.value).collect();
        while let Some(current) = work.pop() {
            if !visited.insert(current) {
                continue;
            }
            if visited.len() > 64 {
                return None;
            }
            if self.is_definitely_killed_or_unbound(current) {
                has_definitely_dead_arm = true;
                continue;
            }
            if let Some(nested) = self.definition(current)
                && nested.opcode == MachineOpcode::Phi
                && !nested.phi_inputs.is_empty()
            {
                let nested_inputs: Vec<SsaValueId> =
                    nested.phi_inputs.iter().map(|arm| arm.value).collect();
                work.extend(nested_inputs);
                continue;
            }
            if self.is_left_over(current, Some(needed), &mut indexmap::IndexSet::new(), false) {
                continue;
            }
            let candidate = self.value(current);
            if matches!(candidate.kind, SemanticExpressionKind::Parameter { index: i, .. } if i >= 0)
                && Self::parameter_matches_needed(&candidate.ty, needed)
            {
                match &common_parameter {
                    None => common_parameter = Some(candidate),
                    Some(existing) => {
                        let same_index = matches!(
                            (&existing.kind, &candidate.kind),
                            (
                                SemanticExpressionKind::Parameter { index: a, .. },
                                SemanticExpressionKind::Parameter { index: b, .. },
                            ) if a == b
                        );
                        if !same_index {
                            all_non_dead_same_parameter = false;
                        }
                    }
                }
            } else {
                all_non_dead_same_parameter = false;
            }
        }
        if !has_definitely_dead_arm {
            return None;
        }
        Some(if all_non_dead_same_parameter {
            common_parameter
        } else {
            None
        })
    }

    fn is_definitely_killed_or_unbound(&mut self, value: SsaValueId) -> bool {
        if let Some(killer) = self.killed_by(value) {
            return !(self.returns_in_two_general_registers(Some(&killer))
                || (killer.opcode == MachineOpcode::Call
                    && !killer.outputs.is_empty()
                    && self
                        .resolvers
                        .abi
                        .as_ref()
                        .and_then(|abi| {
                            abi.try_classify_value_type_return(&self.returned_value_type(&killer))
                        })
                        .is_some_and(|layout| layout.is_homogeneous_floating_aggregate())));
        }
        self.definition(value).is_none()
            && matches!(
                self.value(value).kind,
                SemanticExpressionKind::Unknown { .. }
            )
    }

    fn parameter_matches_needed(parameter: &TypeConstraint, needed: &TypeConstraint) -> bool {
        TypeConstraintShape::same(Some(parameter), Some(needed))
            || matches!(
                (parameter, needed),
                (
                    TypeConstraint::Enum { ty: a, .. },
                    TypeConstraint::Enum { ty: b, .. },
                ) if a == b
            )
            || matches!(
                (parameter, needed),
                (
                    TypeConstraint::ManagedValue { ty: a, .. },
                    TypeConstraint::Enum { ty: b, .. },
                ) if a == b
            )
            || matches!(
                (parameter, needed),
                (
                    TypeConstraint::Enum { ty: a, .. },
                    TypeConstraint::ManagedValue { ty: b, .. },
                ) if a == b
            )
    }

    /// 这颗值当不了类型为 `needed` 的实参：被一次调用毁掉、又不是那次调用多寄存器结果的一部分的寄存器；
    /// 一次没有结果 / 结果类型对不上的调用留下的结果寄存器；降层自己都给不出值的寄存器（入口上没人给过值）；汇合时各路都如此。
    /// 对于不读 `this` 的实例方法接收者，循环头 φ 在入口边碰巧仍是 `this`、回边却是调用残值 / 标量返回值时，
    /// 源码里必为 `this`（若真需此寄存器，编译器不能在回边将其毁掉）。
    fn is_left_over(
        &mut self,
        value: SsaValueId,
        needed: Option<&TypeConstraint>,
        joining: &mut IndexSet<SsaValueId>,
        allow_self_on_phi: bool,
    ) -> bool {
        if let Some(killer) = self.killed_by(value) {
            // x1 是两寄存器返回值的第二格、v1..v3 是 HFA 返回值的后几个元素时，它是那次调用的结果的一部分。
            return !(self.returns_in_two_general_registers(Some(&killer))
                || (killer.opcode == MachineOpcode::Call
                    && !killer.outputs.is_empty()
                    && self
                        .resolvers
                        .abi
                        .as_ref()
                        .and_then(|abi| {
                            abi.try_classify_value_type_return(&self.returned_value_type(&killer))
                        })
                        .is_some_and(|layout| layout.is_homogeneous_floating_aggregate())));
        }

        let Some(producer) = self.definition(value).cloned() else {
            return matches!(
                self.value(value).kind,
                SemanticExpressionKind::Unknown { .. }
            );
        };

        // 运行时结构的句柄不是托管对象：metadata usage 槽里（或槽地址上）的 Il2CppClass* / Il2CppType* / MethodInfo* / FieldInfo* / RGCTX
        // 没有对象头，正确的程序不会把它交给要对象（或值类型实例地址）的形参。被调方不读这颗寄存器、里面是为别的用途刚装进来的句柄时
        // （读静态字段前 `ldr x0, [TypeInfo]`，紧接着 `bl` 一个不碰 this 的实例方法），它是留下来的东西——照绑就成了
        // `((Tutorial)(object)typeof(Tutorial)).GetMaxPilotLevelsSum()`（game_9 Tutorial.TutorialBase，静默错码）。
        if matches!(
            needed,
            Some(TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. })
        ) && producer.opcode == MachineOpcode::Load
            && let Some(resolved) = self
                .resolvers
                .metadata_usages
                .as_ref()
                .and_then(|resolver| resolver.resolve_usage(self.source, &producer))
            && resolved.can_rewrite()
            && matches!(
                resolved.value.kind,
                MetadataUsageKind::Type
                    | MetadataUsageKind::Method
                    | MetadataUsageKind::Field
                    | MetadataUsageKind::RuntimeGenericContext
            )
        {
            return true;
        }

        if matches!(
            producer.opcode,
            MachineOpcode::Call | MachineOpcode::TailCall
        ) {
            return !self.result_can_be(&producer, needed);
        }

        if producer.opcode == MachineOpcode::Phi {
            if producer.phi_inputs.is_empty() || joining.len() >= 32 {
                return false;
            }
            if !joining.insert(value) {
                return true;
            }
            let mut all_left_over = true;
            let mut any_real_left_over = false;
            let mut all_left_over_or_self = allow_self_on_phi;
            for input in producer.phi_inputs.iter() {
                if joining.contains(&input.value) {
                    continue;
                }
                if self.is_left_over(input.value, needed, joining, allow_self_on_phi) {
                    any_real_left_over = true;
                    continue;
                }
                all_left_over = false;
                if !all_left_over_or_self
                    || !matches!(
                        self.value(input.value).kind,
                        SemanticExpressionKind::Parameter { index, .. } if index < 0
                    )
                {
                    all_left_over_or_self = false;
                    break;
                }
            }
            joining.swap_remove(&value);
            return all_left_over || (all_left_over_or_self && any_real_left_over);
        }

        false
    }

    /// 这次调用留在结果寄存器里的东西能不能当一颗 `needed` 类型的值：没有结果的运行时 helper（写屏障、类 / 元数据初始化、
    /// 数组写检查、内存屏障、不返回的抛出）和返回 void 的方法不能；引用结果要当得了那个引用类型；标量与引用互相当不了。
    /// 目标没解出来、类型说不清的一律当能（保守：照寄存器里的值写）。
    fn result_can_be(&mut self, call: &SsaOperation, needed: Option<&TypeConstraint>) -> bool {
        if let Some((helper, _)) = self.try_resolve_helper(call) {
            return !matches!(
                helper.operation,
                RuntimeOperation::WriteBarrier
                    | RuntimeOperation::ClassInit
                    | RuntimeOperation::TypeInit
                    | RuntimeOperation::MetadataInit
                    | RuntimeOperation::MemoryBarrier
                    | RuntimeOperation::ArrayStoreCheck
                    | RuntimeOperation::Throw
                    | RuntimeOperation::Terminate
                    | RuntimeOperation::UnwindResume
            );
        }

        let Some(returned) = self.resolved_call(call)
            .filter(|fact| fact.can_rewrite())
            .and_then(|fact| fact.value.return_type.clone())
        else {
            return true;
        };

        if is_void_type(&returned) {
            return false;
        }

        match (&returned, needed) {
            (_, None | Some(TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. })) => {
                true
            }
            (TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }, _) => true,
            (
                TypeConstraint::ManagedReference { ty: Some(from), .. },
                Some(TypeConstraint::ManagedReference { ty: Some(to), .. }),
            ) => {
                TypeKey::same_definition(from, to)
                    || self
                        .resolvers
                        .fields_adapter()
                        .and_then(|fields| {
                            fields.is_assignable_to(
                                from,
                                to,
                                Some(&self.source.method.declaring_type),
                            )
                        })
                        .unwrap_or(true)
            }
            (
                TypeConstraint::ManagedReference { .. },
                Some(TypeConstraint::ManagedReference { .. }),
            ) => true,
            (TypeConstraint::ManagedReference { .. }, _) => false,
            (_, Some(TypeConstraint::ManagedReference { .. })) => false,
            (TypeConstraint::Float { .. }, Some(TypeConstraint::Float { .. })) => true,
            (TypeConstraint::Float { .. }, _) => false,
            (_, Some(TypeConstraint::Float { .. })) => false,
            _ => true,
        }
    }

    /// 形参按值传时连着占几颗传参寄存器：HFA 每个元素一颗，9–16 字节的非 HFA 值两颗，其余一颗。
    fn argument_register_count(&self, declared: &TypeConstraint) -> i32 {
        let count = super::hfa_value_packing::HfaValuePacking::homogeneous_count(
            declared,
            self.resolvers.abi.as_deref(),
        );
        if count > 1 {
            return count;
        }
        if matches!(declared, TypeConstraint::ManagedValue { .. })
            && self
                .resolvers
                .abi
                .as_ref()
                .and_then(|abi| abi.try_classify_value_type_return(declared))
                .is_some_and(|layout| {
                    super::semantic_resolvers::is_two_register_aggregate(Some(&layout))
                })
        {
            2
        } else {
            1
        }
    }

    /// 调用点没给值的接收者写什么：被调方不碰 this，哪个非空实例都一样。本方法自己是实例方法、它的类型能当被调方的声明类型用时写 `this`
    /// （源码里多半就是它：别的接收者调用前要判空，那颗值会留在某个寄存器里）；否则说不出是谁，明写成未知。
    fn eliminated_receiver(
        &self,
        operation: &SsaOperation,
        target: &CallTargetBinding,
    ) -> Arc<SemanticExpression> {
        let declaring = target
            .method
            .as_ref()
            .map(|method| method.declaring_type.clone());
        // 先把 `this` 在作用域块里克隆出来放掉借用，再在条件里查适配器事实：
        // 审视式临时借用会活过整条 `&&` 链，何况链上还要调外部查询。
        let this = self
            .method_model
            .receiver_value
            .and_then(|own| self.known_values_cell.borrow().get(&own).cloned());
        if let Some(this) = this
            && let Some(wanted) = &declaring
            && (TypeKey::same_definition(&self.source.method.declaring_type, wanted)
                || self
                    .resolvers
                    .fields_adapter()
                    .and_then(|fields| {
                        fields.is_assignable_to(
                            &self.source.method.declaring_type,
                            wanted,
                            Some(&self.source.method.declaring_type),
                        )
                    })
                    .unwrap_or(false))
        {
            return this;
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unknown {
                reason: Arc::from(super::dead_receiver_folding::ELIMINATED_RECEIVER_REASON),
                address: None,
            },
            ty: match &declaring {
                Some(ty) => TypeConstraint::ManagedReference {
                    ty: Some(ty.clone()),
                    evidence: operation.evidence.clone(),
                },
                None => TypeConstraint::Unknown {
                    evidence: operation.evidence.clone(),
                },
            },
            evidence: operation.evidence.clone(),
        })
    }

    /// 被调方声明的返回类型里没有类型形参（`object GetData<T>(string key)`）：返回的就是声明的那个类型，和 T 无关
    /// （`IMethodReturnTypeLookup.FixedReturnType`）。
    fn literal_return(
        &self,
        target: &CallTargetBinding,
        instance: Option<&MethodKey>,
    ) -> Option<TypeConstraint> {
        let method = instance.or(target.method.as_ref())?;
        self.resolvers
            .method_return_adapter()
            .and_then(|lookup| lookup.fixed_return_type(method))
    }

    /// 隐藏 `MethodInfo*` 是常量 usage 槽、写明实例就是 `F<object>`：这不是擦除，共享代码里的调用走的是 RGCTX，
    /// 常量槽说 object 就是源码写的 object（`list.Cast<object>()`）。没有实参可推断时裸名字编不过（CS0411）。
    fn stated_object_instance(
        &mut self,
        operation: &SsaOperation,
        target: &CallTargetBinding,
    ) -> Option<MethodKey> {
        let method = target.method.as_ref()?;
        if super::shared_generic_use_folding::SharedGenericUseFolding::strip_shared_suffix(
            &method.name,
        ) == method.name.as_ref()
        {
            return None;
        }
        let mut used: std::collections::HashSet<i32> = std::collections::HashSet::new();
        for index in target.argument_input_indices.iter() {
            used.insert(*index);
        }
        if let Some(receiver) = target.receiver_input_index {
            used.insert(receiver);
        }
        let name =
            super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                &method.name,
            );
        for (index, input) in operation.inputs.iter().enumerate() {
            if used.contains(&(index as i32)) {
                continue;
            }
            let Some(usage) = self.try_method_usage(*input) else {
                continue;
            };
            if usage.generic_arguments.len() != 1 {
                continue;
            }
            let argument = usage.generic_arguments[0].clone();
            if super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                &usage.name,
            ) == name
                && (super::shared_generic_use_folding::SharedGenericUseFolding::is_system_object(
                    &argument,
                )
                    || super::shared_generic_use_folding::SharedGenericUseFolding::is_unity_object(
                        &argument,
                    ))
            {
                let mut stated = method.clone();
                stated.name = Arc::from(
                    super::shared_generic_use_folding::SharedGenericUseFolding::strip_shared_suffix(
                        &method.name,
                    ),
                );
                stated.generic_arguments = Arc::from(vec![argument]);
                return Some(stated);
            }
        }
        None
    }

    /// 共享实例的调用：非用户实参里那枚隐藏 `MethodInfo*` 来自 φ，各路是同一方法不同实例的 usage 槽（见 `SemanticExpression.Call.HiddenMethodInfo`）。
    fn ambiguous_method_info(
        &mut self,
        operation: &SsaOperation,
        target: &CallTargetBinding,
    ) -> Option<SsaValueId> {
        // 目标是共享实例（名字带 `<object, …>`），或是按隐藏 MethodInfo 认出的泛型方法定义（还没有方法形参：入口是没登记的本地副本）。
        let method = target.method.as_ref()?;
        if super::shared_generic_use_folding::SharedGenericUseFolding::strip_shared_suffix(
            &method.name,
        ) == method.name.as_ref()
            && !method.generic_arguments.is_empty()
        {
            return None;
        }
        let mut used: std::collections::HashSet<i32> = std::collections::HashSet::new();
        for index in target.argument_input_indices.iter() {
            used.insert(*index);
        }
        if let Some(receiver) = target.receiver_input_index {
            used.insert(receiver);
        }
        let name =
            super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                &method.name,
            );
        for (index, input) in operation.inputs.iter().enumerate() {
            if used.contains(&(index as i32)) {
                continue;
            }
            if self.try_method_usage(*input).is_none() && self.carries_method_usages(*input, &name)
            {
                return Some(*input);
            }
        }
        None
    }

    /// 值的相等网（`PhiWeb`）里每个来源都是这个方法某个实例的 usage（各路的实例可以不同）。拷贝之类原样转手的接着看来源；
    /// 循环里经几颗互为入值的 φ 转手的回边不带新信息（以前按深度递归，环上的那几路到上限就整颗认不出）。
    fn carries_method_usages(&mut self, id: SsaValueId, name: &str) -> bool {
        let producer = |value: SsaValueId| self.definition(value).cloned();
        let holds = |source: SsaValueId, _definition: Option<&SsaOperation>| {
            self.try_method_usage(source).is_some_and(|usage| {
                usage.is_constructed()
                    && super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                        &usage.name,
                    ) == name
            })
        };
        let same = |source: SsaValueId, definition: Option<&SsaOperation>| {
            definition
                .filter(|operation| operation.inputs.len() == 1)
                .and_then(|operation| {
                    if self.try_method_usage(source).is_none() {
                        operation.inputs.first().copied()
                    } else {
                        None
                    }
                })
        };
        khymics_core::ir::PhiWeb::all(id, producer, holds, Some(same))
    }

    /// 隐藏 `MethodInfo*` 证明了这次调用是哪个实例：调用写成那个实例（`ModelBase<TowerModel>.get_Instance`，不是共享代码的 `ModelBase<object>`）。
    /// 所有泛型类、泛型方法都一样，不看名字。
    fn with_proven_instance(
        method: Option<MethodKey>,
        instance: Option<MethodKey>,
    ) -> Option<MethodKey> {
        let (Some(mut shared), Some(proven)) = (method.clone(), instance) else {
            return method;
        };
        if proven.declaring_type.is_constructed() {
            shared.declaring_type = proven.declaring_type.clone();
        }
        if proven.is_constructed() {
            shared.name = Arc::from(
                super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                    &shared.name,
                ),
            );
            shared.generic_arguments = proven.generic_arguments.clone();
        }
        Some(shared)
    }

    /// IL2CPP 托管调用最后一格是隐藏 `MethodInfo*`。用户实参映射会把它丢掉，
    /// 共享泛型的 T 却只在这个 usage 的 method_inst / Singleton class_inst 里。
    fn hidden_method_type_arguments(
        &mut self,
        operation: &SsaOperation,
        target: &CallTargetBinding,
    ) -> Vec<TypeKey> {
        let mut used: std::collections::HashSet<i32> = std::collections::HashSet::new();
        if let Some(receiver) = target.receiver_input_index
            && receiver >= 0
            && (receiver as usize) < operation.inputs.len()
        {
            used.insert(receiver);
        }
        if let Some(shared_ret) = target.shared_generic_return_input_index
            && shared_ret >= 0
            && (shared_ret as usize) < operation.inputs.len()
        {
            used.insert(shared_ret);
        }
        for index in target.argument_input_indices.iter() {
            if *index >= 0 && (*index as usize) < operation.inputs.len() {
                used.insert(*index);
            }
        }

        let mut found: Vec<TypeKey> = Vec::new();
        let mut found_initialized = false;
        for (index, input) in operation.inputs.iter().enumerate() {
            if used.contains(&(index as i32)) {
                continue;
            }
            let arguments = self.try_method_instantiations(*input);
            if arguments.is_empty() {
                continue;
            }
            if found_initialized && found != arguments {
                return Vec::new();
            }
            found = arguments;
            found_initialized = true;
        }
        found
    }

    fn try_method_instantiations(&mut self, id: SsaValueId) -> Vec<TypeKey> {
        match self.try_method_usage(id) {
            Some(method) => {
                let mut result = Vec::new();
                for argument in method.generic_arguments.iter() {
                    match super::shared_generic_use_folding::SharedGenericUseFolding::concrete_witness(
                        Some(argument),
                    ) {
                        Some(concrete) => result.push(concrete),
                        None => return Vec::new(),
                    }
                }
                result
            }
            None => Vec::new(),
        }
    }

    /// 共享泛型实现的入口地址只说明是哪一份共享代码；隐藏 `MethodInfo*` 的 usage 才说明这次调用的是哪个
    /// 实例（libil2cpp 的共享方法体靠它区分实例）。声明返回里的 VAR / MVAR 按这个实例代换：
    /// `ToList<FieldInfo>` 返回 `List<FieldInfo>`，不是 `FieldInfo`。
    /// 只在原返回类型是开放的（未知、object、T，或数组元素 / 构造实参里还带着它们：`T[]` 共享成 `object[]`）时取用，
    /// 代换不出闭合类型就不动。只在同一个 ABI 类里细化调用的类型（`SameAbiClass`）。
    pub(crate) fn instance_return_type(
        &mut self,
        operation: &SsaOperation,
        target: &CallTargetBinding,
    ) -> Option<TypeConstraint> {
        let instance = self.proven_instance(operation, target);
        let substituted = self.proven_instance_return(Some(target), instance.as_ref())?;
        if Self::same_abi_class(target.return_type.as_ref(), Some(&substituted))
            || self.closes_declared_register_value(target.return_type.as_ref(), &substituted)
            || self.reference_only_instance_of_undeclared(target, instance.as_ref(), &substituted)
        {
            Some(substituted)
        } else {
            None
        }
    }

    /// 声明返回已经是同一个泛型定义的值类型，只是实参没代换（C++ 签名里的 `StyleEnum_T__o` 只认得出定义）：补上实例的实参。
    /// 值的形状没变——调用本来就按这个定义的值类型排，实例与共享形布局相同（这是能共享一份代码的前提）。静态方法没有接收者，
    /// 后面按接收者闭合类型定型的那几趟够不着它（UIElements 的 `StyleEnum<T>.op_Implicit(T)`：返回留成光杆定义，
    /// 转换写成 `(StyleEnum<object>)FlexDirection.Row`，CS0453 / CS0029）。
    /// 只认按寄存器交回的值：经 x8 交回的结构体另有一套认法（见 `ReferenceOnlyInstanceOfUndeclared`），照旧留给后面。
    fn closes_declared_register_value(
        &self,
        declared: Option<&TypeConstraint>,
        substituted: &TypeConstraint,
    ) -> bool {
        let (
            Some(TypeConstraint::ManagedValue { ty: open, .. }),
            TypeConstraint::ManagedValue { ty: closed, .. },
        ) = (declared, substituted)
        else {
            return false;
        };
        if !closed.is_constructed() || !TypeKey::same_definition(open, closed) || open == closed {
            return false;
        }
        let Some(layout) = self
            .resolvers
            .abi
            .as_ref()
            .and_then(|abi| abi.try_classify_value_type_return(substituted))
        else {
            return false;
        };
        super::semantic_resolvers::is_two_register_aggregate(Some(&layout))
            || Self::is_single_register_integer(Some(&layout))
    }

    fn is_single_register_integer(
        layout: Option<&khymics_frontend::disasm::aapcs64_models::Aapcs64Type>,
    ) -> bool {
        // Delegates to the canonical frontend port (see khymics-frontend).
        khymics_frontend::metadata::value_type_abi_layout::is_single_register_integer(layout)
    }

    fn is_indirect_structure_return(
        layout: Option<&khymics_frontend::disasm::aapcs64_models::Aapcs64Type>,
    ) -> bool {
        // Delegates to the canonical frontend port (see khymics-frontend).
        khymics_frontend::metadata::value_type_abi_layout::is_indirect_structure_return(layout)
    }

    /// 共享代码的声明返回类型解不出（Unknown），MethodInfo 证明出的实例返回一颗值类型：实例与共享代码只差引用类型实参（共享时都是 object，
    /// 都是一枚指针），这颗值的布局与共享代码返回的那颗逐位相同、ABI 一样，可以用。不用的话调用按用处定成首个寄存器的类型，
    /// 第二个返回寄存器就没绑上（MoreMountains MMF_TimescaleModifier.AutomaticShakerSetup：`(T, bool) MMFindOrCreateObjectOfType<T>`
    /// 之后 `tbnz w1, #0` 测的是 Item2，以前写成恒假的 `(ulong)(0 & 1UL) != 0`，静默错码）。
    fn reference_only_instance_of_undeclared(
        &self,
        target: &CallTargetBinding,
        instance: Option<&MethodKey>,
        substituted: &TypeConstraint,
    ) -> bool {
        // 只认按寄存器交回的值（x0 / x1）：Void（构造、setter 的实例「返回类型」）不是值；经 x8 交回的结构体（List<T>.Enumerator）
        // 调用形状另有一套认法（缓冲区、整颗拷贝），在这里定型会把那套抢掉（SupersonicWisdom 的两层 foreach 退成 goto、
        // Newtonsoft 的 IList 包装、g3 RayfireCluster 的 list.Add(cluster.bound)）。
        if !matches!(
            target.return_type,
            None | Some(TypeConstraint::Unknown { .. })
        ) {
            return false;
        }
        let TypeConstraint::ManagedValue { ty: returned, .. } = substituted else {
            return false;
        };
        if returned.namespace.as_ref() == "System" && returned.name.as_ref() == "Void" {
            return false;
        }
        let (Some(found), Some(shared)) = (instance, target.method.as_ref()) else {
            return false;
        };
        let Some(lookup) = self.resolvers.fields_adapter() else {
            return false;
        };

        // 在非完全共享的引用共享泛型体里（如 DoubleLookupDictionary<object, object, object>），
        // 声明类型/方法实参为 System.Object 的那个位置上的类型形参（T / T1 / T2）在 IL2CPP ABI 中恒为一枚引用指针。
        let enclosing_class_args =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(
                self.source.method.declaring_type.clone(),
            )
            .generic_arguments
            .to_vec();
        let enclosing_method_args = self.source.method.generic_arguments.to_vec();
        fn is_reference_shared_type_param(
            key: &TypeKey,
            class_args: &[TypeKey],
            method_args: &[TypeKey],
        ) -> bool {
            if !super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(key)
            {
                return false;
            }
            let pos: i32 = if key.name.as_ref() == "T" {
                0
            } else if key.name.len() > 1
                && key.name.starts_with('T')
                && key.name[1..]
                    .chars()
                    .all(|character| character.is_ascii_digit())
                && key.name[1..].parse::<i32>().is_ok()
            {
                key.name[1..].parse::<i32>().unwrap()
            } else {
                -1
            };
            if pos < 0 {
                return false;
            }
            fn is_object_placeholder(argument: &TypeKey) -> bool {
                argument.namespace.as_ref() == "System"
                    && argument.name.as_ref() == "Object"
                    && argument.generic_arguments.is_empty()
            }
            if (pos as usize) < class_args.len() {
                return is_object_placeholder(&class_args[pos as usize]);
            }
            let method_pos = pos as usize - class_args.len();
            method_pos < method_args.len() && is_object_placeholder(&method_args[method_pos])
        }
        fn is_reference(
            key: &TypeKey,
            lookup: &dyn IInstanceFieldLookup,
            context: &TypeKey,
            class_args: &[TypeKey],
            method_args: &[TypeKey],
        ) -> bool {
            ManagedArrayType::is_array_key(key)
                || lookup.is_value_type(key, Some(context)) == Some(false)
                || is_reference_shared_type_param(key, class_args, method_args)
        }
        fn reference_or_same(
            actual: &[TypeKey],
            placeholder: &[TypeKey],
            lookup: &dyn IInstanceFieldLookup,
            context: &TypeKey,
            class_args: &[TypeKey],
            method_args: &[TypeKey],
        ) -> bool {
            if placeholder.is_empty() {
                actual
                    .iter()
                    .all(|key| is_reference(key, lookup, context, class_args, method_args))
            } else {
                actual.len() == placeholder.len()
                    && actual
                        .iter()
                        .zip(placeholder.iter())
                        .all(|(first, second)| {
                            first == second
                                || is_reference(first, lookup, context, class_args, method_args)
                        })
            }
        }
        if !reference_or_same(
            &found.generic_arguments,
            &shared.generic_arguments,
            &*lookup,
            &self.source.method.declaring_type,
            &enclosing_class_args,
            &enclosing_method_args,
        ) || !reference_or_same(
            &found.declaring_type.generic_arguments,
            &shared.declaring_type.generic_arguments,
            &*lookup,
            &self.source.method.declaring_type,
            &enclosing_class_args,
            &enclosing_method_args,
        ) {
            return false;
        }

        // 把返回结构体里已证为引用共享的类型形参代回 System.Object 再按 AAPCS64 分类，避免开放形参让体积查不到。
        fn close_reference_shared(
            key: &TypeKey,
            class_args: &[TypeKey],
            method_args: &[TypeKey],
        ) -> TypeKey {
            if is_reference_shared_type_param(key, class_args, method_args) {
                return TypeKey::new("mscorlib.dll", "System", "Object");
            }
            if key.is_constructed() {
                let mut closed = key.clone();
                closed.generic_arguments = Arc::from(
                    key.generic_arguments
                        .iter()
                        .map(|argument| close_reference_shared(argument, class_args, method_args))
                        .collect::<Vec<_>>(),
                );
                closed
            } else {
                key.clone()
            }
        }
        let abi_candidate = TypeConstraint::ManagedValue {
            ty: close_reference_shared(returned, &enclosing_class_args, &enclosing_method_args),
            evidence: substituted.evidence().clone(),
        };
        let layout = self
            .resolvers
            .abi
            .as_ref()
            .and_then(|abi| abi.try_classify_value_type_return(substituted))
            .or_else(|| {
                self.resolvers
                    .abi
                    .as_ref()
                    .and_then(|abi| abi.try_classify_value_type_return(&abi_candidate))
            });
        layout.is_some_and(|layout| {
            super::semantic_resolvers::is_two_register_aggregate(Some(&layout))
                || Self::is_single_register_integer(Some(&layout))
        })
    }

    /// 共享泛型实现的入口地址只说明是哪一份共享代码，隐藏的 `MethodInfo*` 实参才说明是哪个实例（libil2cpp 的共享方法体靠它区分实例）。
    /// 调用的非用户实参里唯一的同名方法 usage、且与接收者的闭合类型不矛盾时就是这次调用的实例。
    fn proven_instance(
        &mut self,
        operation: &SsaOperation,
        target: &CallTargetBinding,
    ) -> Option<MethodKey> {
        if crate::cached_env!("IL2CPP_TRACE_INSTANCE_RETURN") == Some("1") {
            eprintln!(
                "[instret] {} method={}|{}|{} receiver={:?} declared={}",
                target.display_name,
                target
                    .method
                    .as_ref()
                    .map(|method| method.declaring_type.namespace.as_ref())
                    .unwrap_or(""),
                target
                    .method
                    .as_ref()
                    .map(|method| method.declaring_type.name.as_ref())
                    .unwrap_or(""),
                target
                    .method
                    .as_ref()
                    .map(|method| method.declaring_type.generic_arguments.len())
                    .unwrap_or(0),
                target.receiver_input_index,
                Self::type_constraint_kind_name(target.return_type.as_ref().unwrap_or(
                    &TypeConstraint::Unknown {
                        evidence: EvidenceSet::empty()
                    }
                )),
            );
        }

        // 找实例要扫 usage：只在签名里真有共享实参可代换（返回或某个形参是 object / T / 构造类型里带着它们）时才找。
        // 泛型类上的静态方法例外：签名与类型实参无关时（`EventBase<T>.TypeId()` 返回 long）实例照样决定这次调用怎么写——
        // 没有接收者带出闭合类型，只有隐藏 MethodInfo* 说得出是 `EventBase<ClickEvent>`；不找就留成共享形的 `EventBase<object>.TypeId()`
        // （object 不满足 T 的约束，CS0311；几处不同实例的调用还都写成了同一句）。
        // 实例方法也一样：入口地址上记的声明类型是共享形（实参全是占位），被构造的对象、接收者的类型都从它来——签名里没有 T 也要认实例，
        // 不然经这个类型查到的字段全是占位类型（分不出第几个形参）。
        let on_generic_type = target.method.as_ref().is_some_and(|method| {
            super::printed_generic_type_keys::PrintedGenericTypeKeys::looks_generic(
                &method.declaring_type,
            )
        });
        let is_generic_method = target.method.as_ref().is_some_and(|method| {
            method.is_constructed() || method.name.contains('<') || method.name.contains('`')
        });
        let has_return_lookup = self.resolvers.method_return_adapter().is_some();
        if !on_generic_type
            && !is_generic_method
            && target
                .return_type
                .as_ref()
                .is_some_and(|declared| {
                    !super::shared_generic_use_folding::SharedGenericUseFolding::may_hold_shared_argument(declared)
                })
            && !target.parameter_types.is_empty()
            && !target.parameter_types.iter().any(|parameter| {
                Self::may_hold_shared_parameter(parameter)
                    || matches!(parameter, TypeConstraint::Enum { .. })
            })
            || !has_return_lookup
        {
            return None;
        }

        let mut used: std::collections::HashSet<i32> = std::collections::HashSet::new();
        for index in target.argument_input_indices.iter() {
            used.insert(*index);
        }
        if let Some(receiver) = target.receiver_input_index {
            used.insert(receiver);
        }
        if let Some(shared_ret) = target.shared_generic_return_input_index {
            used.insert(shared_ret);
        }

        let mut instance: Option<MethodKey> = None;
        for (index, input) in operation.inputs.iter().enumerate() {
            if used.contains(&(index as i32)) {
                continue;
            }
            let Some(method) = self.try_method_usage(*input) else {
                continue;
            };
            if !(method.is_constructed() || method.declaring_type.is_constructed()) {
                continue;
            }
            if Self::shared_canonical(&method) {
                continue;
            }
            let Some(target_method) = target.method.as_ref() else {
                continue;
            };
            if super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                &method.name,
            ) != super::shared_generic_use_folding::SharedGenericUseFolding::method_definition_name(
                &target_method.name,
            ) {
                continue;
            }
            if let Some(existing) = &instance
                && !Self::same_instance(existing, &method)
            {
                return None;
            }
            instance.get_or_insert(method);
        }

        if crate::cached_env!("IL2CPP_TRACE_INSTANCE_RETURN") == Some("1") {
            let traced = instance.as_ref().and_then(|usage| {
                self.resolvers
                    .method_return_adapter()
                    .and_then(|lookup| lookup.method_return_type(usage))
            });
            eprintln!(
                "[instret]   inputs={}",
                operation
                    .inputs
                    .iter()
                    .enumerate()
                    .map(|(index, input)| {
                        format!(
                            "{}{}:{}",
                            input.0,
                            if used.contains(&(index as i32)) {
                                "*"
                            } else {
                                ""
                            },
                            self.try_method_usage(*input)
                                .map(|method| method.to_string())
                                .unwrap_or_else(|| "-".to_string()),
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            eprintln!(
                "[instret]   usage={} args={} substituted={} open={} abi={} receiver={}",
                instance
                    .as_ref()
                    .map(|usage| usage.to_string())
                    .unwrap_or_else(|| "-".to_string()),
                instance
                    .as_ref()
                    .map(|usage| usage.generic_arguments.len())
                    .unwrap_or(0),
                traced
                    .as_ref()
                    .map(|traced| Self::type_constraint_kind_name(traced))
                    .unwrap_or("-"),
                traced
                    .as_ref()
                    .map(|traced| {
                        super::shared_generic_use_folding::SharedGenericUseFolding::is_open_type(
                            traced,
                        )
                        .to_string()
                    })
                    .unwrap_or_else(|| "-".to_string()),
                traced
                    .as_ref()
                    .map(|traced| {
                        Self::same_abi_class(target.return_type.as_ref(), Some(traced)).to_string()
                    })
                    .unwrap_or_else(|| "-".to_string()),
                instance
                    .as_ref()
                    .map(|usage| self
                        .agrees_with_receiver(operation, target, usage)
                        .to_string())
                    .unwrap_or_else(|| "-".to_string()),
            );
        }

        instance.filter(|found| self.agrees_with_receiver(operation, target, found))
    }

    /// 隐藏 `MethodInfo*` 证明的实例返回的闭合类型（见 `InstanceReturnType`），不论 ABI 类；
    /// 声明返回本来就与类型实参无关时不换。
    fn proven_instance_return(
        &self,
        target: Option<&CallTargetBinding>,
        instance: Option<&MethodKey>,
    ) -> Option<TypeConstraint> {
        let found = instance?;
        let Some(target) = target else {
            return None;
        };
        if target.return_type.as_ref().is_some_and(|declared| {
            !super::shared_generic_use_folding::SharedGenericUseFolding::may_hold_shared_argument(
                declared,
            )
        }) {
            return None;
        }
        let lookup = self.resolvers.method_return_adapter()?;
        let substituted = lookup
            .method_return_type(found)
            .or_else(|| lookup.method_return_type_in_scope(found))?;
        if super::shared_generic_use_folding::SharedGenericUseFolding::is_erased_result(
            &substituted,
        ) {
            return None;
        }
        Some(substituted)
    }

    fn may_hold_shared_parameter(parameter: &TypeConstraint) -> bool {
        if let TypeConstraint::ManagedByRef {
            ty: by_ref_type,
            evidence,
            ..
        } = parameter
        {
            return match by_ref_type {
                None => true,
                Some(referent) => {
                    super::shared_generic_use_folding::SharedGenericUseFolding::may_hold_shared_argument(
                        &TypeConstraint::ManagedReference {
                            ty: Some(referent.clone()),
                            evidence: evidence.clone(),
                        },
                    )
                }
            };
        }
        matches!(
            parameter,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::Unknown { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Enum { .. }
        ) && super::shared_generic_use_folding::SharedGenericUseFolding::may_hold_shared_argument(
            parameter,
        )
    }

    /// 实例的形参类型细化共享签名里说不清的形参（`out T` 在 C++ 里是 `Il2CppObject**`，metadata 也只给到 T）：
    /// 只在同一 ABI 类里换——byref 换成实例的 byref（metadata 的方向：`out`），共享位置上的引用换成实例的引用。
    /// 实参寄存器的分配按原签名已经排好，不受影响。
    /// bound：已经绑好的实参（与 declared 一一对应时才用）。
    fn instance_parameter_types(
        &self,
        declared: &Arc<[TypeConstraint]>,
        instance: Option<&MethodKey>,
        bound: Option<&Arc<[SemanticExpression]>>,
        shared_generic_pointer_param_mask: u64,
    ) -> Arc<[TypeConstraint]> {
        let Some(found) = instance else {
            return declared.clone();
        };
        if declared.is_empty() {
            return declared.clone();
        }
        let Some(lookup) = self.resolvers.method_return_adapter() else {
            return declared.clone();
        };

        // 实例可能实例化在调用方自己的类型形参上（共享方法体经 RGCTX 拿到的 `Array.IndexOf<T>`）：T 在源码里就是那个类型，
        // 形参照它代换——这时「还是共享的」只看擦除（object / 枚举占位），类型形参不算。
        // 值类型那一格本身就是 T 的不换：共享体里那颗值的类型就是占位（`Int32Enum src`），占位对占位不用转换。
        let exact = lookup.method_parameter_types(found);
        let in_scope = if exact.is_none() {
            lookup.method_parameter_types_in_scope(found)
        } else {
            None
        };
        let closed = match exact.as_ref().or(in_scope.as_ref()) {
            Some(closed) if closed.len() == declared.len() => closed.clone(),
            _ => return declared.clone(),
        };

        fn still_shared(exact: &Option<Arc<[TypeConstraint]>>, ty: &TypeConstraint) -> bool {
            if exact.is_none() {
                super::shared_generic_use_folding::SharedGenericUseFolding::is_erased_result(ty)
            } else {
                super::shared_generic_use_folding::SharedGenericUseFolding::may_hold_shared_argument(
                    ty,
                )
            }
        }

        let mut refined: Vec<TypeConstraint> = declared.to_vec();
        for index in 0..declared.len() {
            let is_fgs_pointer_param =
                index < 64 && (shared_generic_pointer_param_mask & (1u64 << index)) != 0;
            if is_fgs_pointer_param
                && !still_shared(&exact, &closed[index])
                && !matches!(
                    closed[index],
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            {
                // 完全泛型共享被调方的 void* 数据指针形参（如 List<Bubble>.Add(Bubble) / List<int>.Add(int)）：
                // 机器码里实参此时还是临时栈槽地址 sp+off（i64:Unknown），必须直接采用闭合具体类型，
                // 供随后的 FullySharedCallerFolding / FrameVariableRecovery 按准确尺寸解包栈槽！
                refined[index] = closed[index].clone();
                continue;
            }

            let closed_value = &closed[index];
            let declared_value = &declared[index];
            let by_ref_case = matches!(
                closed_value,
                TypeConstraint::ManagedByRef { ty: Some(by_ref_type), evidence: by_ref_evidence, .. }
                    if matches!(declared_value, TypeConstraint::ManagedByRef { .. })
                        && Self::may_hold_shared_parameter(declared_value)
                        && !still_shared(&exact, &TypeConstraint::ManagedReference {
                            ty: Some(by_ref_type.clone()),
                            evidence: by_ref_evidence.clone(),
                        })
            );
            let reference_case = matches!(
                closed_value,
                TypeConstraint::ManagedReference { .. }
            ) && matches!(
                declared_value,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::Unknown { .. }
            ) && super::shared_generic_use_folding::SharedGenericUseFolding::may_hold_shared_argument(declared_value)
                && !still_shared(&exact, closed_value);
            // 完全共享（`WriteBlittable<uint>(T value)`）：这一格的实例类型是标量，机器码里传的还是 T 那份共享形参。
            let scalar_case = matches!(
                closed_value,
                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
            ) && ((matches!(
                declared_value,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::Unknown { .. }
            ) && super::shared_generic_use_folding::SharedGenericUseFolding::may_hold_shared_argument(declared_value))
                // 按相同机器码认到的是另一个实例（`RandomData<某枚举>..ctor` 与 `RandomData<int>..ctor` 一份代码）：实例说是整数，形参就不是那个枚举。
                || matches!(declared_value, TypeConstraint::Enum { .. }));
            // 值类型位置上的共享占位（`Int32Enum` 一族，或构造实参里带着占位的 `Nullable<Int32Enum>`、`KeyValuePair<object, Int32Enum>`）：
            // 共享实例之间布局相同，这一格就是实例说的那个值类型（`GetValueOrDefault<AttributeType, float>` 的 TKey）。
            let value_case = matches!(
                closed_value,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::Enum { .. }
            ) && matches!(
                declared_value,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::Enum { .. }
            ) && super::shared_generic_use_folding::SharedGenericUseFolding::may_hold_shared_argument(declared_value)
                && !still_shared(&exact, closed_value);
            // 形参就是类型形参本身（`WriteBlittable<T>(T value)`），实例给的是值类型：共享签名把 T 当一枚引用，实例里这一格就是那个值类型。
            // 寄存器怎么排已经按实参绑定定了：只在绑上的实参正好就是这个值类型时换（Mirror WriteVector2Int 曾写成 `(T)(object)value`）。
            let closed_key: Option<&TypeKey> = match closed_value {
                TypeConstraint::ManagedValue { ty, .. } => Some(ty),
                _ => None,
            };
            let type_param_case = closed_key.is_some()
                && matches!(
                    declared_value,
                    TypeConstraint::ManagedReference { ty: Some(parameter), .. }
                        if !parameter.is_constructed()
                            && super::shared_generic_use_folding::SharedGenericUseFolding::is_type_parameter(parameter)
                )
                && !still_shared(&exact, closed_value)
                && bound.is_some_and(|bound| {
                    bound.len() == declared.len()
                        && matches!(
                            &bound[index].ty,
                            TypeConstraint::ManagedValue { ty: bound_key, .. }
                                if Some(bound_key) == closed_key
                        )
                });
            if by_ref_case || reference_case || scalar_case || value_case || type_param_case {
                refined[index] = closed[index].clone();
            }
        }
        Arc::from(refined)
    }

    /// 同一个方法实例：同名、同一个声明类型（连同类型实参）、同样的方法类型实参。同一次调用里 x1 与搬运它的 x8
    /// 各解出一份 usage 时，一份带 token、一份不带，仍是同一个实例。
    fn same_instance(left: &MethodKey, right: &MethodKey) -> bool {
        left == right
            || (left.name == right.name
                && TypeKey::same_definition(&left.declaring_type, &right.declaring_type)
                && left.declaring_type.generic_arguments == right.declaring_type.generic_arguments
                && left.generic_arguments == right.generic_arguments)
    }

    /// 类型实参全是 `System.Object` 的 usage 就是按引用类型共享的那一份代码本身（il2cpp 的 RuntimeObject 实例），
    /// 说明不了这次调用是哪个实例（接收者 `Dictionary<string, ViewBase>` 也会带着 `<object, object>` 的 usage）。
    pub(crate) fn shared_canonical(method: &MethodKey) -> bool {
        fn is_system_object_plain(argument: &TypeKey) -> bool {
            argument.namespace.as_ref() == "System"
                && argument.name.as_ref() == "Object"
                && argument.generic_arguments.is_empty()
        }
        let all_object = method
            .declaring_type
            .generic_arguments
            .iter()
            .chain(method.generic_arguments.iter())
            .all(is_system_object_plain);
        let any = !method.declaring_type.generic_arguments.is_empty()
            || !method.generic_arguments.is_empty();
        any && all_object
    }

    /// 只在同一个 ABI 类里细化：引用（x0 里一枚指针）换成更具体的引用。值类型返回走寄存器还是 sret 是按调用点已定的
    /// 降层排的；降层时就把调用定成结构体，会让后面的帧拷贝把 sret 临时量与循环里的枚举器拆成两个变量
    /// （落地点复用那段栈存异常对象时还会被写成字段）。值类型由接收者的闭合类型在后面各趟里定。
    fn same_abi_class(
        declared: Option<&TypeConstraint>,
        substituted: Option<&TypeConstraint>,
    ) -> bool {
        matches!(substituted, Some(TypeConstraint::ManagedReference { .. }))
            && !matches!(declared, Some(TypeConstraint::ManagedValue { .. }))
    }

    /// 实例方法的类型实参属于接收者的类：接收者静态类型是同一泛型定义的闭合实例时，usage 的声明类型实参必须与它一致。
    /// 对不上（接收者是 `Dictionary<string, ViewBase>`，usage 是 `<object, object>`）就不是这次调用的实例。
    fn agrees_with_receiver(
        &mut self,
        operation: &SsaOperation,
        target: &CallTargetBinding,
        found: &MethodKey,
    ) -> bool {
        let Some(receiver) = target.receiver_input_index else {
            return true;
        };
        if receiver < 0 || receiver as usize >= operation.inputs.len() {
            return true;
        }
        let Some(TypeConstraint::ManagedReference {
            ty: Some(receiver_type),
            ..
        }) = self.managed_type_of(operation.inputs[receiver as usize])
        else {
            return true;
        };
        if !TypeKey::same_definition(&receiver_type, &found.declaring_type) {
            return true;
        }
        if receiver_type.generic_arguments.is_empty() {
            return true;
        }
        let receiver_static = TypeConstraint::ManagedReference {
            ty: Some(receiver_type.clone()),
            evidence: EvidenceSet::empty(),
        };
        if super::shared_generic_use_folding::SharedGenericUseFolding::is_open_type(
            &receiver_static,
        ) {
            return true;
        }
        receiver_type.generic_arguments == found.declaring_type.generic_arguments
    }

    /// 共享泛型的方法体从 rgctx 取隐藏实参（`ldr x8, [mi, #klass]; ldr x8, [x8, #rgctx_data]; ldr x1, [x8, #slot * 8]`）：这一格 metadata 写明了是哪个实例，
    /// 可能实例化在调用方自己的类型形参上（`CreateInstance<G>`）。这次读的结果只当隐藏实参交出去，降层后就看不见了，所以在这里认。
    ///
    /// 2022 起类的 RGCTX 是 `InitializedTypeInfo(method->klass)->rgctx_data[k]`：`klass` 先过一次懒初始化
    /// （位已置就原样用，否则调 `InitFromCodegenSlow(klass)`），表从两路汇合的那颗值上读；编译器还常把 `&method->klass`
    /// 留在写回的基址寄存器里（`ldr x0, [x19, #0x20]!`，之后每次 `ldr x0, [x19]` 都是重读 klass）。
    /// 两样都按值的来源认（`pass_through_origin`、`try_rooted_address`）；以前只认三次读首尾直连，
    /// 这样取到的实例全丢了，调用按共享形定型（UIElements `PointerEventBase<T>.GetPooled` 里 `EventBase<T>.GetPooled()`
    /// 返回的 T 成了 EventBase，后面的字段一个也解不出）。
    fn rgctx_method_slot(&self, load: &SsaOperation, value: SsaValueId) -> Option<MethodKey> {
        let lookup = self.resolvers.static_fields_adapter()?;
        let pointer = lookup.pointer_size()?;
        if pointer <= 0
            || !Self::is_loaded_value(load, value)
            || !self.try_rooted_address(load).is_some()
        {
            return None;
        }
        let (table_value, offset) = self.try_rooted_address(load)?;
        if offset % pointer != 0 {
            return None;
        }
        let table_origin = self.pass_through_origin(table_value);
        let table = self.definition(table_origin)?.clone();
        if !Self::is_loaded_value(&table, table_origin) {
            return None;
        }
        let (owner, table_offset) = self.try_rooted_address(&table)?;

        fn is_method_info(session: &SemanticLoweringSession<'_>, candidate: SsaValueId) -> bool {
            session
                .method_model
                .runtime_method_value
                .is_some_and(|hidden| {
                    let candidate_origin = session.pass_through_origin(candidate);
                    let hidden_origin = session.pass_through_origin(hidden);
                    session.representative(candidate_origin)
                        == session.representative(hidden_origin)
                })
        }

        let klass_origin = self.pass_through_origin(owner);
        let class_rgctx = lookup.class_rgctx_data_displacement();
        if class_rgctx.is_some_and(|displacement| table_offset == displacement)
            && let Some(klass) = self.definition(klass_origin).cloned()
            && Self::is_loaded_value(&klass, klass_origin)
            && let Some((method_info, klass_offset)) = self.try_rooted_address(&klass)
            && Some(klass_offset) == lookup.method_info_klass_displacement()
            && is_method_info(self, method_info)
        {
            return lookup
                .find_class_rgctx_slot(
                    &self.source.method.declaring_type,
                    (offset / pointer) as i32,
                )
                .and_then(|binding| binding.method);
        }

        if lookup
            .method_info_rgctx_data_displacement()
            .is_some_and(|displacement| table_offset == displacement)
            && is_method_info(self, owner)
        {
            return lookup
                .find_rgctx_slot(&self.source.method, (offset / pointer) as i32)
                .and_then(|binding| binding.method);
        }
        None
    }

    /// 这条操作是一次普通读（不是写回的那一格地址），`value` 是读出来的值。
    fn is_loaded_value(operation: &SsaOperation, value: SsaValueId) -> bool {
        operation.opcode == MachineOpcode::Load
            && !operation.outputs.is_empty()
            && operation.outputs[0] == value
            && attribute(operation, "pair") != Some("true")
    }

    /// 一次访存的地址看成「根 + 位移」：访存自己的位移，加上地址寄存器一路上的纯拷贝和访存写回（ARM 前 / 后变址把基址改成旧值 + 写回量，
    /// 见 lift 记下的 `writeback-offset`）。带下标寄存器的访存不算。
    fn try_rooted_address(&self, access: &SsaOperation) -> Option<(SsaValueId, i64)> {
        let mut offset: i64 = self
            .try_attribute_int(access, "displacement")
            .map(i64::from)
            .unwrap_or(0);
        if access
            .attributes
            .as_ref()
            .is_some_and(|attrs| attrs.contains_key("indexInput"))
        {
            return None;
        }
        let mut current = self.address_input(access)?;
        for _hops in 0..8 {
            let definition = self.definition(current)?.clone();
            if definition.opcode == MachineOpcode::Copy && definition.inputs.len() == 1 {
                current = definition.inputs[0];
                continue;
            }
            if matches!(
                definition.opcode,
                MachineOpcode::Load | MachineOpcode::Store
            ) && !definition.outputs.is_empty()
                && definition.outputs.last() == Some(&current)
                && attribute(&definition, "writeback") == Some("true")
                && let Some(step) = self.try_attribute_int(&definition, "writeback-offset")
                && let Some(previous) = self.address_input(&definition)
            {
                offset += i64::from(step);
                current = previous;
                continue;
            }
            break;
        }
        Some((current, offset))
    }

    /// 这颗值的来源：穿过纯拷贝、各路来源相同的 φ、被调方机器码证明原样返回 x0 的调用（`IRuntimeStructureFacts.CallReturnsFirstArgument`：
    /// libil2cpp 的 `InitFromCodegenSlow(klass)` 返回 klass、`InitRgctxFromCodegenSlow(method)` 返回 method）。
    /// 懒初始化的快慢两路汇合之后还是进去的那颗值。证不出来就是它自己。
    fn pass_through_origin(&self, value: SsaValueId) -> SsaValueId {
        let mut visiting: std::collections::HashSet<SsaValueId> = std::collections::HashSet::new();
        self.pass_through_origin_at(value, &mut visiting, 0)
    }

    fn pass_through_origin_at(
        &self,
        value: SsaValueId,
        visiting: &mut std::collections::HashSet<SsaValueId>,
        depth: i32,
    ) -> SsaValueId {
        if depth > 12 || !visiting.insert(value) {
            return value;
        }
        let result = self.pass_through_origin_inner(value, visiting, depth);
        visiting.remove(&value);
        result
    }

    fn pass_through_origin_inner(
        &self,
        value: SsaValueId,
        visiting: &mut std::collections::HashSet<SsaValueId>,
        depth: i32,
    ) -> SsaValueId {
        let Some(definition) = self.definition(value).cloned() else {
            return value;
        };
        match definition.opcode {
            MachineOpcode::Copy if definition.inputs.len() == 1 => {
                let copied = definition.inputs[0];
                self.pass_through_origin_at(copied, visiting, depth + 1)
            }
            MachineOpcode::Phi if !definition.phi_inputs.is_empty() => {
                // 绕回这个 φ 自己的那几路（循环里重读）不说明来源，只看其余各路。
                let mut agreed: Option<SsaValueId> = None;
                for input in definition.phi_inputs.iter() {
                    if visiting.contains(&input.value) {
                        continue;
                    }
                    let origin = self.pass_through_origin_at(input.value, visiting, depth + 1);
                    if origin == value || visiting.contains(&origin) {
                        continue;
                    }
                    if let Some(previous) = agreed
                        && self.representative(previous) != self.representative(origin)
                    {
                        return value;
                    }
                    agreed = Some(origin);
                }
                agreed.unwrap_or(value)
            }
            MachineOpcode::Call
                if Self::is_register_output(self, value, "x0")
                    && self
                        .resolvers
                        .runtime_structure_facts_adapter()
                        .and_then(|facts| {
                            Self::evidence_address(&definition.evidence)
                                .map(|site| facts.call_returns_first_argument(site))
                        })
                        .unwrap_or(false) =>
            {
                for input in definition.inputs.iter() {
                    if Self::is_register_output(self, *input, "x0") {
                        return self.pass_through_origin_at(*input, visiting, depth + 1);
                    }
                }
                value
            }
            _ => value,
        }
    }

    fn is_register_output(&self, value: SsaValueId, register: &str) -> bool {
        self.source
            .values
            .get(&value)
            .is_some_and(|machine| machine.variable.as_ref() == register)
    }

    /// 这个值装的是哪个方法的 `MethodInfo*`：usage 槽里读出来的、RGCTX 槽里取的；经拷贝、懒初始化助手（冷路径上 usage 槽先过一次
    /// `initialize_runtime_metadata` 再当隐藏实参，返回的就是槽里那个）原样转手的接着看来源。
    /// 同一个 usage 在几条路上各取一次再汇合（两条路各自 `adrp; ldr x8, [got]; ldr x4, [x8]`，调用在汇合点之后）、
    /// 循环里经几颗互为入值的 φ 转手：按相等网（`PhiWeb`）各来源说的是同一个实例时就是它。只认直接读出来的那一种的话，
    /// 汇合过的隐藏 MethodInfo 认不出，调用就按入口地址上记的那个实例定型（相同机器码折到一起的 `ValueTuple<bool, 某枚举, 某枚举>..ctor`，
    /// 实参被转成那个枚举）。
    fn try_method_usage(&self, id: SsaValueId) -> Option<MethodKey> {
        let producer = |value: SsaValueId| self.definition(value).cloned();
        let step = |value: SsaValueId, operation: Option<&SsaOperation>| {
            let Some(operation) = operation else {
                return khymics_core::ir::PhiWebStep::unknown();
            };
            if let Some(resolved) = self
                .resolvers
                .metadata_usages
                .as_ref()
                .and_then(|resolver| resolver.resolve_usage(self.source, operation))
                && resolved.can_rewrite()
                && let Some(method) = resolved.value.method.clone()
            {
                return khymics_core::ir::PhiWebStep::known(method);
            }
            if let Some(slotted) = self.rgctx_method_slot(operation, value) {
                return khymics_core::ir::PhiWebStep::known(slotted);
            }
            if operation.inputs.len() == 1 {
                return khymics_core::ir::PhiWebStep::same_as(operation.inputs[0]);
            }
            if !operation.inputs.is_empty()
                && self
                    .try_resolve_helper(operation)
                    .is_some_and(|(helper, _)| helper.operation == RuntimeOperation::MetadataInit)
            {
                return khymics_core::ir::PhiWebStep::same_as(operation.inputs[0]);
            }
            khymics_core::ir::PhiWebStep::unknown()
        };
        khymics_core::ir::PhiWeb::try_agree::<
            MethodKey,
            _,
            _,
            _,
            fn(&MethodKey, &MethodKey) -> MethodKey,
        >(
            id,
            producer,
            step,
            |left, right| Self::same_instance(left, right),
            None,
        )
    }

    /// 9–16 字节的非 HFA 返回值占 x0:x1（AAPCS64）。只读了 x1 的那一半（`list[i].texture`）时，
    /// x1 绑成「这次返回值的 [8,16)」，引用的是 x0 那颗结果局部——这次调用就必须写成赋值，否则那颗局部从没被赋过。
    fn upper_half_is_read(&self, call: &SsaOperation) -> bool {
        !call.kills.is_empty()
            && call.kills.iter().any(|kill| {
                self.used_values.contains(kill)
                    && self.source.values.get(kill).is_some_and(|killed| {
                        killed.variable.as_ref() == "x1" || killed.variable.as_ref() == "w1"
                    })
            })
            && self.returns_in_two_general_registers(Some(call))
    }

    fn emit_call_result(
        &mut self,
        operation: &SsaOperation,
        expression: Arc<SemanticExpression>,
        statements: &mut Vec<SemanticStatement>,
        via_shared_buffer: bool,
    ) {
        if operation.opcode == MachineOpcode::TailCall {
            if is_void_type(&self.method_model.return_type) {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: expression.clone(),
                    },
                    evidence: operation.evidence.clone(),
                });
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Return { value: None },
                    evidence: operation.evidence.clone(),
                });
            } else if self.method_model.structure_return_value.is_some()
                && !self.tail_callee_fills_the_indirect_result(operation, &expression)
            {
                // 结果已经写在入口 x8 指的缓冲里，尾调用只是最后一条语句（`str x19, [x22]; b write_barrier`
                // 或对子结构体字段的嵌套 sret 尾调用 `x8 = entry_x8 + offset(curves); b CurvesSettings.defaultSettings`）：
                // 若尾调用本身是写进宿主子结构体字段的嵌套 sret，显式还原为字段赋值，然后返回整颗外层缓冲。
                let nested_target =
                    if matches!(expression.kind, SemanticExpressionKind::Call { .. })
                        && self.is_structure_return(&Self::abi_return_type(&expression))
                    {
                        self.try_resolve_indirect_field_target(operation, &expression)
                    } else {
                        None
                    };
                if let Some(field_target) = nested_target {
                    let mut without_structure = (*expression).clone();
                    if let SemanticExpressionKind::Call {
                        structure_return, ..
                    } = &mut without_structure.kind
                    {
                        *structure_return = None;
                    }
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: field_target,
                            value: Arc::new(without_structure),
                        },
                        evidence: operation.evidence.clone(),
                    });
                } else {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: expression.clone(),
                        },
                        evidence: operation.evidence.clone(),
                    });
                }
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: self.return_value(operation),
                    },
                    evidence: operation.evidence.clone(),
                });
            } else {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(expression.clone()),
                    },
                    evidence: operation.evidence.clone(),
                });
            }
            return;
        }

        let mut expression = expression;
        if !via_shared_buffer
            && matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && matches!(
                expression.kind,
                SemanticExpressionKind::Call {
                    structure_return: None,
                    ..
                }
            )
            && self.is_structure_return(&Self::abi_return_type(&expression))
            && let Some(direct_field_target) =
                self.try_resolve_indirect_field_target(operation, &expression)
        {
            let mut without_structure = (*expression).clone();
            if let SemanticExpressionKind::Call {
                structure_return, ..
            } = &mut without_structure.kind
            {
                *structure_return = None;
            }
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: direct_field_target,
                    value: Arc::new(without_structure),
                },
                evidence: operation.evidence.clone(),
            });
            for output in operation.outputs.iter() {
                if !self.used_values.contains(output) {
                    continue;
                }
                let (ty, register) = match self.source.values.get(output) {
                    Some(value) => (
                        value.ty.clone(),
                        if value.variable.is_empty() {
                            String::new()
                        } else {
                            format!(" {}", value.variable)
                        },
                    ),
                    None => (
                        TypeConstraint::Unknown {
                            evidence: operation.evidence.clone(),
                        },
                        String::new(),
                    ),
                };
                self.clobbered.insert(*output);
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: self.value(*output),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unknown {
                                reason: Arc::from(format!(
                                    "调用破坏了 caller-saved 寄存器{register}"
                                )),
                                address: Self::evidence_address(&operation.evidence),
                            },
                            ty,
                            evidence: operation.evidence.clone(),
                        }),
                    },
                    evidence: operation.evidence.clone(),
                });
            }
            return;
        }

        if !via_shared_buffer
            && matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && matches!(
                expression.kind,
                SemanticExpressionKind::Call { structure_return: None, .. }
            )
            && let Some(slot) = self.try_input(
                operation,
                khymics_frontend::disasm::call_abi::structure_return_input_index(),
                None,
            )
            && (self.is_structure_return(&Self::abi_return_type(&expression))
                || (self.may_hide_indirect_return(&expression.ty)
                    && self.is_frame_address(&slot, 0)))
        {
            // 共享泛型的 List<T>.get_Item 在 metadata 里返回 object，此时还不能
            // 凭类型判 sret。AAPCS64 的 x8 若已是栈槽地址，那就是间接结果指针。
            // 缓冲就在帧基址上（`mov x8, sp`）时写成 `sp + 0`：裸局部在 IR 里是「结果写进这个变量」（见 FrameAddressExpression）。
            let mut rebuilt = (*expression).clone();
            if let SemanticExpressionKind::Call { structure_return, .. } = &mut rebuilt.kind {
                *structure_return = Some(
                    if matches!(slot.kind, SemanticExpressionKind::Local { .. })
                        && self.is_frame_address(&slot, 0)
                    {
                        self.frame_address_expression(&slot)
                    } else {
                        slot.clone()
                    },
                );
            }
            expression = Arc::new(rebuilt);
        }

        let return_register: String = if !khymics_frontend::disasm::call_abi::is_arm32()
            && matches!(expression.ty, TypeConstraint::Unknown { .. })
            && self.reads_after_call_deep(operation, "v0")
            && !self.reads_after_call_deep(operation, "x0")
        {
            "v0".to_string()
        } else if matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
            self.return_register(&Self::abi_return_type(&expression))
        } else {
            self.return_register(&expression.ty)
        };
        let mut result: Option<SsaValueId> = if via_shared_buffer {
            None
        } else {
            operation.outputs.iter().copied().find(|output| {
                self.source
                    .values
                    .get(output)
                    .is_some_and(|value| value.variable.as_ref() == return_register.as_str())
            })
        };
        if !via_shared_buffer && result.is_none() && operation.outputs.len() == 1 {
            result = operation.outputs.first().copied();
        }
        // 已知返回 void 的调用：x0 里是垃圾，不能写成 `x0 = Foo()`。ret 的返回快照读 x0 会让 SSA 在每个
        // 汇合点给 x0 立 φ，这些版本又被合并成同一个局部——void 调用若也赋给它，局部就被标成 val Void，
        // 同一个局部上真正的调用结果（`if (x0 & 1)`）随后全按 Void 处理。
        if let Some(result_value) = result
            && (operation.outputs.len() == 1
                || self.used_values.contains(&result_value)
                || self.upper_half_is_read(operation))
            && !is_void_type(&expression.ty)
        {
            let target = self.value_with_type(result_value, &expression.ty);
            if let Some((whole, first)) = self.hfa_carrier(operation, &expression, &target) {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: whole,
                        value: expression.clone(),
                    },
                    evidence: operation.evidence.clone(),
                });
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target,
                        value: first,
                    },
                    evidence: operation.evidence.clone(),
                });
            } else {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target,
                        value: expression.clone(),
                    },
                    evidence: operation.evidence.clone(),
                });
            }
        } else if via_shared_buffer || {
            let abi_ty;
            let ty_ref = if matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
                abi_ty = Self::abi_return_type(&expression);
                &abi_ty
            } else {
                &expression.ty
            };
            self.is_structure_return(ty_ref)
        } {
            let local_id = self.next_synthetic_local;
            self.next_synthetic_local += 1;
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: local_id,
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: expression.ty.clone(),
                        evidence: operation.evidence.clone(),
                    }),
                    value: expression.clone(),
                },
                evidence: operation.evidence.clone(),
            });
        } else {
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Expression { value: expression },
                evidence: operation.evidence.clone(),
            });
        }

        for output in operation.outputs.iter() {
            if Some(*output) == result || !self.used_values.contains(output) {
                continue;
            }
            let (ty, register) = match self.source.values.get(output) {
                Some(value) => (
                    value.ty.clone(),
                    if value.variable.is_empty() {
                        String::new()
                    } else {
                        format!(" {}", value.variable)
                    },
                ),
                None => (
                    TypeConstraint::Unknown {
                        evidence: operation.evidence.clone(),
                    },
                    String::new(),
                ),
            };

            // 记下来：这个值按构造不携带任何信息，后面的调用若把它当实参读到，
            // 应当按"未绑定"处理并省略，而不是当成一个已定义的值原样传下去。
            // 寄存器名留给随后的 HFA lane 折叠：v1/v2 常是返回值的后几个分量，
            // 不是真正的垃圾。
            self.clobbered.insert(*output);
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: self.value(*output),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unknown {
                            reason: Arc::from(format!("调用破坏了 caller-saved 寄存器{register}")),
                            address: Self::evidence_address(&operation.evidence),
                        },
                        ty,
                        evidence: operation.evidence.clone(),
                    }),
                },
                evidence: operation.evidence.clone(),
            });
        }
    }

    /// 调用输出里承载返回值的那一枚寄存器。AAPCS64：HFA 走 `v0`，
    /// 大于 16 字节的聚合走 sret `x8`，其余（含 ≤8 字节值类型、事实不足）走 `x0`。
    /// 不能把所有非 HFA 值类型都当成 sret——≤8 字节的句柄/小结构在 `w0`/`x0`。
    fn return_register(&self, ty: &TypeConstraint) -> String {
        // AAPCS32 softfp returns scalars, HFAs and the sret pointer in r0 (x0 canonical).
        if khymics_frontend::disasm::call_abi::is_arm32() {
            return "x0".to_string();
        }
        if matches!(ty, TypeConstraint::Float { .. }) {
            return "v0".to_string();
        }
        if let TypeConstraint::ManagedValue { .. } = ty
            && !is_void_type(ty)
        {
            let classified = self
                .resolvers
                .abi
                .as_ref()
                .and_then(|abi| abi.try_classify_value_type_return(ty));
            if classified
                .as_ref()
                .is_some_and(|layout| layout.is_homogeneous_floating_aggregate())
            {
                return "v0".to_string();
            }
            if Self::is_indirect_structure_return(classified.as_ref()) {
                return "x8".to_string();
            }
            return "x0".to_string();
        }
        "x0".to_string()
    }

    /// 值类型返回走哪里按这次调用的实例定：共享入口声明的 `UniTask<T>` 按 T 是引用算 24 字节走 sret，隐藏 MethodInfo 证出是
    /// `UniTask<bool>` 时只有 16 字节，结果在 x0、x1（AAPCS64 B.6）。按声明算就把结果当成没有，后面读它的帧写也跟着被当死写删掉。
    /// 声明的返回类型解不出（共享泛型方法的 T 在返回类型的实参里）时同样按实例：`Addressables.LoadAssetAsync<GameObject>` 的 24 字节句柄走 sret。
    fn abi_return_type(call: &SemanticExpression) -> TypeConstraint {
        if let SemanticExpressionKind::Call {
            instance_value_return: Some(instance),
            ..
        } = &call.kind
        {
            TypeConstraint::ManagedValue {
                ty: instance.clone(),
                evidence: call.evidence.clone(),
            }
        } else {
            call.ty.clone()
        }
    }

    pub(crate) fn is_frame_address(&mut self, expression: &SemanticExpression, depth: i32) -> bool {
        if depth > 8 {
            return false;
        }
        let mut current = expression.clone();
        let mut seen: std::collections::HashSet<i32> = std::collections::HashSet::new();
        while let SemanticExpressionKind::Local {
            id, preferred_name, ..
        } = &current.kind
        {
            if !seen.insert(*id) {
                break;
            }
            let ssa_id = SsaValueId(*id);
            let known = { self.known_values_cell.borrow().get(&ssa_id).cloned() };
            if let Some(known) = known {
                current = (*known).clone();
                continue;
            }
            if preferred_name
                .as_ref()
                .is_some_and(|name| name.as_ref() == "sp" || name.as_ref() == "wsp")
            {
                return true;
            }
            // 一般局部（`x8 = sp + 136`）：已知值表里没有，回到 SSA 定义看它是不是帧地址算术。
            if let Some(arithmetic) = self.definition(ssa_id).cloned()
                && matches!(
                    arithmetic.opcode,
                    MachineOpcode::Add | MachineOpcode::Subtract
                )
                && arithmetic.inputs.len() == 2
            {
                let operands: Vec<SemanticExpression> = arithmetic
                    .inputs
                    .iter()
                    .map(|input| (*self.value(*input)).clone())
                    .collect();
                return operands.iter().any(|operand| {
                    matches!(operand.kind, SemanticExpressionKind::Constant { .. })
                }) && operands.iter().any(|operand| {
                    !matches!(operand.kind, SemanticExpressionKind::Constant { .. })
                        && self.is_frame_address(operand, depth + 1)
                });
            }
            return false;
        }

        // `x8 = sp#89 + 8`：地址算术的操作数是局部，得顺着已知值再看一层。
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-" | "|")
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                let left = (*left).clone();
                return self.is_frame_address(&left, depth + 1);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "|")
                && matches!(left.kind, SemanticExpressionKind::Constant { .. }) =>
            {
                let right = (*right).clone();
                return self.is_frame_address(&right, depth + 1);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            ) && arguments.len() == 2 =>
            {
                let first = arguments[0].clone();
                let second = arguments[1].clone();
                return self.is_frame_address(&first, depth + 1)
                    || self.is_frame_address(&second, depth + 1);
            }
            _ => {}
        }

        super::frame_pointer_address_folding::FramePointerAddressFolding::is_frame_address(
            &current,
        ) || super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(
            &current,
        )
    }

    /// 大于 16 字节的聚合经 `x8` 写回。不能拿 `IAbiLayoutClassifier.Classify`
    /// 的 Pointer 兜底当 sret——那把 ≤8 字节的句柄也算进去了。
    /// ABI 分类量不出（mscorlib 的 `AsyncTaskMethodBuilder` 这类字段事实不全的结构体）时，
    /// 退回 metadata 的实例体积：AAPCS64 §6.9 下大于 16 字节的复合类型只有 HFA（至多 4 个同型浮点，
    /// 最大 32 字节）不走 x8；首字段不是浮点的复合类型不可能是 HFA。
    /// 调用时 x8 指着帧，只有返回类型可能其实是大值类型时才算间接结果缓冲（`IndirectResultAbi`）。
    /// 值类型照旧看帧地址：共享泛型擦掉实参之后，按签名量出来的体积可能比真实实例小。
    /// 值类型量得出体积时不用猜：16 字节以内的不走 x8，这时 x8 里的帧地址只是临时值（g1 GA_MiniJSON：`add x8, sp, #0x18` 存的是别的槽的地址，枚举返回值曾被写进那一格，`parser` 成了 `nextToken`）。
    fn is_structure_return(&self, ty: &TypeConstraint) -> bool {
        if !matches!(ty, TypeConstraint::ManagedValue { .. }) || is_void_type(ty) {
            return false;
        }
        let classified = self
            .resolvers
            .abi
            .as_ref()
            .and_then(|abi| abi.try_classify_value_type_return(ty));
        if let Some(layout) = &classified {
            return Self::is_indirect_structure_return(Some(layout));
        }
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return false;
        };
        let Some(lookup) = self.resolvers.fields_adapter() else {
            return false;
        };
        let Some(size) = lookup.unboxed_instance_size(key, None) else {
            return false;
        };
        if size <= 16 {
            return false;
        }
        if size > 32 {
            return true;
        }
        lookup
            .find_instance_field(key, 0, None)
            .is_some_and(|first| !matches!(first.ty, TypeConstraint::Float { .. }))
    }

    /// 本方法经 x8 交结果时，尾调用的被调方是不是往那块缓冲里写结果的那个（`return Other(…)`：x8 原样传下去）。
    /// 被调方入口不读 x8（按它的机器码），或者签名说明它的返回值不走 x8（void、标量、引用、放得进寄存器的值类型），就不是。
    fn tail_callee_fills_the_indirect_result(
        &mut self,
        operation: &SsaOperation,
        expression: &SemanticExpression,
    ) -> bool {
        if self.callee_ignores_indirect_result(operation) {
            return false;
        }
        if matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && super::indirect_result_abi::IndirectResultAbi::admit(
                Some(&Self::abi_return_type(expression)),
                match &expression.kind {
                    SemanticExpressionKind::Call {
                        structure_return, ..
                    } => structure_return.clone(),
                    _ => None,
                },
                self.resolvers.abi.as_deref(),
            )
            .is_none()
        {
            return false;
        }
        // 尾调用返回的是另一种具体值类型（例如 Settings.defaultSettings 尾调用 CurvesSettings.defaultSettings
        // 往 x8 + offset(curves) 写子结构体），绝不能把子结构体调用误当成整颗外层结构体的返回值。
        // NOTE(port): expression.is Call 时两边都应是 ManagedValue 才进入此判；非 Call 不判。
        // (let-else 块必须发散，故此处不单独解构，判据在下方 if-let 中。)
        if matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && let (
                TypeConstraint::ManagedValue { ty: method_ret, .. },
                TypeConstraint::ManagedValue { ty: callee_ret, .. },
            ) = (&self.method_model.return_type, &expression.ty)
            && !Self::is_open_or_shared_placeholder(method_ret)
            && !Self::is_open_or_shared_placeholder(callee_ret)
            && !TypeKey::same_definition(method_ret, callee_ret)
        {
            return false;
        }

        let sret_index = khymics_frontend::disasm::call_abi::structure_return_input_index();
        if (operation.inputs.len() as i32) > sret_index {
            let sret_input = operation.inputs[sret_index as usize];
            if let Some(fields) = &self.resolvers.fields
                && let Some((_, offset, _)) =
                    fields.try_decompose_address(self.source, sret_input, 0)
                && offset != 0
            {
                return false;
            }
            if self.has_non_zero_address_offset(sret_input) {
                return false;
            }
        }
        true
    }

    fn is_open_or_shared_placeholder(ty: &TypeKey) -> bool {
        (ty.assembly.is_empty() && ty.namespace.is_empty() && !ty.is_constructed())
            || matches!(
                ty.name.as_ref(),
                "__Il2CppFullySharedGenericType"
                    | "__Il2CppFullySharedGenericStructType"
                    | "Il2CppFullySharedGenericAny"
            )
    }

    fn has_non_zero_address_offset(&mut self, value_id: SsaValueId) -> bool {
        let Some(op) = self.definition(value_id).cloned() else {
            return false;
        };
        if !matches!(op.opcode, MachineOpcode::Add | MachineOpcode::Subtract)
            || op.inputs.len() != 2
        {
            return false;
        }
        op.inputs.iter().any(|input| {
            let value = self.value(*input);
            matches!(value.kind, SemanticExpressionKind::Constant { .. })
                && super::semantic_constants::SemanticConstants::try_int64(&value)
                    .is_some_and(|delta| delta != 0)
        })
    }

    fn try_resolve_indirect_field_target(
        &mut self,
        operation: &SsaOperation,
        managed: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = self.resolvers.fields_adapter()?;
        let TypeConstraint::ManagedValue {
            ty: callee_value_type,
            ..
        } = &managed.ty
        else {
            return None;
        };
        if Self::is_open_or_shared_placeholder(callee_value_type) {
            return None;
        }
        let sret_index = khymics_frontend::disasm::call_abi::structure_return_input_index();
        if (operation.inputs.len() as i32) <= sret_index {
            return None;
        }
        let sret_ssa = operation.inputs[sret_index as usize];
        let mut host_id = sret_ssa;
        let mut total_offset: i64 = 0;
        let mut decomposed_owner: Option<TypeKey> = None;
        let decomposed = self
            .resolvers
            .fields
            .as_ref()
            .and_then(|fields| fields.try_decompose_address(self.source, sret_ssa, 0));
        if let Some((decomposed_host, decomposed_offset, owner)) = decomposed
            && decomposed_offset >= 0
        {
            host_id = decomposed_host;
            total_offset = i64::from(decomposed_offset);
            decomposed_owner = owner;
        } else if let Some(add_op) = self.definition(sret_ssa).cloned()
            && add_op.opcode == MachineOpcode::Add
            && add_op.inputs.len() == 2
        {
            let left = self.value(add_op.inputs[0]);
            let right = self.value(add_op.inputs[1]);
            if let Some(right_delta) =
                super::semantic_constants::SemanticConstants::try_int64(&right)
                && right_delta > 0
            {
                host_id = add_op.inputs[0];
                total_offset = right_delta;
            } else if let Some(left_delta) =
                super::semantic_constants::SemanticConstants::try_int64(&left)
                && left_delta > 0
            {
                host_id = add_op.inputs[1];
                total_offset = left_delta;
            }
        }

        let receiver = self.value(host_id);
        if self.is_frame_address(&receiver, 0) || ManagedArrayType::is_array(&receiver.ty) {
            return None;
        }

        let owner_key = decomposed_owner.or_else(|| match &receiver.ty {
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference.clone()),
            _ => None,
        });
        let Some(resolved_owner_key) = owner_key else {
            return None;
        };
        if total_offset == 0 && TypeKey::same_definition(&resolved_owner_key, callee_value_type) {
            return None;
        }

        self.try_resolve_typed_sub_struct_field(
            &receiver,
            &resolved_owner_key,
            total_offset,
            matches!(receiver.ty, TypeConstraint::ManagedValue { .. }),
            callee_value_type,
            &*lookup,
            &operation.evidence,
            0,
        )
    }

    fn try_resolve_typed_sub_struct_field(
        &mut self,
        receiver: &SemanticExpression,
        owner: &TypeKey,
        remaining_offset: i64,
        owner_is_unboxed_value: bool,
        target_value_type: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth >= 6 || remaining_offset < 0 {
            return None;
        }
        if owner_is_unboxed_value
            && let Some(all_fields) = lookup.complete_unboxed_instance_fields(owner, None)
            && !all_fields.is_empty()
        {
            for (off, binding) in &all_fields {
                if *off == remaining_offset
                    && let TypeConstraint::ManagedValue { ty: field_type, .. } = &binding.ty
                    && TypeKey::same_definition(field_type, target_value_type)
                {
                    return Some(Arc::new(field_expr(
                        &binding.key,
                        Some(receiver.clone()),
                        false,
                        binding.ty.clone(),
                        evidence,
                    )));
                }
            }
            for (off, binding) in &all_fields {
                if *off > remaining_offset {
                    continue;
                }
                let TypeConstraint::ManagedValue {
                    ty: nested_type, ..
                } = &binding.ty
                else {
                    continue;
                };
                if TypeKey::same_definition(nested_type, owner) {
                    continue;
                }
                let Some(nested_size) = lookup
                    .unboxed_instance_size(nested_type, Some(&self.source.method.declaring_type))
                else {
                    continue;
                };
                if nested_size <= 0 || remaining_offset >= off + i64::from(nested_size) {
                    continue;
                }
                let nested_receiver = field_expr(
                    &binding.key,
                    Some(receiver.clone()),
                    false,
                    binding.ty.clone(),
                    evidence,
                );
                if let Some(field_target) = self.try_resolve_typed_sub_struct_field(
                    &nested_receiver,
                    nested_type,
                    remaining_offset - off,
                    true,
                    target_value_type,
                    lookup,
                    evidence,
                    depth + 1,
                ) {
                    return Some(field_target);
                }
            }
            return None;
        }

        let direct = lookup.find_instance_field(
            owner,
            remaining_offset,
            Some(&self.source.method.declaring_type),
        )?;
        if let TypeConstraint::ManagedValue {
            ty: direct_type, ..
        } = &direct.ty
            && TypeKey::same_definition(direct_type, target_value_type)
        {
            return Some(Arc::new(field_expr(
                &direct.key,
                Some(receiver.clone()),
                false,
                direct.ty.clone(),
                evidence,
            )));
        }
        None
    }

    fn may_hide_indirect_return(&self, ty: &TypeConstraint) -> bool {
        super::indirect_result_abi::IndirectResultAbi::may_return_indirectly(Some(ty))
            && !(matches!(ty, TypeConstraint::ManagedValue { ty: value, .. } if self
                .resolvers
                .fields_adapter()
                .and_then(|fields| fields.unboxed_instance_size(value, None))
                .is_some_and(|size| size <= 16)))
    }

    /// 调用之后这枚返回寄存器被真正读过：存储、算术、比较、拷贝，或本方法按自己的返回寄存器把它交出去。
    /// 下一次调用与 ret 按 ABI 抄下的整排寄存器快照不算读。编译器不会去读调用之后未定义的寄存器，
    /// 返回类型未知时，被读的那一枚就是这次调用放结果的地方（虚 getter 返回 float 时在 v0）。
    /// NOTE(port): 与 Expressions 尾部同名方法并存（两套口径不一致）：Expressions
    /// 侧为 `ReadsAfterCall`（TailCall 返回寄存器 + ReadValues 命中）；本侧为
    /// Resolution 家族的深读判定。集成时改名 `reads_after_call_deep` 并统一。
    fn reads_after_call_deep(&mut self, call: &SsaOperation, register: &str) -> bool {
        call.outputs.iter().any(|output| {
            self.source
                .values
                .get(output)
                .is_some_and(|value| value.variable.as_ref() == register)
                && self.read_beyond_snapshots(
                    *output,
                    register,
                    &mut std::collections::HashSet::new(),
                )
        })
    }

    fn read_beyond_snapshots(
        &mut self,
        id: SsaValueId,
        register: &str,
        seen: &mut std::collections::HashSet<SsaValueId>,
    ) -> bool {
        if !seen.insert(id) {
            return false;
        }
        let Some(consumers) = self.consumers_of(id) else {
            return false;
        };
        for consumer in &consumers {
            match consumer.opcode {
                // 下一次调用按 ABI 抄下整排实参寄存器；值若坐在别的寄存器的实参槽上（fmov s1, s0 被拷贝传播吃掉），
                // 那是编译器把它挪过去的，是真读。
                MachineOpcode::Call | MachineOpcode::TailCall => {
                    if let Some(slots) = Self::argument_slot_registers(
                        consumer,
                        Self::indirect_target_input_index(consumer),
                    ) && consumer.inputs.iter().enumerate().any(|(index, input)| {
                        *input == id && index < slots.len() && slots[index].as_str() != register
                    }) {
                        return true;
                    }
                }
                MachineOpcode::IndirectBranch => continue,
                MachineOpcode::Return => {
                    if self.return_register(&self.method_model.return_type) != register {
                        continue;
                    }
                    return true;
                }
                MachineOpcode::Phi => {
                    let outputs: Vec<SsaValueId> = consumer.outputs.to_vec();
                    if outputs
                        .iter()
                        .any(|output| self.read_beyond_snapshots(*output, register, seen))
                    {
                        return true;
                    }
                }
                _ => return true,
            }
        }
        false
    }

    fn string_type(evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("System.Private.CoreLib", "System", "String")),
            evidence: evidence.clone(),
        }
    }

    /// 描出的 16×float 乘法：用户实参是两颗矩阵（地址在 x0/x1），结果走 sret x8。
    /// 类型优先用 helper 绑定时记下的 T；没有就退回 Unity 的 `Matrix4x4`——它是
    /// 2020–6000 里唯一的 64 字节 16-float 聚合。
    fn try_lower_outlined_float_multiply(
        &mut self,
        operation: &SsaOperation,
        helper: &HelperIdentity,
        proof: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let left = self.try_input(operation, 0, None)?;
        let right = self.try_input(operation, 1, None)?;
        if Self::is_scalar_residue(&left) || Self::is_scalar_residue(&right) {
            return None;
        }
        let ty = helper.managed_type.clone().unwrap_or_else(|| {
            TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Matrix4x4")
        });
        let evidence = operation.evidence.union(proof);
        let value = TypeConstraint::ManagedValue {
            ty: ty.clone(),
            evidence: evidence.clone(),
        };
        let sret = self.try_input(
            operation,
            khymics_frontend::disasm::call_abi::structure_return_input_index(),
            None,
        );
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(ty.clone(), Arc::from("op_Multiply"))),
                display_name: Arc::from("op_Multiply"),
                receiver: None,
                arguments: Arc::from(vec![(*left).clone(), (*right).clone()]),
                dispatch: khymics_core::ir::CallDispatch::Direct,
                parameter_types: Arc::from(vec![value.clone(), value.clone()]),
                structure_return: sret,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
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
            ty: value,
            evidence,
        }))
    }

    /// 目标未知时 lowering 会把还活着的 SIMD 残值列成实参。x0/x1 必须是聚合地址，
    /// 不能是刚才算 warp 留下的 float。
    fn is_scalar_residue(expression: &SemanticExpression) -> bool {
        matches!(expression.ty, TypeConstraint::Float { .. })
            || matches!(
                expression.ty,
                TypeConstraint::Integer { width, .. } if width <= 32
            )
    }

    pub(crate) fn try_resolve_helper(
        &self,
        operation: &SsaOperation,
    ) -> Option<(HelperIdentity, EvidenceSet)> {
        let address = self
            .resolvers
            .addresses
            .as_ref()
            .and_then(|resolver| resolver.resolve_address(self.source, operation))
            .filter(|fact| fact.can_rewrite());
        if let Some(address) = address
            && let Some((helper, binding_evidence)) =
                self.helper_bindings.try_get_fact(address.value)
        {
            return Some((helper, address.evidence.union(&binding_evidence)));
        }

        let got = self
            .resolvers
            .got
            .as_ref()
            .and_then(|resolver| resolver.resolve_got(self.source, operation))
            .filter(|fact| fact.can_rewrite());
        if let Some(got) = got
            && let Some(target_address) = got.value.target_address
            && let Some((helper, binding_evidence)) =
                self.helper_bindings.try_get_fact(target_address)
        {
            return Some((helper, got.evidence.union(&binding_evidence)));
        }

        None
    }

    fn lower_helper_expression(
        &mut self,
        operation: &SsaOperation,
        helper: &HelperIdentity,
        proof: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let mut elided: i32 = 0;
        let identity_map = helper.argument_map.is_empty()
            || helper
                .argument_map
                .iter()
                .enumerate()
                .all(|(index, source)| *source == index as i32);
        // Object::New(Il2CppClass*) 只收 klass（libil2cpp 2020–6000 同一签名）：调用点上碰巧还活着的 x1 不是它的实参，
        // 带上就会被后面的「分配 + 构造」折叠当成构造实参。签名同样固定的几种（装箱 (klass, data)、懒初始化 (slot)、类初始化 (klass)、
        // 类型检查 (obj, klass)、写屏障 (target, value)、判空 (obj)）一样按规范元数取：它们的体深处会调到判不出的运行时函数，
        // 入口分析只能保守地把还没动过的寄存器全算读，调用前 v0 里留着的东西就成了装箱的第三个实参（g3 JSONParser.ParseValue 的
        // catch 里 `return 0` 剩成 `call.unknown(typeof(Int32), 0, default(object))`）。
        let count: Option<i32> = helper.argument_count.or_else(|| {
            if matches!(
                helper.operation,
                RuntimeOperation::ObjectNew
                    | RuntimeOperation::Box
                    | RuntimeOperation::MetadataInit
                    | RuntimeOperation::ClassInit
                    | RuntimeOperation::TypeInit
                    | RuntimeOperation::IsInst
                    | RuntimeOperation::CastClass
                    | RuntimeOperation::WriteBarrier
                    | RuntimeOperation::NullCheck
            ) {
                Some(Self::canonical_arity(helper.operation))
            } else {
                None
            }
        });
        let arguments: Arc<[SemanticExpression]> = if !identity_map {
            Arc::from(
                helper
                    .map_arguments(&operation.inputs)
                    .iter()
                    .map(|input| (*self.value(*input)).clone())
                    .collect::<Vec<_>>(),
            )
        } else if let Some(known) = count {
            let take = known.max(0) as usize;
            Arc::from(
                operation
                    .inputs
                    .iter()
                    .take(take)
                    .map(|input| (*self.value(*input)).clone())
                    .collect::<Vec<_>>(),
            )
        } else {
            let (args, elided_count) = self.arity_unknown_arguments(operation);
            elided = elided_count;
            args
        };
        let evidence = self.with_elision_note(&operation.evidence.union(proof), elided);
        let return_type = helper
            .return_type
            .clone()
            .or_else(|| {
                if helper.operation == RuntimeOperation::ObjectNew {
                    self.allocated_object_type(operation)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| self.output_type(operation).clone());

        if helper.operation == RuntimeOperation::ObjectNew
            && let Some(object_type) = &helper.managed_type
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(Vec::new()),
                    parameter_types: Arc::from(Vec::new()),
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: helper.return_type.clone().unwrap_or_else(|| {
                    TypeConstraint::ManagedReference {
                        ty: Some(object_type.clone()),
                        evidence: evidence.clone(),
                    }
                }),
                evidence,
            });
        }

        if helper.operation == RuntimeOperation::ArrayNew
            && let Some(element_type) = &helper.managed_type
            && arguments.len() >= 2
        {
            let element_count = arguments[1].clone();
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewArray {
                    element_type: element_type.clone(),
                    length: Arc::new(element_count),
                    extra_lengths: Arc::from(Vec::new()),
                    elements: Arc::from(Vec::new()),
                    raw_byte_elements: Arc::from(Vec::new()),
                },
                ty: ManagedArrayType::allocated(
                    element_type,
                    helper.return_type.as_ref(),
                    &evidence,
                ),
                evidence,
            });
        }

        // 造异常对象的 helper（GetArgumentNullException(paramName) / GetInvalidCastException(...)）：就是 `new T(args)`。
        if helper.operation == RuntimeOperation::ExceptionNew
            && let Some(exception_type) = &helper.managed_type
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: exception_type.clone(),
                    arguments: if arguments.is_empty() {
                        Self::exception_message_arguments(helper, &evidence)
                    } else {
                        arguments.clone()
                    },
                    parameter_types: Arc::from(Vec::new()),
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: TypeConstraint::ManagedReference {
                    ty: Some(exception_type.clone()),
                    evidence: evidence.clone(),
                },
                evidence,
            });
        }

        // 这些操作的调用惯用形（`call.unknown(typeof(T))` 是 object_new、`call.unknown(&T_var)` 是懒初始化……）
        // 已有整套按形状认的趟；名字仍写 call.unknown 让它们照常工作，把操作挂在 Operation 上供最后精确兜底。
        // 接口派发慢路径（GetInterfaceInvokeDataFromVTable(obj, itf, slot)）也留 call.unknown：VirtualDispatchFolding 按这个形认。
        // _Unwind_Resume 也留 call.unknown：结构化层的 personality 残渣判断（IsResume）按这个名字认落地点收尾。
        if matches!(
            helper.operation,
            RuntimeOperation::ObjectNew
                | RuntimeOperation::ClassInit
                | RuntimeOperation::MetadataInit
                | RuntimeOperation::Box
                | RuntimeOperation::Unbox
                | RuntimeOperation::IsInst
                | RuntimeOperation::CastClass
                | RuntimeOperation::ArrayNew
                | RuntimeOperation::TypeInit
                | RuntimeOperation::IsAssignableFrom
                | RuntimeOperation::Terminate
                | RuntimeOperation::CompareExchange
                | RuntimeOperation::Exchange
                | RuntimeOperation::UnwindResume
                | RuntimeOperation::GetExecutingAssembly
        ) || (helper.operation == RuntimeOperation::Interface
            && helper.argument_count == Some(3))
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: Some(helper.operation),
                    name: Arc::from("call.unknown"),
                    arguments,
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: helper.name.as_ref() == "InterfaceInvoker",
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: return_type,
                evidence,
            });
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: Some(helper.operation),
                name: Arc::from(helper.operation.intrinsic_name()),
                arguments,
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
            ty: return_type,
            evidence,
        })
    }

    /// C# `HelperWrapperBinder.CanonicalArity`（签名定死的几种 helper 的规范元数）。
    fn canonical_arity(operation: RuntimeOperation) -> i32 {
        match operation {
            RuntimeOperation::ObjectNew => 1,
            RuntimeOperation::ArrayNew => 2,
            RuntimeOperation::ClassInit => 1,
            RuntimeOperation::TypeInit => 1,
            RuntimeOperation::MetadataInit => 1,
            RuntimeOperation::Box => 2,
            RuntimeOperation::Unbox => 1,
            RuntimeOperation::IsInst => 2,
            RuntimeOperation::CastClass => 2,
            RuntimeOperation::WriteBarrier => 2,
            RuntimeOperation::Throw => 1,
            RuntimeOperation::ExceptionNew => 4,
            RuntimeOperation::IsAssignableFrom => 2,
            RuntimeOperation::CompareExchange => 3,
            RuntimeOperation::Exchange => 2,
            RuntimeOperation::UnwindResume => 1,
            RuntimeOperation::FloatAggregateMultiply => 2,
            RuntimeOperation::NullCheck => 1,
            RuntimeOperation::ArrayStoreCheck => 2,
            _ => 0,
        }
    }

    /// 分配 helper 的结果类型：`Object::New(Il2CppClass* klass)`（libil2cpp 2020–6000 同一签名）返回 klass 的一个实例。
    /// helper 自带类型（专门化的包装）时取它；否则 klass 实参是 T 的 TypeInfo usage（槽里的值，不是槽地址）时就是 T。
    /// 数组只经 array_new 建，klass 是数组类型时不认。
    pub(crate) fn allocated_object_type(&self, operation: &SsaOperation) -> Option<TypeConstraint> {
        if !matches!(
            operation.opcode,
            MachineOpcode::Call | MachineOpcode::TailCall
        ) {
            return None;
        }
        let (helper, _) = self.try_resolve_helper(operation)?;
        if helper.operation != RuntimeOperation::ObjectNew {
            return None;
        }
        if let Some(known) = &helper.managed_type {
            return Some(TypeConstraint::ManagedReference {
                ty: Some(known.clone()),
                evidence: operation.evidence.clone(),
            });
        }
        let arguments = helper.map_arguments(&operation.inputs);
        if arguments.is_empty() {
            return None;
        }
        let ty = self.try_type_info_usage(arguments[0], 0)?;
        if ManagedArrayType::is_array_key(&ty) {
            return None;
        }
        Some(TypeConstraint::ManagedReference {
            ty: Some(ty),
            evidence: operation.evidence.clone(),
        })
    }

    /// 值经单输入的搬运链追到一次 TypeInfo usage 槽值的读：那个 klass 的类型。
    fn try_type_info_usage(&self, id: SsaValueId, depth: i32) -> Option<TypeKey> {
        if depth > 8 {
            return None;
        }
        let definition = self.definition(id)?.clone();
        if let Some(resolved) = self
            .resolvers
            .metadata_usages
            .as_ref()
            .and_then(|resolver| resolver.resolve_usage(self.source, &definition))
            && resolved.can_rewrite()
            && resolved.value.kind == MetadataUsageKind::Type
            && !resolved.value.is_slot_address
            && let Some(ty) = resolved.value.ty.clone()
        {
            return Some(ty);
        }
        if definition.inputs.len() == 1 {
            return self.try_type_info_usage(definition.inputs[0], depth + 1);
        }
        None
    }

    /// helper 里写死的异常消息 → 构造实参 `("…")`；没有就是无参构造。
    fn exception_message_arguments(
        helper: &HelperIdentity,
        evidence: &EvidenceSet,
    ) -> Arc<[SemanticExpression]> {
        match &helper.message {
            Some(message) => Arc::from(vec![SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: khymics_core::ir::ConstValue::Str(message.clone()),
                    written_to_register: false,
                },
                ty: Self::string_type(evidence),
                evidence: evidence.clone(),
            }]),
            None => Arc::from(Vec::new()),
        }
    }

    fn arm32_softfp_helper_name(&self, address: u64) -> Option<&'static str> {
        let constants = self.resolvers.constants.as_ref()?;
        let base = address & !1;
        let read = |offset: u64| constants.try_read_u32(base.wrapping_add(offset * 4));
        if read(0) == Some(0xEC41_0B30)
            && read(1) == Some(0xEEF5_0B40)
            && read(2) == Some(0xEEF1_FA10)
            && read(4) == Some(0xE92D_4800)
            && read(5) == Some(0xEEF1_0B60)
            && read(6) == Some(0xEC51_0B30)
            && read(8) == Some(0xE270_0000)
            && read(9) == Some(0xE2E1_1000)
        {
            return Some("__aeabi_d2lz");
        }
        None
    }

    fn try_lower_arm32_named_native(
        &self,
        operation: &SsaOperation,
        display_name: &str,
        display_evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let evidence = operation.evidence.union(display_evidence);
        match display_name {
            "modf" => {
                let low = self.try_input(operation, 0, None)?;
                let high = self.try_input(operation, 1, None)?;
                let high_uninformative = operation
                    .inputs
                    .get(1)
                    .is_some_and(|id| self.is_uninformative_clobber(*id));
                let x = Self::arm32_combine_double_words(
                    low.clone(),
                    high.clone(),
                    high_uninformative,
                    &evidence,
                );
                let pointer = self.try_input(operation, 2, None)?;
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic {
                        operation: None,
                        name: Arc::from("call.modf"),
                        arguments: Arc::from(vec![(*x).clone(), (*pointer).clone()]),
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
                    ty: TypeConstraint::Float {
                        width: 64,
                        evidence: evidence.clone(),
                    },
                    evidence,
                }))
            }
            "__aeabi_d2lz" => {
                let low = self.try_input(operation, 0, None)?;
                let high = self.try_input(operation, 1, None)?;
                let high_uninformative = operation
                    .inputs
                    .get(1)
                    .is_some_and(|id| self.is_uninformative_clobber(*id));
                let x = Self::arm32_combine_double_words(
                    low.clone(),
                    high.clone(),
                    high_uninformative,
                    &evidence,
                );
                let target_ty = TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: x,
                    },
                    ty: target_ty,
                    evidence,
                }))
            }
            _ => None,
        }
    }

    fn candidate_call_name(
        &self,
        operation: &SsaOperation,
        target: Option<&khymics_core::evidence::ProvenFact<CallTargetBinding>>,
    ) -> (Arc<str>, EvidenceSet) {
        if let Some(target) = target
            && target.confidence != EvidenceConfidence::Unknown
            && !target.value.display_name.trim().is_empty()
        {
            return (target.value.display_name.clone(), target.evidence.clone());
        }

        let address = self
            .resolvers
            .addresses
            .as_ref()
            .and_then(|resolver| resolver.resolve_address(self.source, operation));
        if let Some(address) = &address
            && address.confidence != EvidenceConfidence::Unknown
            && let Some((helper_name, binding_evidence)) =
                self.helper_bindings.try_get_display_name(address.value)
        {
            return (helper_name, address.evidence.union(&binding_evidence));
        }

        if khymics_frontend::disasm::call_abi::is_arm32() {
            let target = address
                .as_ref()
                .map(|fact| fact.value)
                .or_else(|| Self::try_instruction_target(operation));
            if let Some(target) = target
                && let Some(helper_name) = self.arm32_softfp_helper_name(target)
            {
                let evidence = address
                    .as_ref()
                    .map(|fact| fact.evidence.clone())
                    .unwrap_or_else(|| operation.evidence.clone());
                return (Arc::from(helper_name), evidence);
            }
        }

        let got = self
            .resolvers
            .got
            .as_ref()
            .and_then(|resolver| resolver.resolve_got(self.source, operation));
        if let Some(got) = &got
            && got.confidence != EvidenceConfidence::Unknown
            && let Some(target_address) = got.value.target_address
            && let Some((helper_name, binding_evidence)) =
                self.helper_bindings.try_get_display_name(target_address)
        {
            return (helper_name, got.evidence.union(&binding_evidence));
        }

        // 最后看是不是走 PLT 的导入函数。走到这里说明既不是托管方法、也不在画像授权的
        // helper 名单里——C++ 运行时那一侧就是这样，它们的名字挂在重定位项上。
        // 发真名总好过一律叫 unknown：读的人至少能看出调用了谁。
        if let Some(imports) = &self.resolvers.imported_symbols {
            let candidates = [
                address.as_ref().map(|fact| fact.value),
                got.as_ref().and_then(|fact| fact.value.target_address),
            ];
            for candidate in candidates.into_iter().flatten() {
                if let Some(imported) = imports.try_get_name(candidate) {
                    let ev = EvidenceRef::new(
                        EvidenceSourceKind::Derived,
                        EvidenceConfidence::Fact,
                        Arc::from("call.plt"),
                        Arc::from(format!(
                            "0x{candidate:X} 是 PLT 桩，重定位项指向导入符号 {imported}"
                        )),
                    );
                    return (imported, EvidenceSet::new(vec![ev]));
                }
            }
        }

        (Arc::from("unknown"), EvidenceSet::empty())
    }

    /// 栈传形参在出参区里的字节数：基元按宽度，引用 / 指针 8，值类型按按值传的分类（9–16 字节占两格）。
    fn stack_argument_size(&self, declared: Option<&TypeConstraint>) -> i32 {
        match declared {
            Some(TypeConstraint::Integer { width, .. }) if *width > 0 => ((*width + 7) / 8).max(1),
            Some(TypeConstraint::Float { width, .. }) if *width > 0 => width / 8,
            Some(TypeConstraint::Enum { underlying, .. }) => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => ((*width + 7) / 8).max(1),
                _ => Self::pointer_bytes(),
            },
            Some(TypeConstraint::ManagedValue { .. }) => {
                let layout = self
                    .resolvers
                    .abi
                    .as_ref()
                    .and_then(|abi| abi.try_classify_value_type_return(declared.unwrap()));
                match layout {
                    Some(layout)
                        if layout.size > 0
                            && (layout.size <= 16 || layout.is_homogeneous_aggregate()) =>
                    {
                        layout.size
                    }
                    _ => Self::pointer_bytes(),
                }
            }
            _ => Self::pointer_bytes(),
        }
    }

    fn pointer_bytes() -> i32 {
        if khymics_frontend::disasm::call_abi::is_arm32() {
            4
        } else {
            8
        }
    }

    fn try_argument(
        &mut self,
        operation: &SsaOperation,
        input_index: i32,
        declared: Option<&TypeConstraint>,
    ) -> Option<Arc<SemanticExpression>> {
        if khymics_frontend::disasm::call_abi::is_arm32()
            && matches!(
                declared,
                Some(TypeConstraint::Float { width: 64, .. })
            )
        {
            let low = self.try_input(operation, input_index, None)?;
            let high = self.try_input(operation, input_index + 1, None)?;
            let high_uninformative = operation
                .inputs
                .get((input_index + 1) as usize)
                .is_some_and(|id| self.is_uninformative_clobber(*id));
            return Some(Self::arm32_combine_double_words(
                low.clone(),
                high.clone(),
                high_uninformative,
                &operation.evidence,
            ));
        }
        let abi = self.resolvers.abi.as_deref();
        // 落在栈上的形参没有输入寄存器：放出参区占位，语义层按调用前写进 [sp + 偏移] 的值填上。
        // 尾调用（b）时本帧已拆，sp 回到入口：出参区是本方法自己的入参区。
        if let Some((stack_offset, indirect_stack)) =
            khymics_frontend::disasm::call_abi::is_any_stack_input(input_index)
        {
            // AAPCS64 IndirectStack（>16B 聚合）：栈槽存放的是 8 字节指针而非按值结构体本体。
            let stack_size = if indirect_stack {
                8
            } else {
                self.stack_argument_size(declared)
            };
            let unread = self
                .resolvers
                .entry_stack_arguments
                .as_ref()
                .is_some_and(|stack_uses| {
                    Self::try_instruction_target(operation).is_some_and(|callee| {
                        !stack_uses.reads_incoming(callee, stack_offset, stack_size)
                    })
                });
            return Some(Arc::new(super::stack_argument_binding::StackArgumentBinding::placeholder(
                stack_offset,
                stack_size,
                declared.cloned().unwrap_or_else(|| TypeConstraint::Unknown {
                    evidence: operation.evidence.clone(),
                }),
                &operation.evidence,
                operation.opcode == MachineOpcode::TailCall,
                unread,
            )));
        }

        let count = declared
            .map(|ty| super::hfa_value_packing::HfaValuePacking::homogeneous_count(ty, abi))
            .unwrap_or(1);
        if count <= 1 || declared.is_none() {
            if let Some(managed) = declared
                && matches!(managed, TypeConstraint::ManagedValue { .. })
                && let Some(argument) =
                    self.try_pack_two_register_argument(operation, input_index, managed)
            {
                return Some(argument);
            }
            return self.try_input(operation, input_index, declared);
        }
        let declared = declared.unwrap();

        let first = self.try_input(operation, input_index, None)?;
        if super::hfa_value_packing::HfaValuePacking::is_packed_value(&first, declared) {
            let mut lanes: Vec<SemanticExpression> = vec![(*first).clone(); count.max(0) as usize];
            lanes[0] = (*first).clone();
            let lane_element = super::hfa_value_packing::HfaValuePacking::element_type(
                declared,
                abi,
                &operation.evidence,
            );
            for offset in 1..count {
                if let Some(next) = self.try_input(operation, input_index + offset, None) {
                    // 常量是寄存器里的位串（`mov w8, #0x446f0000; fmov s1, w8` 是 956f，SSA 跟着 w8 定成 i32）：
                    // 按 HFA 元素类型取，才是那个 float，不会被当成「不是 float 的残 lane」丢掉。
                    lanes[offset as usize] =
                        if matches!(next.kind, SemanticExpressionKind::Constant { .. })
                            && let Some(typed) =
                                self.try_input(operation, input_index + offset, Some(&lane_element))
                        {
                            (*typed).clone()
                        } else {
                            (*next).clone()
                        };
                }
            }
            let argument = super::hfa_value_packing::HfaValuePacking::try_insert_scalar_lanes(
                &first,
                &lanes,
                declared,
                abi,
                &operation.evidence,
                false,
            )
            .unwrap_or_else(|| first.clone());
            return Some(argument);
        }

        let evidence = operation.evidence.clone();
        let element =
            super::hfa_value_packing::HfaValuePacking::element_type(declared, abi, &evidence);
        let mut parts: Vec<SemanticExpression> = vec![(*first).clone(); count.max(0) as usize];
        let mut has_pending_call_lane = false;
        // 第一格和后面几格一样按元素类型取：`movi d0, #0` 是调用前真写的 0，留成裸整数 0 会被当成寄存器残渣，换成前面某次返回的分量
        // （g1 FurnitureObject：`new Vector3(0f, euler.y + 90f, 0f)` 成了 `new Vector3(euler.x, euler.y + 90f, 0f)`）。
        let first_input = if matches!(first.kind, SemanticExpressionKind::Constant { .. })
            && let Some(typed_first) = self.try_input(operation, input_index, Some(&element))
        {
            typed_first
        } else {
            first.clone()
        };
        if (input_index as usize) < operation.inputs.len()
            && self.is_pending_unresolved_call_lane(
                operation.inputs[input_index as usize],
                &first_input,
            )
        {
            let mut pending = (*first_input).clone();
            pending.ty = element.clone();
            parts[0] = pending;
            has_pending_call_lane = true;
        } else {
            parts[0] = (*super::hfa_value_packing::HfaValuePacking::replace_placeholder(
                &first_input,
                &element,
                &evidence,
            ))
            .clone();
        }

        let mut written_zeros = matches!(first.kind, SemanticExpressionKind::Constant { .. });
        for offset in 1..count {
            if let Some(next) = self.try_input(operation, input_index + offset, Some(&element)) {
                written_zeros &= matches!(next.kind, SemanticExpressionKind::Constant { .. });
                if ((input_index + offset) as usize) < operation.inputs.len()
                    && self.is_pending_unresolved_call_lane(
                        operation.inputs[(input_index + offset) as usize],
                        &next,
                    )
                {
                    // 前一条未解析调用（如外提的原生多浮点叶子函数或未定型的间接调用）的结果寄存器 v1..v3 不可在降层时抹成 0f：
                    // 保留占位让后续 NativeCalleeInlining / CallResultRegisterBinding 按调用身份精确接回真正分量。
                    let mut pending = (*next).clone();
                    pending.ty = element.clone();
                    parts[offset as usize] = pending;
                    has_pending_call_lane = true;
                } else {
                    parts[offset as usize] =
                        (*super::hfa_value_packing::HfaValuePacking::replace_placeholder(
                            &next, &element, &evidence,
                        ))
                        .clone();
                }
            } else {
                written_zeros = false;
                parts[offset as usize] =
                    super::hfa_value_packing::HfaValuePacking::zero(&element, &evidence);
            }
        }

        if !has_pending_call_lane
            && parts.iter().all(|part| {
                super::hfa_value_packing::HfaValuePacking::is_placeholder_component(part)
            })
        {
            // 每条 lane 都是写定的 0（`fmov s0, wzr; fmov s1, wzr; fmov s2, wzr`），不是没定义的寄存器：这颗实参就是 default(T)。
            // 退回首个输入会把它交成那个整数 0（g4 GameLevelMgr.Start 的 `localPosition = 0`）。都没定义时仍不凭空造值。
            if written_zeros {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
                    ty: declared.clone(),
                    evidence,
                }));
            }
            return self.try_input(operation, input_index, Some(declared));
        }

        match super::hfa_value_packing::HfaValuePacking::create(declared, &parts, &evidence) {
            Some(packed) => Some(packed),
            None => self.try_input(operation, input_index, Some(declared)),
        }
    }

    /// HFA 形参只在 `CallTargetBinding.ArgumentInputIndices` 里记下第一个
    /// SIMD 寄存器。其余分量与首寄存器连续，按元素个数向后读，收成一次构造。
    /// 三个分量都是占位时不要发明 `new T(0,0,0)`：后面的 HFA 返回值接回还要把
    /// 这个槽当占位替换。
    /// (本方法注释在 C# 里挂在 TryArgument 头上，此处按 Rust 排序收在 TryArgument 之后。)
    /// 判断该浮点输入是否来自前一条尚未解析出返回类型的调用（如原生 HFA 叶子或虚/接口/委托间接调用）的结果寄存器。
    /// 已知返回标量/void 的托管调用或已知非浮点聚合运行时 helper 的被破坏寄存器不在此列。
    pub(crate) fn is_pending_unresolved_call_lane(
        &mut self,
        input_id: SsaValueId,
        expression: &SemanticExpression,
    ) -> bool {
        let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind else {
            return false;
        };
        if super::late_hfa_return_element_folding::LateHfaReturnElementFolding::producer(reason)
            .is_some()
        {
            return true;
        }

        let mut killer: Option<SsaOperation> = None;
        if let Some(facts) = crate::analysis::origins::origin_scope::OriginScope::current()
            && let Some((origin_call, _)) =
                super::call_result_register_binding::CallResultRegisterBinding::result_register(
                    &facts, expression,
                )
        {
            killer = Some(origin_call);
        } else if let Some(killed) = self.killed_by(input_id)
            && killed.opcode == MachineOpcode::Call
        {
            killer = Some(killed);
        }

        let Some(killer) = killer else {
            return false;
        };
        if self.resolved_call(&killer)
            .is_some_and(|fact| fact.can_rewrite())
        {
            return false;
        }
        if let Some((helper, _)) = self.try_resolve_helper(&killer)
            && helper.operation != RuntimeOperation::FloatAggregateMultiply
        {
            return false;
        }
        true
    }

    /// BCL 的 `System.Span<T>` / `System.ReadOnlySpan<T>`：（托管指针, 长度）两格，运行时定义的布局。
    pub(crate) fn is_span_like(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && matches!(ty.name.as_ref(), "Span`1" | "ReadOnlySpan`1")
    }

    /// 9–16 字节的非 HFA 实参占连续两个通用寄存器。映射只记下第一个，
    /// 第二个里的字段（Vector3Int 的 z）会丢成 `FromPointer`。
    /// 两个寄存器都在，就按字段偏移拆成 `new T(...)`。2020–6000 都这样传。
    fn try_pack_two_register_argument(
        &mut self,
        operation: &SsaOperation,
        input_index: i32,
        declared: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let layout = self
            .resolvers
            .abi
            .as_ref()
            .and_then(|abi| abi.try_classify_value_type_return(declared))?;
        if !super::semantic_resolvers::is_two_register_aggregate(Some(&layout)) {
            return None;
        }
        let fields = self.resolvers.fields_adapter()?;
        let low = self.try_input(operation, input_index, None)?;
        let high = self.try_input(operation, input_index + 1, None)?;
        let TypeConstraint::ManagedValue {
            ty: declared_type, ..
        } = declared
        else {
            return None;
        };
        let declared_type = declared_type.clone();

        // 低格已经是一整颗 T（约定 x0 = V 记整颗 V），高格又正好是它的第 1 格：就是 V。高格改过时不是：
        // CurrencyConverter.RecalculateValues 的 `node = d[c]; node.Amount += n; d[c] = node` 只改了 x1 的低 32 位，
        // 以前照样交出整颗 V，写成 `d[c] = d[c]`（静默错码）。
        if let TypeConstraint::ManagedValue { ty: already, .. } = &low.ty
            && TypeKey::same_definition(already, &declared_type)
            && (input_index as usize) < operation.inputs.len()
            && ((input_index + 1) as usize) < operation.inputs.len()
            && self.is_second_lane_of(
                &low,
                &high,
                operation.inputs[input_index as usize],
                operation.inputs[(input_index + 1) as usize],
                &declared_type,
                i64::from(layout.size),
                &*fields,
            )
        {
            return Some(low);
        }

        let packed =
            super::integer_aggregate_argument_packing::IntegerAggregateArgumentPacking::try_pack(
                declared,
                layout.size,
                &low,
                &high,
                &*fields,
                None,
                &operation.evidence,
            );
        let high_is_unknown = ((input_index + 1) as usize) < operation.inputs.len()
            && matches!(
                self.value(self.ssa_origin(operation.inputs[(input_index + 1) as usize]))
                    .kind,
                SemanticExpressionKind::Unknown { .. }
            );
        let words_of_one = (input_index as usize) < operation.inputs.len()
            && ((input_index + 1) as usize) < operation.inputs.len()
            && self.are_words_of_one_value(
                operation.inputs[input_index as usize],
                operation.inputs[(input_index + 1) as usize],
                i64::from(layout.size),
                0,
            );
        // 高格的源头还是未绑定的 live-in（目标晚解出的调用之后读到的 x1）：值说不清，按字段拆它没有意义，
        // 拆进 `new T?(…)` 之后 LateSecondReturnLaneFolding 也认不回「那次调用返回值的第 1 格」。两格都留着，同下面拼不成的退路。
        // 两格是同一颗值的两个字（同一处内存相邻的两个字、同一条 `ldp` 的两路、汇合的每条来路上各自成对）时也留着：那颗值此刻还没定型，
        // 按字段拆就丢了「两格是同一颗」这件事，之后每个字段各自溯源，高格的字段经拆箱 / 帧格的另一种写法读回来，
        // 拼成 `new Guid(v._a, v._b, v._c, ((Guid)o)._d, …)`（访问不到的私有字段，认不回 v；Newtonsoft 十处拆箱的 Guid）。
        // 留成 lane 链，语义层定型之后整颗认回（RegisterValueConstructionFolding.WholeOfLanes），认不回再按位拆。
        // Nullable 本来就拆不成按字段的构造（`ldp x2, x3, [sp]` 读回帧上的 `long?`：VoodooTuneManager.HandleConfigResponseSuccess；
        // 一路成对读、另一路都清零的 `c ? default : o.price`：AdnTokenHelper.GetUserPurchases）。
        if high_is_unknown || words_of_one || packed.is_none() {
            if crate::cached_env!("IL2CPP_TRACE_TWOREG") == Some("1") {
                eprintln!(
                    "[tworeg] {}::{}\t{}\t{}/{}\t{}/{}",
                    self.source.method.declaring_type,
                    self.source.method.name,
                    declared_type,
                    Self::type_constraint_kind_name(&low.ty),
                    Self::type_constraint_kind_name(&high.ty),
                    Self::type_constraint_kind_name(&low.ty),
                    Self::type_constraint_kind_name(&high.ty),
                );
            }
            // 这里拼不成按字段构造（浮点字段的位在通用寄存器里、嵌套结构体、两格还没定型……）：两格都留着（同两寄存器返回值的写法），
            // 语义层末尾按位拆回字段（RegisterValueConstructionFolding），Span / ReadOnlySpan 在结构化之后认成 `new Span<T>(arr)`。
            // 以前只留首格：第二个寄存器里的字段静默丢掉（`new AreaWithDistance { area, distance }` 成了 `(AreaWithDistance)(object)area`）。
            let default_value = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
                ty: declared.clone(),
                evidence: operation.evidence.clone(),
            });
            let with_low = RegisterLanes::insert_lane(&default_value, 0, &low, &operation.evidence);
            return Some(RegisterLanes::insert_lane(
                &with_low,
                1,
                &high,
                &operation.evidence,
            ));
        }
        packed
    }

    /// 两格是从内存里同一颗值读出来的：同一次 16 字节成对读（`ldp`）的两路，或同基址上相邻的两次读。
    /// `size` 是那颗值的体积：第二个字只有尾巴有意义，读满尾巴的窄读也算（见 `is_second_word_in_memory`）。
    fn is_one_memory_value(&mut self, low: SsaValueId, high: SsaValueId, size: i64) -> bool {
        let low_origin = self.ssa_origin(low);
        let high_origin = self.ssa_origin(high);
        let pair_matches = self.definition(low_origin).cloned().is_some_and(|pair| {
            pair.opcode == MachineOpcode::Load
                && pair.outputs.len() == 2
                && attribute(&pair, "pair") == Some("true")
                && self.try_attribute_int(&pair, "size")
                    == Some(2 * super::register_lanes::LANE_BYTES)
                && pair.outputs[0] == low_origin
                && pair.outputs[1] == high_origin
        });
        pair_matches || self.is_second_word_in_memory(low_origin, high_origin, size)
    }

    /// 高格正好是低格那颗两寄存器值 V 的第 1 格（低格按约定记整颗 V）：
    /// - `load.register_lane(V, 1)`，V 可以是低格本身，也可以是低格在 SSA 上拷过来的源头（接调用结果的局部 vs 调用）；
    /// - V 偏移 8 的字段，第二格里有意义的字节只有这一个字段（`ReadOnlySpan` 的 `_length`，后面是填充）；
    /// - 产生 V 的那次调用之后的 x1（见 `is_second_return_lane_of`）；
    /// - 与读出 V 的那次读同基址、偏移多 8 的读，两次读之间没有写内存（见 `is_second_word_in_memory`）。
    /// 高格是算出来的（`Amount += n` 改了 x1 的低 32 位）时不是。
    fn is_second_lane_of(
        &mut self,
        low: &SemanticExpression,
        high: &SemanticExpression,
        low_id: SsaValueId,
        high_id: SsaValueId,
        ty: &TypeKey,
        size: i64,
        fields: &dyn IInstanceFieldLookup,
    ) -> bool {
        let low_source = self.value(self.ssa_origin(low_id));
        fn same_value(
            candidate: &SemanticExpression,
            low: &SemanticExpression,
            low_source: &SemanticExpression,
        ) -> bool {
            super::semantic_definitions::SemanticDefinitions::structurally_equal(
                &Arc::new(candidate.clone()),
                &Arc::new(low.clone()),
            ) || super::semantic_definitions::SemanticDefinitions::structurally_equal(
                &Arc::new(candidate.clone()),
                &Arc::new(low_source.clone()),
            )
        }
        if let Some((high_source, high_lane)) = RegisterLanes::try_load_lane(high) {
            return high_lane == 1 && same_value(&high_source, low, &low_source);
        }
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &high.kind
            && same_value(receiver, low, &low_source)
            && let Some(layout) = fields.value_type_instance_fields(ty, None)
            && !layout.is_empty()
        {
            let tail_fields: Vec<_> = layout
                .iter()
                .filter(|field| field.offset >= super::register_lanes::LANE_BYTES)
                .collect();
            if tail_fields.len() == 1 {
                let only = tail_fields[0];
                return only.offset == super::register_lanes::LANE_BYTES
                    && only.key.name.as_ref() == key.name.as_ref();
            }
        }
        self.are_words_of_one_value(low_id, high_id, size, 0)
    }

    /// 两格在 SSA 上是同一颗两寄存器值的第 0、1 个字：同一处内存相邻的两次读、同一条成对读的两路、同一次两寄存器返回的 x0 / x1。
    /// 两格都是同一块上的 φ 时，每条来路上各自成对即可（`switch` 的每个 case 各读一颗 ObscuredInt，汇合后一起交给 `op_Implicit`：
    /// g3 AnalyticManager.GetBalance，不认就成了 `insert(insert(default, 0, 汇合的低格), 1, 汇合的高格)`）。
    fn are_words_of_one_value(
        &mut self,
        low_id: SsaValueId,
        high_id: SsaValueId,
        size: i64,
        depth: i32,
    ) -> bool {
        let low = self.ssa_origin(low_id);
        let high = self.ssa_origin(high_id);
        // 高格可以隔着只留尾巴的拷贝（`ldr w8, [x19, #off + 8]; bfxil x2, x8, #0, #32`：读回字段的后 4 个字节再放进实参寄存器的低位）。
        let (tail, keeps_tail) = self.tail_origin(high_id, size);
        if self.is_one_memory_value(low_id, high_id, size)
            || (keeps_tail && self.is_one_memory_value(low, tail, size))
            || self.is_second_return_lane_of(low_id, high_id, size)
        {
            return true;
        }

        // 汇合的一条来路上两格都清零：那条路交出的是 default（`c ? 读出来的那颗 : default` 的清零臂）。只在来路上认——
        // 调用点直接摆两个 0 的照旧按格拼。
        fn cleared(session: &SemanticLoweringSession<'_>, word: SsaValueId) -> bool {
            session
                .source
                .values
                .get(&word)
                .is_some_and(|described| described.constant == Some(0))
        }
        if depth > 0 && cleared(self, low) && cleared(self, high) {
            return true;
        }

        if depth >= 4 {
            return false;
        }
        let (Some(low_phi), Some(high_phi)) = (
            self.definition(low),
            self.definition(high),
        ) else {
            return false;
        };
        if low_phi.opcode != MachineOpcode::Phi
            || high_phi.opcode != MachineOpcode::Phi
            || low_phi.phi_inputs.len() < 2
            || low_phi.phi_inputs.len() != high_phi.phi_inputs.len()
        {
            return false;
        }
        // NOTE(port): C# 用引用相等（`block.Operations.Contains(lowPhi)`）判同一块；
        // 定义下标缓存给出两颗值定义操作的块序，块序相同即同一块。
        let same_block = match (
            self.definition_block_position(low),
            self.definition_block_position(high),
        ) {
            (Some(low_block), Some(high_block)) => low_block == high_block,
            _ => false,
        };
        if !same_block {
            return false;
        }
        low_phi.phi_inputs.iter().all(|input| {
            high_phi
                .phi_inputs
                .iter()
                .find(|other| other.predecessor == input.predecessor)
                .is_some_and(|paired| {
                    self.are_words_of_one_value(input.value, paired.value, size, depth + 1)
                })
        })
    }

    /// 两格是从内存里同一处读出来的头两个 8 字节：同一基址上位移差 8 的两次 8 字节读
    /// （NativeAds.Hide 读 `this+0x54` / `this+0x5c` 两格传 `Guid`）。两次读要在同一块里、读的是同一个内存版本
    /// （中间没有写内存也没有调用），带下标寄存器和回写的读不算。`ldp` 的两路降层时按 lane 拆（首路不定成整颗），走不到这里。
    fn is_second_word_in_memory(&mut self, low: SsaValueId, high: SsaValueId, size: i64) -> bool {
        let (Some(low_load), Some(high_load)) = (
            self.definition(low),
            self.definition(high),
        ) else {
            return false;
        };
        if low_load.opcode != MachineOpcode::Load
            || high_load.opcode != MachineOpcode::Load
            || low_load.memory_input.is_none()
            || high_load.memory_input != low_load.memory_input
        {
            return false;
        }

        // 第二个字里有意义的只有值的尾巴：12 字节的值（ObscuredBool）后一格用 `ldr w1` 只读 4 个字节，读满尾巴就够。
        fn plain_word(load: &SsaOperation, needed: i64) -> Option<i32> {
            if load.outputs.len() != 1 {
                return None;
            }
            if load
                .attributes
                .as_ref()
                .is_some_and(|attrs| attrs.contains_key("indexInput"))
            {
                return None;
            }
            if load
                .attributes
                .as_ref()
                .is_some_and(|attrs| attrs.contains_key("writeback-offset"))
            {
                return None;
            }
            let bytes = SemanticLoweringSession::try_attribute_int_static(load, "size")?;
            if bytes > super::register_lanes::LANE_BYTES || i64::from(bytes) < needed {
                return None;
            }
            SemanticLoweringSession::try_attribute_int_static(load, "displacement")
        }
        fn base(load: &SsaOperation) -> Option<SsaValueId> {
            let index = SemanticLoweringSession::try_attribute_int_static(load, "addressInput")?;
            if index >= 0 && (index as usize) < load.inputs.len() {
                Some(load.inputs[index as usize])
            } else {
                None
            }
        }

        let (Some(low_displacement), Some(high_displacement)) = (
            plain_word(low_load, i64::from(super::register_lanes::LANE_BYTES)),
            plain_word(
                high_load,
                (size - i64::from(super::register_lanes::LANE_BYTES))
                    .clamp(1, i64::from(super::register_lanes::LANE_BYTES)),
            ),
        ) else {
            return false;
        };
        let Some(low_base) = base(low_load) else {
            return false;
        };
        if base(high_load) != Some(low_base) {
            return false;
        }
        if high_displacement != low_displacement + super::register_lanes::LANE_BYTES {
            return false;
        }
        // NOTE(port): C# 用引用相等（`ReferenceEquals(operation, lowLoad)`）判同一块；
        // 定义下标缓存给出两颗值定义操作的块序，块序相同即同一块。
        match (
            self.definition_block_position(low),
            self.definition_block_position(high),
        ) {
            (Some(low_block), Some(high_block)) => low_block == high_block,
            _ => false,
        }
    }

    /// 沿 SSA 上的整颗拷贝（`Copy`）找到值的源头。
    fn ssa_origin(&self, mut value: SsaValueId) -> SsaValueId {
        for _depth in 0..8 {
            let Some(definition) = self.definition(value) else {
                break;
            };
            if definition.opcode != MachineOpcode::Copy || definition.inputs.len() != 1 {
                break;
            }
            value = definition.inputs[0];
        }
        value
    }

    /// 高格是不是低格那颗两寄存器值的第 1 格：低格是一次两寄存器返回调用的 x0（可以隔着拷贝），高格隔着拷贝正是那次调用之后的 x1。
    /// 拷贝里有只搬低 32 位的（`mov w24, w1`，高 32 位清零）时，这颗值偏移 8 之后有意义的字节不能超过 4（sanandreas AreaIndexes 12 字节，
    /// 第二格只有一个 4 字节字段）。
    fn is_second_return_lane_of(&mut self, low: SsaValueId, high: SsaValueId, size: i64) -> bool {
        let low_origin = self.ssa_origin(low);
        let (high_origin, keeps_meaningful) = self.tail_origin(high, size);
        keeps_meaningful
            && !self.defined_values.contains(&high_origin)
            && self.source.values.get(&high_origin).is_some_and(|second| {
                second.variable.as_ref() == "x1" || second.variable.as_ref() == "w1"
            })
            && self.killed_by(high_origin).is_some_and(|producer| {
                self.returns_in_two_general_registers(Some(&producer))
                    && !producer.outputs.is_empty()
                    && producer.outputs[0] == low_origin
            })
    }

    /// 沿「保住值尾巴」的拷贝找高格的源头：整颗拷贝、截宽 / 零扩展、掩码、把源的低位放进旧寄存器的 `bfxil` / `bfi`。
    /// 第二个字里有意义的只有值的尾巴（体积减 8 个字节）；链上哪一步丢了其中的位，`keeps_meaningful` 就是 false。
    fn tail_origin(&self, mut value: SsaValueId, size: i64) -> (SsaValueId, bool) {
        // 第二格里有意义的低位数；拷贝链上每一次截宽（W 寄存器、AND 掩码）都得把它们全留着。
        let meaningful: i32 =
            ((size - i64::from(super::register_lanes::LANE_BYTES)) * 8).clamp(0, 64) as i32;
        let mut keeps_meaningful = true;
        fn mask_of(session: &SemanticLoweringSession<'_>, constant: SsaValueId) -> Option<u64> {
            session
                .source
                .values
                .get(&constant)
                .and_then(|described| described.constant)
        }
        fn clears_tail(
            session: &SemanticLoweringSession<'_>,
            masked: SsaValueId,
            meaningful: i32,
        ) -> bool {
            if meaningful <= 0 || meaningful >= 64 {
                return false;
            }
            let Some(definition) = session.definition(masked) else {
                return false;
            };
            if definition.opcode != MachineOpcode::And || definition.inputs.len() != 2 {
                return false;
            }
            let mask = mask_of(session, definition.inputs[1])
                .or_else(|| mask_of(session, definition.inputs[0]));
            mask.is_some_and(|mask| mask & ((1u64 << meaningful) - 1) == 0)
        }

        for _depth in 0..8 {
            if let Some(described) = self.source.values.get(&value)
                && described.width > 0
                && described.width < 64
                && described.width < meaningful
            {
                keeps_meaningful = false;
            }
            let Some(definition) = self.definition(value).cloned() else {
                break;
            };
            match definition.opcode {
                MachineOpcode::Copy if definition.inputs.len() == 1 => {
                    value = definition.inputs[0];
                    continue;
                }
                // 截宽 / 零扩展：输出的宽度在上面已经按有意义的位查过。
                MachineOpcode::ZeroExtend | MachineOpcode::Truncate
                    if definition.inputs.len() == 1 =>
                {
                    value = definition.inputs[0];
                    continue;
                }
                // `mov w24, w1` 降成 `x24 = x1 & 0xFFFFFFFF`：掩码盖住全部有意义的位就只是一次截宽拷贝。
                MachineOpcode::And if definition.inputs.len() == 2 => {
                    let left = definition.inputs[0];
                    let right = definition.inputs[1];
                    let mask = mask_of(self, right).or_else(|| mask_of(self, left));
                    let Some(mask) = mask else {
                        break;
                    };
                    let expected: u64 = if meaningful >= 64 {
                        u64::MAX
                    } else if meaningful <= 0 {
                        0
                    } else {
                        (1u64 << meaningful) - 1
                    };
                    let expected = if meaningful == 64 { u64::MAX } else { expected };
                    if mask & expected != expected {
                        keeps_meaningful = false;
                    }
                    value = if mask_of(self, right).is_some() {
                        left
                    } else {
                        right
                    };
                    continue;
                }
                // `bfxil x20, x1, #0, #32`（`bfi` 同）：把源的低 width 位放进目的的低位，目的的高位留着寄存器里的旧值。
                // 有意义的位都在这 width 位里时，它就是源的一次截宽拷贝（12 字节的 ArtifactItem 第二格只有 count 那 4 个字节）。
                MachineOpcode::Opaque if definition.inputs.len() == 4 => {
                    let mnemonic = attribute(&definition, "mnemonic");
                    let inserted = definition.inputs[1];
                    let lsb = definition.inputs[2];
                    let width_id = definition.inputs[3];
                    if !matches!(mnemonic, Some("bfxil" | "bfi")) || mask_of(self, lsb) != Some(0) {
                        break;
                    }
                    let Some(bits) = mask_of(self, width_id) else {
                        break;
                    };
                    if bits < u64::try_from(meaningful.max(0)).unwrap_or(0) {
                        keeps_meaningful = false;
                    }
                    value = inserted;
                    continue;
                }
                // `and x9, x21, #0xffffffff00000000; orr x21, x8, x9`：一边先掩掉了全部有意义的低位（只留寄存器旧值的高半），尾巴全来自另一边。
                MachineOpcode::Or if definition.inputs.len() == 2 => {
                    let left = definition.inputs[0];
                    let right = definition.inputs[1];
                    if clears_tail(self, right, meaningful) {
                        value = left;
                        continue;
                    }
                    if clears_tail(self, left, meaningful) {
                        value = right;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        (value, keeps_meaningful)
    }

    // NOTE(port): `TryInput` 已由 Expressions 尾部的统一实现提供（pub(crate))，
    // 本文件不再重复定义；调用点签名一致（Option<&TypeConstraint> 形参）。
}

fn field_parts(field: &SemanticExpression) -> (bool, Option<SemanticExpression>) {
    match &field.kind {
        SemanticExpressionKind::Field {
            is_static,
            receiver,
            ..
        } => (*is_static, receiver.as_ref().map(|item| (**item).clone())),
        _ => (false, None),
    }
}

fn field_key_of(field: &SemanticExpression) -> Option<&FieldKey> {
    match &field.kind {
        SemanticExpressionKind::Field { key, .. } => Some(key),
        _ => None,
    }
}

fn field_receiver(field: &SemanticExpression) -> Option<SemanticExpression> {
    match &field.kind {
        SemanticExpressionKind::Field { receiver, .. } => {
            receiver.as_ref().map(|item| (**item).clone())
        }
        _ => None,
    }
}

fn field_expr(
    key: &FieldKey,
    receiver: Option<SemanticExpression>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: key.clone(),
            receiver: receiver.map(Arc::new),
            is_static,
        },
        ty,
        evidence: evidence.clone(),
    }
}

fn call_expr(
    method: Option<MethodKey>,
    display_name: Arc<str>,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Arc<[SemanticExpression]>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch: khymics_core::ir::CallDispatch::Direct,
            parameter_types: Arc::from(Vec::new()),
            structure_return: None,
            inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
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
        evidence,
    }
}

fn field_key_name(field: &SemanticExpression) -> &str {
    match &field.kind {
        SemanticExpressionKind::Field { key, .. } => key.name.as_ref(),
        _ => "",
    }
}

fn attribute_int_of(operation: &SsaOperation, key: &str) -> Option<i32> {
    attribute(operation, key).and_then(|text| text.trim().parse::<i32>().ok())
}

fn const_int_bits(value: &ConstValue) -> Option<i64> {
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::U64(v) => Some(*v as i64),
        _ => None,
    }
}

/// NOTE(port): Expressions partial 的 `ScalarFloatDestinationWidth`尚未落地，
/// 此处按 C# 同名逻辑的最小面实现（s/h 视图目的寄存器宽 32/16），供
/// `UpperZeroAtEveryDefinition` 使用；Expressions partial 落地时删除本地版。
fn scalar_float_destination_width(operation: &SsaOperation) -> Option<i32> {
    let mnemonic = attribute(operation, "mnemonic")?;
    if mnemonic.len() <= 1
        || matches!(
            mnemonic,
            "fmov" | "fcmp" | "fcmpe" | "fccmp" | "fccmpe" | "fcsel"
        )
    {
        return None;
    }
    if !(mnemonic.starts_with('f') || matches!(mnemonic, "scvtf" | "ucvtf")) {
        return None;
    }
    if mnemonic.starts_with("fcm") || mnemonic.starts_with("fac") || mnemonic.starts_with("fjcvt") {
        return None;
    }
    if mnemonic.len() > 5
        && mnemonic.starts_with("fcvt")
        && matches!(mnemonic.as_bytes()[4], b'z' | b'a' | b'm' | b'n' | b'p')
    {
        return None;
    }
    let text = attribute(operation, "operand-text")?;
    let first = text.split(',').next()?.trim();
    let bytes = first.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    match bytes[0] {
        b's' if bytes[1..].iter().all(|b| b.is_ascii_digit()) => Some(32),
        b'h' if bytes[1..].iter().all(|b| b.is_ascii_digit()) => Some(16),
        _ => None,
    }
}
