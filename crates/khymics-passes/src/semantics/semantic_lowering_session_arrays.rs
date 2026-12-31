//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.Arrays.cs` (3469 lines).
//!
//! il2cpp 数组访问的惯用式还原：`Il2CppArray` 布局是运行时硬事实（klass@0、monitor@8、
//! bounds@16、max_length@24、元素区@32），于是 `ldr w9, [x8, #24]` 是 `array.Length`，
//! `ldr x0, [x8, xi, lsl #3]` 是 `array[i - 4]`（下标带 32/元素宽 的头部偏置）。
//! 不认这两条，一个 `for` 循环里的每次元素访问都会留下两条 `load.unknown`。
//! 前提是基址确实带数组类型，类型不确定时一律不猜。
//!
//! NOTE(port):
//! - `definition(id)`: C# 本 partial 拥有（惰性缓存表、TryAdd 首胜）。本方法签名须保持
//!   `Option<&'a SsaOperation>`（Coalescing/Resolution/LaneBroadcast/NestedFields 的
//!   调用点都按引用形态写就），自有克隆表无法给出该生命周期引用，故核心不设
//!   `definitions` 缓存字段，此处按 C# 建表顺序（块序、操作序、首个定义胜）现扫
//!   返回引用，语义与缓存版一致，仅少缓存加速。
//! - 本文件按约定签名调用、由兄弟 partial / 核心提供的方法（本文件不定义）：
//!   `value(id) -> Arc<SemanticExpression>`、`output_type(op) -> TypeConstraint`、
//!   `access_size(op) -> i32`（Resolution C# partial 所有）、
//!   `try_lower_shifted_register(op) -> Option<Arc<…>>`（Expressions）、
//!   `allocated_object_type(op) -> Option<TypeConstraint>`（Resolution）、
//!   `instance_return_type(op, &CallTargetBinding) -> Option<TypeConstraint>`（Resolution）、
//!   `is_frame_address(&SemanticExpression) -> bool`（Resolution）、
//!   `leaf_at` / `leaf_at_start`（NestedFields，已落地 pub(crate)）、
//!   `address_inputs_readable_at` / `address_chain_readable_at`（Coalescing，已落地 pub(crate)）、
//!   `simd_element`（Expressions，见 `try_dimension_store` 内 NOTE）。
//! - 本地镜像（唯一命名，理由同 NestedFields/LaneBroadcast 先例）：
//!   `arrays_try_input`（C# `TryInput`，Resolution 所有；Arrays 调用点 refine 恒为 null）、
//!   `arrays_return_register`（C# `ReturnRegister`，Resolution 所有）、
//!   `arrays_apply_index_extend`（C# `ApplyIndexExtend`，Expressions 所有）、
//!   `arrays_byte_size`（C# `ByteSize`，Resolution 所有；其 Rust 版为模块私有不可达）。
//!   核心/对应 partial 落地同名助手后可切换。
//! - `_resolvers.Fields as IInstanceFieldLookup` 下转型经
//!   `resolvers.fields_adapter()`（核心 `instance_fields` 槽）取；C# 不带 context 的
//!   调用（`IsValueType(x)`、`UnboxedInstanceSize(x)` 等）一律传 `None` context。
//! - SeedLoads 中 `adapters.InstallValueTypeHints(_source, _inferred)`
//!   （C# 对 `Fields as FactDbSemanticAdapters` 的向下转型）经核心
//!   `resolvers.value_type_hints` 槽的 `install` 等价承担。
//! - 结构体 `this` 的 `ManagedByRef` 方向取 `ByRefDirection::Ref`（Rust 变体必填字段；
//!   C# 记录无此参数，construct 侧未区分）。

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, ConstValue, MachineOpcode, ManagedArrayType, SemanticExpression,
    SemanticExpressionKind, SemanticStatement, SemanticStatementKind, Signedness, SsaOperation,
    SsaValueId, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::array_addressing::ArrayAddressing;
use super::hfa_value_packing::HfaValuePacking;
use super::semantic_constants::SemanticConstants;
use super::semantic_dump;
use super::semantic_lowering_session::SemanticLoweringSession;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::wide_access_evidence::WideAccessEvidence;
use crate::analysis::type_constraint_propagation::TypeConstraintPropagationPass;

/// 按「接收者已经有类型」一轮一轮问字段的上限：一条 `a.b.c.d` 链每轮往前走一跳以上，到没有进展就停。
const LOAD_SEED_ROUNDS: i32 = 16;

/// 元素字段量不出宽度时按一个槽算（与 `ManagedArrayType.VectorOffset` 同属 64 位布局）。
const ELEMENT_SLOT_BYTES: i64 = 8;

/// `System` 命名空间下没有字段可访问的元素类型名（`IsPrimitiveElement`）。
const ELEMENT_PRIMITIVES: [&str; 16] = [
    "Boolean", "Byte", "SByte", "Char", "Int16", "UInt16", "Int32", "UInt32", "Int64", "UInt64",
    "Single", "Double", "IntPtr", "UIntPtr", "Object", "String",
];

fn int32_ty(evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 32,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn int64_ty(evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 64,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn field_expr(
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        },
        ty,
        evidence: evidence.clone(),
    })
}

fn binary_expr(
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

fn const_i64_expr(
    value: i64,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::I64(value),
            written_to_register: false,
        },
        ty,
        evidence: evidence.clone(),
    })
}

fn const_i32_expr(
    value: i32,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::I32(value),
            written_to_register: false,
        },
        ty,
        evidence: evidence.clone(),
    })
}

fn array_element_expr(
    array: Arc<SemanticExpression>,
    index: Arc<SemanticExpression>,
    element_ty: TypeConstraint,
    evidence: &EvidenceSet,
    column: Option<Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::ArrayElement {
            array,
            index,
            second: column,
            extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
        },
        ty: element_ty,
        evidence: evidence.clone(),
    })
}

fn assign_statement(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

/// `&Arc<SemanticExpression>` 取自有值（`Arc::clone` 会赢过值克隆，故走显式路径）。
fn expr_value(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    SemanticExpression::clone(&**expression)
}

pub(crate) static C_LOWER_DEFINITION: crate::prof::Counter = crate::prof::Counter::new("lower.definition");

impl<'a> SemanticLoweringSession<'a> {
    /// 一次读每一路的字节数（`ldp` 是 size 的一半）比标量字段（整数、浮点、枚举、引用、指针）的存储宽度大。
    /// 值类型字段不在此列：按字段整颗读、读宽于值本身的拷贝另有折叠认。
    fn is_wider_than_scalar_field(operation: &SsaOperation, field_type: &TypeConstraint) -> bool {
        let Some(size) = Self::try_attribute_int_static(operation, "size") else {
            return false;
        };
        if size <= 0 {
            return false;
        }
        let lane = if operation
            .attributes
            .as_ref()
            .is_some_and(|attrs| attrs.contains_key("pair"))
        {
            size / 2
        } else {
            size
        };
        let storage: Option<i32> = match field_type {
            TypeConstraint::Integer { width, .. } => Some(((*width + 7) / 8).max(1)),
            TypeConstraint::Float { width, .. } => Some((*width / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } => Some(((*width + 7) / 8).max(1)),
                _ => None,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => Some(8),
            _ => None,
        };
        storage.is_some_and(|bytes| lane > bytes)
    }

    /// 不超过 4 字节的读落在值类型字段的起点（`ldr s0, [x8, #currentPosition]`）：读出来的是起点上恰好那么宽的标量
    /// （`currentPosition.x`），不是整颗值类型；按字段类型定成 Vector3，这个局部的每次比较 / 运算都会被写成 `(int)vector3`。
    /// 起点上没有恰好那么宽的叶子时不定型。8 字节的读起点上恰好有一个 8 字节的叶子（引用 / long / double）时读的也是它
    /// （g4 ConfMgr.ParseJson：`ldr x8, [this, #h5Config]` 读的是 H5Config 首字段 Urls 那个 List 引用，定成整颗 H5Config 之后
    /// 内联 List.Clear / Add 的 `_size`、`_version` 都按 H5Config 的字段解，成了 `urls2.RvCanCloseTime = …`，错码）；
    /// 起点上的叶子不是 8 字节（HFA 的 x、y 按一个 d 寄存器读）时惯例上就是那颗值类型，照旧。
    fn narrow_read_type(
        &self,
        operation: &SsaOperation,
        field_type: &TypeConstraint,
    ) -> Option<TypeConstraint> {
        let TypeConstraint::ManagedValue { ty: value_type, .. } = field_type else {
            return Some(field_type.clone());
        };
        let Some(size) = Self::try_attribute_int_static(operation, "size") else {
            return Some(field_type.clone());
        };
        if size <= 0 || size > 8 {
            return Some(field_type.clone());
        }
        let Some(lookup) = self.resolvers.fields_adapter() else {
            return Some(field_type.clone());
        };
        let Some(whole) = lookup.unboxed_instance_size(value_type, None) else {
            return Some(field_type.clone());
        };

        // `ldp s0, s1`（pair=true、每路 4 字节 32 位标量浮点）读出的是 HFA 的第 0 / 第 1 条标量通道；
        // Outputs[0] 装的是单条 32 位 float（如 .x），不是整颗 8 字节 Vector2。
        // 把它种成 val Vector2 会顺着 fcsel / phi 污染标量通道，导致调用打包把 s1（.y）整路丢掉。
        if operation
            .attributes
            .as_ref()
            .is_some_and(|attrs| attrs.contains_key("pair"))
        {
            let lane_size = size / 2;
            if lane_size == 4
                && whole > 4
                && !operation.outputs.is_empty()
                && self
                    .source
                    .values
                    .get(&operation.outputs[0])
                    .is_some_and(|first_out| first_out.width == 32)
            {
                let pair_probe = field_expr(
                    FieldKey::new(value_type.clone(), ""),
                    None,
                    true,
                    field_type.clone(),
                    &EvidenceSet::empty(),
                );
                return self
                    .leaf_at_start(&pair_probe, 4)
                    .map(|leaf| leaf.ty.clone());
            }
            return Some(field_type.clone());
        }

        if whole <= size {
            return Some(field_type.clone());
        }

        let probe = field_expr(
            FieldKey::new(value_type.clone(), ""),
            None,
            true,
            field_type.clone(),
            &EvidenceSet::empty(),
        );
        if size == 8 {
            Some(
                self.leaf_at_start(&probe, size)
                    .map(|leaf| leaf.ty.clone())
                    .unwrap_or_else(|| field_type.clone()),
            )
        } else {
            self.leaf_at_start(&probe, size).map(|leaf| leaf.ty.clone())
        }
    }

    /// 把"读字段"这一处已知的托管类型顺着拷贝与 φ 铺开。
    ///
    /// SSA 的类型只到寄存器宽度，托管类型的唯一来源是元数据绑定（字段类型、调用签名），
    /// 而绑定发生在 lowering 里、逐条进行；于是 `arr = this._items` 拿到了
    /// `Transform[]`，循环头部 φ 汇合出来的那个值却仍是 64 位整数，数组惯用式在真正
    /// 用它的地方就认不出来了。这里先把字段读的类型播散到不动点，再开始 lowering。
    ///
    /// 只沿"更具体"的方向走，且 φ 的各条边必须给出同一个类型；有分歧就不定型，宁可留下
    /// 未建模的读，也不冒充一个类型。
    pub(crate) fn infer_managed_types(&mut self) {
        let operations: Vec<&SsaOperation> = self
            .source
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .collect();

        // 一到冲突就永久作废：同一个 SSA 值从两条边收到不同托管类型时，谁都不比谁更硬，
        // 继续让它定型只会把一条错误的类型顺着 φ 链撒满整个方法。
        let mut conflicts: IndexSet<SsaValueId> = IndexSet::new();

        // IL2CPP_TRACE_SEEDS=1：每颗种子（哪颗 SSA 值、什么类型）。
        let trace_seeds = crate::cached_env!("IL2CPP_TRACE_SEEDS") == Some("1");

        // 入口寄存器承载的 this / 形参类型是签名里的硬事实，和字段读的类型一样硬。以前这里
        // 只有"字段读 + 调用返回"两个种子，于是任何一处 `ldr x8, [this, #off]` 之后
        // `ldr x9, [x8, #off2]`（字段读链）的宿主类型都得靠 ReceiverDeclaringType 那套
        // 单跳拷贝链回溯，φ 汇合过、寄存器搬过一次就断——而实测字段解析失败里 3/4 的
        // 接收者正是"某次字段读的结果"。把签名当种子播出去，链才接得上。
        // 签名种子（this / 形参）可整体关掉做 A/B。
        if Self::signature_seeds_enabled() {
            if !self.method_model.is_static
                && let Some(receiver_value) = self.method_model.receiver_value
            {
                let receiver_type = self.receiver_constraint();
                self.seed_inferred(&mut conflicts, trace_seeds, receiver_value, receiver_type);
            }

            let parameters_snapshot: Vec<_> =
                self.method_model.parameters.iter().cloned().collect();
            for parameter in &parameters_snapshot {
                // 多寄存器的形参是 struct/HFA 摊在几个寄存器上的分量，逐个标成整颗值类型会
                // 把 lane 当成对象；只给"单寄存器"的形参定型。单寄存器里既可能是指针语义
                // （类实例引用、ref/out、大结构体按指针传递），也可能是一颗**小值类型**
                // （枚举、8 字节以内的结构体）——后者同样要播：不播它，后面读它的字段 /
                // 分量 / 整颗拷贝全都因为"宿主类型未知"落成 invoke（实测宽访存失败点
                // 全是 `owner=?Integer`）。
                if parameter.component_values.len() != 1
                    || !matches!(
                        parameter.ty,
                        TypeConstraint::ManagedReference { .. }
                            | TypeConstraint::ManagedByRef { .. }
                            | TypeConstraint::ManagedValue { .. }
                            | TypeConstraint::Enum { .. }
                    )
                {
                    continue;
                }
                let component = parameter.component_values[0];
                let ty = parameter.ty.clone();
                self.seed_inferred(&mut conflicts, trace_seeds, component, Some(ty));
            }
        }

        // 读内存的种子放到后面按接收者定型的先后问（见 seed_loads）：字段解析器看得见会话推出来的类型时答案才是闭合的。
        for operation in operations.iter() {
            if operation.opcode == MachineOpcode::Load {
                continue;
            }

            // 调用的返回类型同样是硬事实。`arr = s.ToCharArray()` 的结果不定型，后面那条
            // `ldr w9, [arr, #24]` 就认不出是 `arr.Length`——判据要求基址带数组类型。
            //
            // **值类型返回也要播**：`Vector3 v = transform.position` 这种属性调用在产物里
            // 就是"返回值寄存器（HFA 时 v0）+ 按 lane 取分量"。结果值没有托管类型时，
            // 后面每一条 `.x/.y/.z`（或结构体字段读/整颗拷贝）都因为"聚合体类型未知"
            // 而留在 `load.compound_part` / `load.unknown` 里——Unity 项目里属性返回
            // Vector2/3/4、Color、Rect 的地方遍地都是。ABI 分类由 ReturnRegister 决定，
            // 与脚本、类型名、Unity 版本无关。
            //
            // 共享泛型实现的声明返回是 T 代换成 object 的那一份（GetComponentsInChildren<object> 返回 object[]）；
            // 隐藏 MethodInfo 说明的实例返回才是这次调用的类型，与调用结点上的类型同一来源（InstanceReturnType）。
            if matches!(
                operation.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall
            ) && let Some(fact) = self.resolved_call(operation)
                && fact.can_rewrite()
            {
                let target = &fact.value;
                let return_type = self
                    .instance_return_type(operation, target)
                    .or_else(|| target.return_type.clone());
                if let Some(return_type @ TypeConstraint::ManagedReference { ty: Some(_), .. }) =
                    &return_type
                    && let Some(result) = self.result_value(operation, return_type)
                {
                    self.seed_inferred(
                        &mut conflicts,
                        trace_seeds,
                        result,
                        Some(return_type.clone()),
                    );
                    continue;
                }
            }

            // 分配：Object::New(klass) 返回 klass 的一个实例。clang 把几处分配的同一段构造尾巴合并时，
            // 汇合的那颗值只能从这里得到类型，尾巴里的字段写才解得出来。
            if let Some(allocated) = self.allocated_object_type(operation)
                && let Some(instance) = self.result_value(operation, &allocated)
            {
                self.seed_inferred(&mut conflicts, trace_seeds, instance, Some(allocated));
            }
        }

        let infer_trace = crate::cached_env!("IL2CPP_TRACE_PHASES") == Some("1");
        let infer_clock = std::time::Instant::now();
        let readers = Self::transfer_readers(self.source, &operations);
        if infer_trace {
            eprintln!(
                "[infer] readers {}ms",
                infer_clock.elapsed().as_millis()
            );
        }
        let loads_clock = std::time::Instant::now();
        self.seed_loads(&operations, &readers, &mut conflicts, trace_seeds);
        if infer_trace {
            eprintln!("[infer] seed_loads {}ms", loads_clock.elapsed().as_millis());
        }
        if self.inferred.is_empty() {
            return;
        }

        let prop_clock = std::time::Instant::now();
        self.propagate_inferred(&readers, &mut conflicts);
        if infer_trace {
            eprintln!("[infer] propagate {}ms", prop_clock.elapsed().as_millis());
        }

        // 栈槽上的类型传递要等第一轮铺完（存进槽的值得先有类型）再补一轮，
        // 补到东西就再铺一次：`str x8,[sp,#k]` 之后 `ldr x9,[sp,#k]` 才有类型。
        let slot_clock = std::time::Instant::now();
        if self.seed_stack_slot_reloads(&operations, &mut conflicts, trace_seeds) {
            self.propagate_inferred(&readers, &mut conflicts);
        }
        if infer_trace {
            eprintln!("[infer] slots {}ms", slot_clock.elapsed().as_millis());
        }
    }

    /// C# `Seed` 本地函数（`InferManagedTypes` 内）：null / Unknown 直接跳过；
    /// 已定型且不同则整颗作废（Remove + 进 conflicts）；trace 时先打种子再判冲突。
    fn seed_inferred(
        &mut self,
        conflicts: &mut IndexSet<SsaValueId>,
        trace_seeds: bool,
        id: SsaValueId,
        ty: Option<TypeConstraint>,
    ) {
        let Some(ty) = ty else {
            return;
        };
        if ty.is_unknown() || conflicts.contains(&id) {
            return;
        }
        if trace_seeds {
            let variable = self
                .source
                .values
                .get(&id)
                .map(|value| value.variable.to_string())
                .unwrap_or_else(|| "?".to_string());
            eprintln!(
                "[seed] {}#{} {}",
                variable,
                id.0,
                semantic_dump::type_name(&ty)
            );
        }
        if let Some(existing) = self.inferred.get(&id).cloned() {
            if !TypeConstraintShape::same(Some(&existing), Some(&ty)) {
                self.inferred.shift_remove(&id);
                conflicts.insert(id);
            }
            return;
        }
        self.inferred.insert(id, ty);
    }

    /// 读内存的种子：字段读按字段类型，经 ref / out 形参的读按被指类型。
    ///
    /// 字段解析器是逐条查询的，接收者是什么类型它只看得见会话已经推出来的那些
    /// （`FactDbSemanticAdapters.InstallValueTypeHints`）。以前这些读和调用返回、分配在同一遍里问，那时提示还没装上：
    /// `world.Resize(n).Items` 的接收者是调用结果 `ExposedList<float>`，解析器看不见这个闭合类型，只能自己从调用的声明
    /// 返回类型反推出泛型定义，字段类型给的是定义上的 `T[]`；降层再问同一条读时提示装上了，答案是 `float[]`——同一次读，
    /// 局部按种子定成 `T[]`、值是 `float[]`。那颗 T 在这个方法里没有意义：元素读成了「T 的引用」，`stp s0, s1` 按 4 字节
    /// 存进帧的 float 读回来时说不出它多宽（spine PathConstraint.ComputeWorldPositions 的 `load.compound_part(item, 0)`）。
    ///
    /// 所以先把不靠解析器的种子（签名、调用返回、分配）铺开，再按接收者已经有类型的先后一轮一轮问：每轮先把类型沿拷贝 / φ 铺一遍、
    /// 作废解析器按旧提示记下的答案，再问这一轮接收者有了类型的那些读。没有进展时，接收者始终没有类型的读照旧问一遍
    /// （解析器自己沿字段链 / 调用结果反推，与以前相同）。
    fn seed_loads(
        &mut self,
        operations: &[&SsaOperation],
        readers: &IndexMap<SsaValueId, Vec<&SsaOperation>>,
        conflicts: &mut IndexSet<SsaValueId>,
        trace_seeds: bool,
    ) {
        let mut pending: Vec<&SsaOperation> = operations
            .iter()
            .copied()
            .filter(|operation| {
                operation.opcode == MachineOpcode::Load && !operation.outputs.is_empty()
            })
            .collect();
        if pending.is_empty() {
            return;
        }

        let mut propagated: IndexSet<SsaValueId> = IndexSet::new();
        for _round in 0..LOAD_SEED_ROUNDS {
            if pending.is_empty() || self.inferred.is_empty() {
                break;
            }
            let fresh: Vec<SsaValueId> = self
                .inferred
                .keys()
                .copied()
                .filter(|id| !propagated.contains(id))
                .collect();
            if !fresh.is_empty() {
                propagated.extend(fresh.iter().copied());
                self.propagate_from(readers, conflicts, fresh);
            }
            let ready: HashSet<usize> = pending
                .iter()
                .enumerate()
                .filter(|(_, operation)| self.load_seed_address_typed(operation))
                .map(|(index, _)| index)
                .collect();
            if ready.is_empty() {
                break;
            }

            if let Some(adapter) = &self.resolvers.value_type_hints {
                let adapter = adapter.clone();
                adapter.install(self.source, &self.inferred);
            }
            let before = self.inferred.len();
            for (index, operation) in pending.iter().enumerate() {
                if ready.contains(&index) {
                    self.ask_load_seed(operation, conflicts, trace_seeds);
                }
            }

            // 这一轮问过的（问的时候才有了类型的留到下一轮：它们的接收者是这一轮刚定的）。
            pending = pending
                .into_iter()
                .enumerate()
                .filter(|(index, _)| !ready.contains(index))
                .map(|(_, operation)| operation)
                .collect();
            if self.inferred.len() == before {
                break;
            }
        }

        if let Some(adapter) = &self.resolvers.value_type_hints {
            let adapter = adapter.clone();
            adapter.install(self.source, &self.inferred);
        }
        for operation in pending.iter() {
            self.ask_load_seed(operation, conflicts, trace_seeds);
        }
    }

    /// C# `Ask` 本地函数（`SeedLoads` 内）：字段读按字段类型（比字段宽的读不按字段定型），
    /// 否则按 ref/out 被指类型。
    fn ask_load_seed(
        &mut self,
        operation: &SsaOperation,
        conflicts: &mut IndexSet<SsaValueId>,
        trace_seeds: bool,
    ) {
        if let Some(fact) = self.resolved_field(operation)
            && fact.can_rewrite()
            && let Some(field_type) = &fact.value.field_type
            && !field_type.is_unknown()
        {
            // 读进来的这一路比字段宽（`ldp q0, q1, [entry]` 的第一路是 16 字节，偏移 0 上的 int 只是它的前 4 字节）：
            // 这一路是整段字节，不是那个字段，按字段定型会把同一路里后面的字段丢掉。
            if !Self::is_wider_than_scalar_field(operation, field_type) {
                let narrowed = self.narrow_read_type(operation, field_type);
                self.seed_inferred(conflicts, trace_seeds, operation.outputs[0], narrowed);
            }
            return;
        }

        // ref/out 形参在机器码里是一枚指针：`ldr x8, [x0]` 读出来的是**被指的那个值**。
        // 被指类型是引用类型（T[]、类、字符串）时结果就是那枚托管引用——这是 ABI 事实，
        // 2020–6000 一致。不铺这一跳，`ref int[] triangles` 里的 `triangles.Length`
        // （`ldr x8,[x0]` 接 `ldr w9,[x8,#24]`）在 lowering 阶段永远看不到数组类型，
        // 数组长度 / 元素寻址 / 字段链 / 字符串长度这些规则**全都**因为"基址没有托管
        // 类型"而对不上——它们要的判据就是基址带类型。判据只看被指类型，与脚本、类型
        // 名、指令形状都无关。
        if operation.outputs.len() == 1
            && let Some(referent) = self.dereferenced_managed_type(operation)
        {
            self.seed_inferred(conflicts, trace_seeds, operation.outputs[0], Some(referent));
        }
    }

    /// C# `AddressTyped` 本地函数（`SeedLoads` 内）：地址输入是否已在推断表中。
    fn load_seed_address_typed(&self, operation: &SsaOperation) -> bool {
        let index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        index >= 0
            && (index as usize) < operation.inputs.len()
            && self
                .inferred
                .contains_key(&operation.inputs[index as usize])
    }

    /// 栈槽上的类型传递：`str x8, [sp, #k]`（值有托管类型）之后 `ldr x9, [sp, #k]`
    /// 读到的还是那个类型。
    ///
    /// il2cpp 的 C++ 后端很爱把"某个引用"在帧里转一圈（寄存器不够用、跨分支、或者
    /// 参数/返回值要落栈），转完那一跳之后 SSA 上就只剩一枚 64 位整数——后面所有
    /// 字段 / 数组 / 字符串规则都因为"基址没有托管类型"而对不上，表现就是一个个 invoke。
    ///
    /// 判据只有两条：**同一个栈槽**（基寄存器 + 位移），**同槽各次存入的类型一致**；
    /// 不一致就不铺（宁可留着未建模的读，也不能冒充一个类型）。与脚本、类型名、
    /// Unity 版本都无关。
    fn seed_stack_slot_reloads(
        &mut self,
        operations: &[&SsaOperation],
        conflicts: &mut IndexSet<SsaValueId>,
        trace_seeds: bool,
    ) -> bool {
        let traced = crate::cached_env!("IL2CPP_TRACE_SLOTSEED") == Some("1");
        let mut stored: IndexMap<(String, i64), Option<TypeConstraint>> = IndexMap::new();
        let mut stores = 0;
        for operation in operations.iter() {
            if operation.opcode != MachineOpcode::Store {
                continue;
            }
            let Some(key) = Self::stack_slot_key(operation) else {
                continue;
            };
            let Some(value) = self.value_input(operation) else {
                continue;
            };
            let Some(ty) = self.managed_type_of(value) else {
                continue;
            };

            stores += 1;
            if let Some(existing) = stored.get(&key) {
                // 同一槽出现两种托管类型：这一槽作废，谁都不铺。
                let agrees = existing
                    .as_ref()
                    .is_some_and(|current| TypeConstraintShape::same(Some(current), Some(&ty)));
                if !agrees {
                    stored.insert(key, None);
                }
                continue;
            }
            stored.insert(key, Some(ty));
        }

        if stored.is_empty() {
            return false;
        }

        let mut seeded = false;
        let mut candidates = 0;
        for operation in operations.iter() {
            if operation.opcode != MachineOpcode::Load || operation.outputs.len() != 1 {
                continue;
            }
            let Some(key) = Self::stack_slot_key(operation) else {
                continue;
            };
            let Some(Some(slot_type)) = stored.get(&key) else {
                continue;
            };
            // 槽里是值类型时，读宽说了算：8 字节读 16 字节的 UniTask.Awaiter 读的是起点上的叶子（source），不是整颗 awaiter。
            let Some(ty) = self.narrow_read_type(operation, slot_type) else {
                continue;
            };
            if !self.fits_slot_access(&ty, operation) {
                continue;
            }

            candidates += 1;
            let before = self.inferred.len();
            self.seed_inferred(conflicts, trace_seeds, operation.outputs[0], Some(ty));
            seeded |= self.inferred.len() > before;
        }

        if traced {
            eprintln!(
                "[slotseed] 有类型存储={} 槽={} 命中重载={} 已铺={}",
                stores,
                stored.len(),
                candidates,
                seeded
            );
        }

        seeded
    }

    /// 引用只以指针宽度存取。同一个帧槽常被几个变量轮流用（MeshUtility.MakeDoublesided 的 `sp+0x38` 先 `str x26` 溢出一个
    /// Color[]，后来 `str w8` 放一个 int、`ldr w10` 读回）：窄读不接收槽上的引用类型——以前 4 字节的重读定成
    /// `ref Color[]`，紧接着的整数加法就降成了指针加，写出 `(Color[])(vertices.Length + num16)`。访问宽度不详时照旧。
    /// 标量同理，只给同宽的重读：N 字节的读只读出 N 字节，别的宽度的标量类型说不了它。AdDisplayConditions 的 `sp+8` 先装 8 字节的
    /// `float?`、后来 `str s0` 放一颗装箱用的 float，`ldr x8` 读回那颗 `float?` 时定成了 f32，紧接着整颗写回
    /// （`str x8, [sp, #0x18]`）就被当成只写了首字段 hasValue，value 那半丢了。
    fn fits_slot_access(&self, ty: &TypeConstraint, operation: &SsaOperation) -> bool {
        if matches!(
            ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
        ) {
            matches!(self.access_size(operation), 0 | 8)
        } else {
            let bytes = Self::arrays_byte_size(ty);
            if bytes == 0 {
                return true;
            }
            let size = self.access_size(operation);
            size == 0 || size == bytes
        }
    }

    /// 栈访问的槽身份：基寄存器 + 位移。写回（pre-index）寻址的位移字段就是槽偏移。
    /// 只认帧基（`sp`/`x29`/`fp`）——别的寄存器是普通对象/数组访问。
    fn stack_slot_key(operation: &SsaOperation) -> Option<(String, i64)> {
        let register = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("base-register"))?;
        if !matches!(&**register, "sp" | "wsp" | "x29" | "fp" | "x30" | "lr") {
            return None;
        }
        let offset = Self::try_attribute_int_static(operation, "displacement")?;
        Some((register.to_string(), offset as i64))
    }

    /// 某个 SSA 值现在已知的托管类型：推断表优先，其次 SSA 事实（只认引用）。
    pub(crate) fn managed_type_of(&self, id: SsaValueId) -> Option<TypeConstraint> {
        if let Some(inferred) = self.inferred.get(&id)
            && !inferred.is_unknown()
        {
            return Some(inferred.clone());
        }
        match self.source.values.get(&id) {
            Some(value)
                if matches!(
                    &value.ty,
                    TypeConstraint::ManagedReference { ty: Some(_), .. }
                ) =>
            {
                Some(value.ty.clone())
            }
            _ => None,
        }
    }

    /// 存进这个槽的值（`valueInput` 指哪个输入）。
    pub(crate) fn value_input(&self, operation: &SsaOperation) -> Option<SsaValueId> {
        let index = Self::try_attribute_int_static(operation, "valueInput").unwrap_or(-1);
        if index >= 0 && (index as usize) < operation.inputs.len() {
            Some(operation.inputs[index as usize])
        } else {
            None
        }
    }

    /// 签名种子（this / 形参）的 A/B 开关：`IL2CPP_NO_SIGNATURE_SEEDS=1` 关掉。
    fn signature_seeds_enabled() -> bool {
        crate::cached_env!("IL2CPP_NO_SIGNATURE_SEEDS") != Some("1")
    }

    /// `ldr` 打在 `ref/out` 槽上时，被指类型就是这次读出来的托管类型。
    /// 槽的类型先取 `_inferred`（签名种子已经铺进来的），再退到 SSA 自带类型。
    ///
    /// 只有**能证明是引用类型**的被指类型才铺：数组按名字后缀判（`T[]`），
    /// `string`/`object` 是已知引用类型，其余类/接口按元数据判
    /// （`IsValueType` 明确为假才算）。值类型被指类型不在这里铺——那一路由
    /// `CSharpView` 的按值视图负责，铺错会把结构体当对象去对实例字段。
    fn dereferenced_managed_type(&self, operation: &SsaOperation) -> Option<TypeConstraint> {
        let index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        if index < 0 || (index as usize) >= operation.inputs.len() {
            return None;
        }
        let address = operation.inputs[index as usize];
        let address_type = match self.inferred.get(&address) {
            Some(inferred) => inferred.clone(),
            None => self.source.values.get(&address)?.ty.clone(),
        };
        let TypeConstraint::ManagedByRef {
            ty: Some(referent),
            evidence,
            ..
        } = &address_type
        else {
            return None;
        };
        if !self.is_proven_reference_type(referent) {
            return None;
        }
        Some(TypeConstraint::ManagedReference {
            ty: Some(referent.clone()),
            evidence: evidence.clone(),
        })
    }

    /// 引用类型的三条判据：数组名（`T[]` 后缀）、`string`/`object`、
    /// 以及元数据上明确不是值类型的类/接口。判不出来的（`null`）一律不算——
    /// 宁可留着未建模的读，也不能把结构体当对象去对字段。
    fn is_proven_reference_type(&self, key: &TypeKey) -> bool {
        ManagedArrayType::is_array_key(key)
            || key.full_name() == "System.String"
            || key.full_name() == "System.Object"
            || self.resolvers.fields_adapter().is_some_and(|lookup| {
                lookup.is_value_type(key, Some(&self.source.method.declaring_type)) == Some(false)
            })
    }

    /// 方法的 `this`：SSA 里是 x0 的入口版本，类型就是本方法的声明类型。
    fn receiver_constraint(&self) -> Option<TypeConstraint> {
        let owner = &self.source.method.declaring_type;
        // **结构体方法**的 `this` 在 ABI 上是指针（byref），不是对象引用。
        // 播成 ManagedReference 会让后面每一次 `this + off` 的字段读按"对象"去解，
        // 读不出字段就把宿主类型退化成整型——实测宽访存失败点全是 `owner=?Integer`。
        // 判据只有"声明类型是不是值类型"（元数据事实），与脚本、Unity 版本无关。
        if self.is_value_type_owner(owner) {
            Some(TypeConstraint::ManagedByRef {
                ty: Some(owner.clone()),
                evidence: EvidenceSet::empty(),
                direction: ByRefDirection::Ref,
                erased_reference: false,
            })
        } else {
            Some(TypeConstraint::ManagedReference {
                ty: Some(owner.clone()),
                evidence: EvidenceSet::empty(),
            })
        }
    }

    /// 声明类型是不是值类型（结构体方法 / 枚举都算）。判不出来按"不是"处理。
    fn is_value_type_owner(&self, owner: &TypeKey) -> bool {
        self.resolvers.fields_adapter().is_some_and(|lookup| {
            lookup.is_value_type(owner, Some(&self.source.method.declaring_type)) == Some(true)
        })
    }

    /// 把已定型的值顺着"值到值"的纯搬移边播散到不动点：拷贝、φ 汇合、定值传送
    /// （`csel`）。各来源给出的类型必须一致，有分歧就不定型——宁可留下未建模的读，
    /// 也不冒充一个类型。没有已知类型的那几路被忽略（另一臂常常是零 / 空引用）。
    /// 值 → 读它的纯搬移操作。没有这张表只能每轮重扫全方法：上层方法动辄上万条操作，
    /// 这也是上一版把轮数硬限成 8 的原因。整方法只建一次，两轮铺型共用。
    fn transfer_readers<'b>(
        source: &khymics_core::ir::SsaMethod,
        operations: &[&'b SsaOperation],
    ) -> IndexMap<SsaValueId, Vec<&'b SsaOperation>> {
        let mut readers: IndexMap<SsaValueId, Vec<&'b SsaOperation>> = IndexMap::new();
        // 只被调用 / 返回推测性地当 x8 读的 φ 不铺：各臂里 x8 装的是不相干的值，一臂的类型铺到 φ 上，
        // 并进 φ 变量的另一臂的值也跟着成了这个类型（见 TypeConstraintPropagationPass.SpeculativeResultRegisterWebs）。
        let speculative = TypeConstraintPropagationPass::speculative_result_register_webs(source);
        for operation in operations.iter() {
            if operation.outputs.len() != 1
                || !Self::is_pure_transfer(operation)
                || speculative.contains(&operation.outputs[0])
            {
                continue;
            }
            for input in Self::transfer_inputs(operation) {
                readers.entry(input).or_default().push(*operation);
            }
        }
        readers
    }

    fn propagate_inferred(
        &mut self,
        readers: &IndexMap<SsaValueId, Vec<&SsaOperation>>,
        conflicts: &mut IndexSet<SsaValueId>,
    ) {
        // 两条边交替跑到都不动：帧槽的读拿到型之后还要再被纯搬移带走，而纯搬移新定的型
        // 又会定下某个槽里存的值。
        // 帧槽往返那条边已停用：它按【残留计数】量到"中性"（g1 212→212），但逐文件比对
        // 显示 export_fix 之后树里多了 16 个有差异的文件、+4 条残留。计数验收不足以证明
        // 中性——要用它必须先给出逐文件零差异的证据。相关方法留在下面待用。
        let seeds: Vec<SsaValueId> = self.inferred.keys().copied().collect();
        let _ = self.propagate_from(readers, conflicts, seeds);
    }

    /// 从给定的种子值出发把类型沿纯搬移边铺到不动点。`seed_loads` 每轮只喂上一轮
    /// 新定型的值：全量重铺在轮数多时是 O(轮数 × 方法大小)。
    fn propagate_from(
        &mut self,
        readers: &IndexMap<SsaValueId, Vec<&SsaOperation>>,
        conflicts: &mut IndexSet<SsaValueId>,
        seeds: Vec<SsaValueId>,
    ) -> bool {
        let mut changed = false;
        let mut worklist: VecDeque<SsaValueId> = seeds.into_iter().collect();
        let max_steps = (readers.len() as i32 * 16).max(4096);
        let mut steps = 0;
        loop {
            steps += 1;
            if steps > max_steps {
                break;
            }
            let Some(source) = worklist.pop_front() else {
                break;
            };
            let Some(users) = readers.get(&source) else {
                continue;
            };
            for operation in users.iter() {
                let output = operation.outputs[0];
                if conflicts.contains(&output) {
                    continue;
                }
                let Some(ty) = self.agreed_transfer_type(operation) else {
                    continue;
                };
                if let Some(existing) = self.inferred.get(&output).cloned() {
                    if !TypeConstraintShape::same(Some(&existing), Some(&ty)) {
                        // 严格泛化守卫（Generalizes(type, existing) && !Generalizes(existing, type)）：
                        // 防止仅 Assembly 字符串不同、互为子类的等价类（如不同程序集键下的 System.Object）在循环 Phi 上周期振荡死循环。
                        if self.generalizes(&ty, &existing) {
                            if !self.generalizes(&existing, &ty) {
                                self.inferred.insert(output, ty);
                                worklist.push_back(output);
                                changed = true;
                            }
                            continue;
                        }

                        // 后到的另一路给出了不相干的类型：整条作废，别让错误的类型继续往下撒。
                        self.inferred.shift_remove(&output);
                        conflicts.insert(output);
                    }
                    continue;
                }
                self.inferred.insert(output, ty);
                worklist.push_back(output);
                changed = true;
            }
        }
        changed
    }

    /// 帧槽往返：`str x8, [sp, #16]` … `ldr x9, [sp, #16]`。
    ///
    /// ARM64 产物里指针被溢出到帧上再读回来是常态（跨调用保活、寄存器不够用、临时换手），
    /// 不接这一段，"this / 形参 / 字段读"推出来的类型在第一次 spill 就断链——而实测里
    /// 字段解析失败的接收者绝大多数正是"某个读回来的值"。槽位键取（帧槽局部，常量位移）；
    /// 同一个槽被多处写过时，只有所有<b>已知</b>写值同型才认，有分歧就不定型。
    ///
    /// NOTE(port): C# 侧此边已停用（见 `propagate_inferred` 注释），保留逐行移植待用。
    #[allow(dead_code)]
    fn propagate_through_slots(
        &mut self,
        operations: &[SsaOperation],
        conflicts: &mut IndexSet<SsaValueId>,
    ) -> bool {
        let mut writes: Option<IndexMap<(String, i64), Vec<SsaValueId>>> = None;
        let mut reads: Option<IndexMap<(String, i64), Vec<SsaValueId>>> = None;
        for operation in operations.iter() {
            if !matches!(operation.opcode, MachineOpcode::Store | MachineOpcode::Load)
                || operation
                    .attributes
                    .as_ref()
                    .is_some_and(|attrs| attrs.contains_key("compound"))
                || operation
                    .attributes
                    .as_ref()
                    .is_some_and(|attrs| attrs.contains_key("writeback"))
            {
                continue;
            }
            let Some(slot) = self.try_frame_slot(operation) else {
                continue;
            };

            if operation.opcode == MachineOpcode::Store {
                let index = Self::try_attribute_int_static(operation, "valueInput").unwrap_or(0);
                if index < 0 || (index as usize) >= operation.inputs.len() {
                    continue;
                }
                let slot_writes = writes.get_or_insert_with(IndexMap::new);
                Self::append_slot(
                    slot_writes,
                    (slot.0.clone(), slot.1 as i64),
                    operation.inputs[index as usize],
                );
                continue;
            }

            if operation.outputs.len() == 1 {
                let slot_reads = reads.get_or_insert_with(IndexMap::new);
                Self::append_slot(
                    slot_reads,
                    (slot.0.clone(), slot.1 as i64),
                    operation.outputs[0],
                );
            }
        }

        let (Some(writes), Some(reads)) = (writes, reads) else {
            return false;
        };

        let mut changed = false;
        for (slot, slots) in reads.iter() {
            let Some(sources) = writes.get(slot) else {
                continue;
            };
            let mut common: Option<TypeConstraint> = None;
            for source in sources.iter() {
                let Some(ty) = self.inferred.get(source) else {
                    continue;
                };
                if common.is_none() {
                    common = Some(ty.clone());
                    continue;
                }
                let current = common.as_ref().unwrap();
                if !TypeConstraintShape::same(Some(current), Some(ty)) {
                    common = None;
                    break;
                }
            }
            let Some(common) = common else {
                continue;
            };
            for value in slots.iter() {
                if conflicts.contains(value) || self.inferred.contains_key(value) {
                    continue;
                }
                self.inferred.insert(*value, common.clone());
                changed = true;
            }
        }
        changed
    }

    fn append_slot(
        index: &mut IndexMap<(String, i64), Vec<SsaValueId>>,
        slot: (String, i64),
        value: SsaValueId,
    ) {
        index.entry(slot).or_default().push(value);
    }

    /// 访存的地址是不是"帧槽局部 + 常量位移"。地址常先算成局部再访存
    /// （`x8 = sp#7 + 16` 之后 `ldr x9, [x8]`），所以按拷贝与常量加减一路剥到底。
    fn try_frame_slot(&self, operation: &SsaOperation) -> Option<(String, i32)> {
        let index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        if index < 0 || (index as usize) >= operation.inputs.len() {
            return None;
        }
        let mut delta = Self::try_attribute_int_static(operation, "displacement").unwrap_or(0);
        let mut current = operation.inputs[index as usize];
        for _hops in 0..8 {
            let value = self.source.values.get(&current)?;
            if value.variable.starts_with("sp#") || value.variable.starts_with("wsp#") {
                return Some((value.variable.to_string(), delta));
            }
            let definition = self.definition(current)?;
            if definition.opcode == MachineOpcode::Copy && definition.inputs.len() == 1 {
                current = definition.inputs[0];
                continue;
            }
            if !matches!(
                definition.opcode,
                MachineOpcode::Add | MachineOpcode::Subtract
            ) || definition.inputs.len() != 2
            {
                return None;
            }
            let left = self.frame_constant(definition.inputs[0]);
            let right = self.frame_constant(definition.inputs[1]);
            if left.is_none() && right.is_none() {
                return None;
            }
            let magnitude = left.or(right).unwrap();
            delta += if definition.opcode == MachineOpcode::Add {
                magnitude
            } else {
                -magnitude
            };
            current = if left.is_none() {
                definition.inputs[0]
            } else {
                definition.inputs[1]
            };
        }
        None
    }

    /// 帧内的位移常量：只认小正数，避免把地址型的立即数当成偏移。
    fn frame_constant(&self, id: SsaValueId) -> Option<i32> {
        let value = self.source.values.get(&id)?;
        let bits = value.constant?;
        if bits <= 0x8000 {
            Some(bits as i32)
        } else {
            None
        }
    }

    fn is_pure_transfer(operation: &SsaOperation) -> bool {
        matches!(
            operation.opcode,
            MachineOpcode::Copy | MachineOpcode::Phi | MachineOpcode::Select
        )
    }

    fn transfer_inputs(operation: &SsaOperation) -> Vec<SsaValueId> {
        if operation.opcode == MachineOpcode::Select {
            // 第 0 个是条件，不承载被传送的值。
            return operation.inputs.iter().skip(1).copied().collect();
        }
        if operation.opcode == MachineOpcode::Phi {
            return operation
                .inputs
                .iter()
                .copied()
                .chain(operation.phi_inputs.iter().map(|input| input.value))
                .collect();
        }
        operation.inputs.iter().copied().collect()
    }

    /// 各来源一致时返回该类型；没有任何来源已知、或来源互相矛盾时返回 null。
    fn agreed_transfer_type(&self, operation: &SsaOperation) -> Option<TypeConstraint> {
        let mut common: Option<TypeConstraint> = None;
        let mut known = false;
        let mut narrow_load: Option<i32> = None;
        let mut has_offset_pointer = false;
        let skip = usize::from(operation.opcode == MachineOpcode::Select);
        let direct = operation.inputs.iter().skip(skip).copied();
        let phi_values = if operation.opcode == MachineOpcode::Phi {
            Some(operation.phi_inputs.iter().map(|input| input.value))
        } else {
            None
        };
        for input in direct.chain(phi_values.into_iter().flatten()) {
            let Some(ty) = self.inferred.get(&input) else {
                if let Some(width) = self.narrow_scalar_width(input) {
                    narrow_load = Some(narrow_load.map_or(width, |current| current.min(width)));
                }
                if self.is_offset_pointer_arithmetic(input, 0) {
                    has_offset_pointer = true;
                }
                continue;
            };
            if common.is_none() {
                common = Some(ty.clone());
                known = true;
                continue;
            }
            let current = common.as_ref().unwrap();
            if TypeConstraintShape::same(Some(current), Some(ty)) {
                continue;
            }
            // φ / csel 汇合两个不同的引用（各臂 new 出不同的子类、返回同一个变量）：汇合出来的值是它们在继承链上的最近公共
            // 基类；没有更近的就是 object。不能让先到的那一臂的类型代表整个变量。
            if matches!(operation.opcode, MachineOpcode::Phi | MachineOpcode::Select)
                && let Some(joined) = self.joined_reference(current, ty)
            {
                common = Some(joined);
                continue;
            }
            return None;
        }

        // ARM64 `fcsel sD/dD` 永远只产出单条标量浮点通道（写 s 会清高 96 位、写 d 会清高 64 位），
        // 绝不可能产出多通道 HFA（Vector2/3/4、Quaternion、Color）或比目的寄存器宽的值类型。
        if known
            && operation.opcode == MachineOpcode::Select
            && operation
                .attributes
                .as_ref()
                .and_then(|attrs| attrs.get("mnemonic"))
                .is_some_and(|text| &**text == "fcsel")
            && let Some(TypeConstraint::ManagedValue {
                ty: selected_type, ..
            }) = &common
        {
            let abi = self.resolvers.abi.as_deref();
            let homogeneous = HfaValuePacking::homogeneous_count(common.as_ref().unwrap(), abi) > 1;
            let narrower_register = operation.outputs.len() == 1
                && self
                    .source
                    .values
                    .get(&operation.outputs[0])
                    .is_some_and(|selected_out| {
                        selected_out.width > 0
                            && self.resolvers.fields_adapter().is_some_and(|lookup| {
                                lookup
                                    .unboxed_instance_size(selected_type, None)
                                    .is_some_and(|selected_size| {
                                        selected_out.width < selected_size * 8
                                    })
                            })
                    });
            if homogeneous || narrower_register {
                return None;
            }
        }

        // 没定型的那一路是一次不超过 4 字节的读（ldr s / ldr w / ldp s）或 32 位标量浮点运算（fdiv s / fadd s / fcsel s）：
        // 它装不下更大的值类型，汇合出的不是那个值类型。
        if known
            && let Some(narrow) = narrow_load
            && let Some(TypeConstraint::ManagedValue { ty: value_type, .. }) = &common
            && self.resolvers.fields_adapter().is_some_and(|lookup| {
                lookup
                    .unboxed_instance_size(value_type, None)
                    .is_some_and(|size| narrow < size)
            })
        {
            return None;
        }

        // 一路是整颗对象/结构体的引用或 byref，另一路是经加减/按位或算出非零偏移的内部指针（`csel(c, &v, &v + 4)`）：
        // 汇合出的指针可能落在字段内部，不能沿用外层对象/结构体开头的 ManagedByRef / ManagedReference。
        if known
            && has_offset_pointer
            && matches!(
                common,
                Some(TypeConstraint::ManagedByRef { .. } | TypeConstraint::ManagedReference { .. })
            )
        {
            return None;
        }

        if known { common } else { None }
    }

    fn is_offset_pointer_arithmetic(&self, value: SsaValueId, depth: i32) -> bool {
        if depth > 4 {
            return false;
        }
        let Some(definition) = self.definition(value) else {
            return false;
        };
        match definition.opcode {
            MachineOpcode::Add | MachineOpcode::Subtract | MachineOpcode::Or => true,
            MachineOpcode::Copy if definition.inputs.len() == 1 => {
                self.is_offset_pointer_arithmetic(definition.inputs[0], depth + 1)
            }
            MachineOpcode::Select => definition
                .inputs
                .iter()
                .skip(1)
                .any(|arm| self.is_offset_pointer_arithmetic(*arm, depth + 1)),
            _ => false,
        }
    }

    /// 这个值是不是单通道窄标量（不超过 4 字节的普通读 / ldp s 通道 / 32 位浮点算术与 fcsel）：如果是，返回字节宽。
    fn narrow_scalar_width(&self, value: SsaValueId) -> Option<i32> {
        let definition = self.definition(value)?;
        if definition.opcode == MachineOpcode::Load
            && let Some(size) = Self::try_attribute_int_static(definition, "size")
            && size > 0
        {
            if definition
                .attributes
                .as_ref()
                .is_some_and(|attrs| attrs.contains_key("pair"))
            {
                let lane = size / 2;
                return if (1..=4).contains(&lane) {
                    Some(lane)
                } else {
                    None
                };
            }
            if definition.outputs.len() == 1
                && !definition
                    .attributes
                    .as_ref()
                    .is_some_and(|attrs| attrs.contains_key("compound"))
                && size <= 4
            {
                return Some(size);
            }
        }

        if matches!(
            definition.opcode,
            MachineOpcode::FloatAdd
                | MachineOpcode::FloatSubtract
                | MachineOpcode::FloatNegate
                | MachineOpcode::FloatMultiply
                | MachineOpcode::FloatDivide
                | MachineOpcode::FloatConvert
        ) || (definition.opcode == MachineOpcode::Select
            && definition
                .attributes
                .as_ref()
                .and_then(|attrs| attrs.get("mnemonic"))
                .is_some_and(|text| &**text == "fcsel"))
        {
            if let Some(ssa_value) = self.source.values.get(&value)
                && (1..=32).contains(&ssa_value.width)
            {
                return Some((ssa_value.width / 8).max(1));
            }
        }

        None
    }

    /// 两个托管引用的最近公共超类型：一方可赋给另一方时就是另一方，否则取继承链上的最近公共基类，都没有就是 object
    /// （引用类型的格顶；它在后面的类型引擎里是弱类型，还能按用法细化）。不是两个引用时返回 null。
    fn joined_reference(
        &self,
        left: &TypeConstraint,
        right: &TypeConstraint,
    ) -> Option<TypeConstraint> {
        let TypeConstraint::ManagedReference {
            ty: Some(first), ..
        } = left
        else {
            return None;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(second), ..
        } = right
        else {
            return None;
        };
        let evidence = left.evidence().union(right.evidence());
        if let Some(lookup) = self.resolvers.fields_adapter() {
            let context = Some(&self.source.method.declaring_type);
            if lookup.is_assignable_to(first, second, context) == Some(true) {
                return Some(right.clone());
            }
            if lookup.is_assignable_to(second, first, context) == Some(true) {
                return Some(left.clone());
            }
            if !ManagedArrayType::is_array_key(first)
                && !ManagedArrayType::is_array_key(second)
                && let Some(common) =
                    lookup.common_supertype(&[first.clone(), second.clone()], context)
            {
                return Some(TypeConstraint::ManagedReference {
                    ty: Some(common),
                    evidence,
                });
            }
        }
        Some(TypeConstraint::ManagedReference {
            ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
            evidence,
        })
    }

    /// `general` 是 `specific` 沿继承链往上的类型（类引用）。
    fn generalizes(&self, general: &TypeConstraint, specific: &TypeConstraint) -> bool {
        let TypeConstraint::ManagedReference { ty: Some(wide), .. } = general else {
            return false;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(narrow), ..
        } = specific
        else {
            return false;
        };
        !ManagedArrayType::is_array_key(wide)
            && !ManagedArrayType::is_array_key(narrow)
            && self.resolvers.fields_adapter().is_some_and(|lookup| {
                lookup.is_assignable_to(narrow, wide, Some(&self.source.method.declaring_type))
                    == Some(true)
            })
    }

    /// 调用的众多输出里承载返回值的那一个：按 ABI 的返回寄存器认。
    fn result_value(
        &self,
        operation: &SsaOperation,
        return_type: &TypeConstraint,
    ) -> Option<SsaValueId> {
        let register = self.arrays_return_register(return_type);
        for output in operation.outputs.iter() {
            if let Some(value) = self.source.values.get(output)
                && &*value.variable == register.as_str()
            {
                return Some(*output);
            }
        }
        if operation.outputs.len() == 1 {
            Some(operation.outputs[0])
        } else {
            None
        }
    }

    /// C# `ReturnRegister`（Resolution partial 所有）的本地镜像，见文件头 NOTE：
    /// Float → v0；ManagedValue 非 Void 按 ABI 分类（HFA→v0、间接结构返回→x8、余者→x0）；余者→x0。
    fn arrays_return_register(&self, ty: &TypeConstraint) -> String {
        if khymics_frontend::disasm::call_abi::is_arm32() {
            return "x0".to_string();
        }
        if matches!(ty, TypeConstraint::Float { .. }) {
            return "v0".to_string();
        }
        if let TypeConstraint::ManagedValue { .. } = ty
            && !super::semantic_lowering_session::is_void_type(ty)
        {
            let classified = self
                .resolvers
                .abi
                .as_deref()
                .and_then(|abi| abi.try_classify_value_type_return(ty));
            if classified
                .as_ref()
                .is_some_and(|layout| layout.is_homogeneous_floating_aggregate())
            {
                return "v0".to_string();
            }
            if super::indirect_result_abi::is_indirect_structure_return(classified.as_ref()) {
                return "x8".to_string();
            }
            return "x0".to_string();
        }
        "x0".to_string()
    }

    pub(crate) fn try_lower_array_length(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        let displacement = Self::try_attribute_int_static(operation, "displacement")?;
        if displacement != ManagedArrayType::LENGTH_OFFSET {
            return None;
        }
        // 派生地址（`keys + num`，num 是从 32 起每轮 +28 的字节位移；或每轮前进的游标）沿用了数组类型，可它指向元素：
        // `ldr w9, [x8, #24]` 是那个 Keyframe 的 m_OutWeight，不是 max_length（DuplicateCurve）。
        if !operation.inputs.is_empty() {
            let length_base =
                Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
            if length_base >= 0
                && (length_base as usize) < operation.inputs.len()
                && self.is_derived_address_start(operation.inputs[length_base as usize])
            {
                return None;
            }
        }
        let receiver = self.receiver(operation)?;
        if !ManagedArrayType::is_array(&receiver.ty) {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(array), ..
        } = &receiver.ty
        else {
            return None;
        };
        Some(field_expr(
            FieldKey::new(array.clone(), "Length"),
            Some(receiver),
            false,
            int32_ty(&operation.evidence),
            &operation.evidence,
        ))
    }

    pub(crate) fn try_lower_array_element(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        if operation.opcode != MachineOpcode::Load || operation.inputs.len() != 2 {
            return None;
        }
        let shift = Self::shift_amount(operation)?;
        let array = self.value(operation.inputs[0]);
        if !ManagedArrayType::is_single_dimensional(&array.ty)
            || self.is_derived_address_start(operation.inputs[0])
        {
            return None;
        }
        let element = ManagedArrayType::try_element(&array.ty)?;
        let scale = 1 << shift;
        if ManagedArrayType::VECTOR_OFFSET % scale != 0 {
            return None;
        }

        // 值类型元素按值类型定型（和按地址的那几条路一样），不能留成 `ref Vector2`：HFA 拆 lane 认不出引用型的 d 寄存器值，
        // `fadd v0.2s` 的两路会把整颗元素当成一个 float（Dreamteck SVG.PathStart）。一步下标走一颗元素，体积得正好是步长；
        // 按分量步长寻址（Vector3[] 上 `lsl #2`）的是元素里的字段，交给按地址的路径。
        let lookup = self.resolvers.fields_adapter();
        let element = ArrayAddressing::refine_value_element(
            &element,
            lookup.as_deref(),
            Some(&self.source.method.declaring_type),
        );
        if let TypeConstraint::ManagedValue { ty: value_type, .. } = &element
            && let Some(lookup) = &lookup
            && let Some(element_size) =
                lookup.unboxed_instance_size(value_type, Some(&self.source.method.declaring_type))
            && element_size != scale
        {
            return None;
        }
        // 元素区的起点被编译器折进了下标寄存器：i 的真身是 index - 32/元素宽。
        let index = self.value(operation.inputs[1]);
        let index_ty = index.ty.clone();
        let adjusted = binary_expr(
            "-",
            index.clone(),
            const_i64_expr(
                (ManagedArrayType::VECTOR_OFFSET / scale) as i64,
                index_ty.clone(),
                &operation.evidence,
            ),
            index_ty,
            &operation.evidence,
        );
        Some(array_element_expr(
            array,
            adjusted,
            element,
            &operation.evidence,
            None,
        ))
    }

    /// 基址（顺着 φ）是从数组上算出来、还会变的内部指针（`x25 = arr + 40`、每轮 `x25 += 8`；`arr + x9`）：
    /// 类型虽随指针算术沿用了 T[]，却不是数组对象，`[x25, x29, lsl #3]` 不是 `x25[x29 - 4]`
    /// （ObjectBreak.SetupMeshBreaks 的内层 `cols[j]`）。留给 `TryLowerIndexedLoad` 按地址读，
    /// 之后由游标 / 归纳变量折叠按它的定义换算。
    ///
    /// 固定的常量位移不算（`p = arr + 32` 是首元素地址，DataTournaments 的 `str wzr, [p, k, lsl #2]`）：
    /// 照常落成 `p[k - 8]`，后面按 p 的定义剥成 `arr[k]`；但穿过 `Phi` 到达的常量位移（Roslyn `fixed (T* p = arr)` 的
    /// `Phi(0, arr + 32)`）不能按单定义剥回原数组，必须视为派生数据指针，交给 `AccessPathFolding` 的固定指针模型处理，
    /// 避免发出 `p[i - 32]` 的静默错码。会变的是经一步加减又绕回自己的 φ（循环游标），或带寄存器位移的加减。
    fn is_derived_address_start(&self, id: SsaValueId) -> bool {
        self.is_derived_address(id, &mut IndexSet::new(), 0, false, false)
    }

    fn is_derived_address(
        &self,
        id: SsaValueId,
        path: &mut IndexSet<i32>,
        depth: i32,
        stepped: bool,
        through_phi: bool,
    ) -> bool {
        if path.contains(&id.0) {
            // 顺着定义绕回了路径上的值：经过一步加减回到自己，是每轮前进的游标。
            return stepped;
        }
        if depth > 8 {
            return false;
        }
        let Some(definition) = self.definition(id) else {
            return false;
        };
        path.insert(id.0);
        let result = match definition.opcode {
            MachineOpcode::Add | MachineOpcode::Subtract => {
                if through_phi {
                    true
                } else {
                    match self.constant_step_base(definition) {
                        None => true,
                        Some(step_base) => {
                            self.is_derived_address(step_base, path, depth + 1, true, through_phi)
                        }
                    }
                }
            }
            MachineOpcode::Phi => {
                !definition.phi_inputs.is_empty()
                    && definition.phi_inputs.iter().any(|input| {
                        self.is_derived_address(input.value, path, depth + 1, stepped, true)
                    })
            }
            MachineOpcode::Copy if definition.inputs.len() == 1 => {
                self.is_derived_address(definition.inputs[0], path, depth + 1, stepped, through_phi)
            }
            _ => false,
        };
        path.shift_remove(&id.0);
        result
    }

    /// `base ± 常量` 的 base；位移是寄存器时为 null。
    fn constant_step_base(&self, definition: &SsaOperation) -> Option<SsaValueId> {
        if definition.inputs.len() != 2 {
            return None;
        }
        if self.is_constant_value(definition.inputs[1]) {
            Some(definition.inputs[0])
        } else if definition.opcode == MachineOpcode::Add
            && self.is_constant_value(definition.inputs[0])
        {
            Some(definition.inputs[1])
        } else {
            None
        }
    }

    fn is_constant_value(&self, id: SsaValueId) -> bool {
        self.source
            .values
            .get(&id)
            .is_some_and(|value| value.constant.is_some())
    }

    /// 另一种同样常见的形态：地址由单独一条带移位的加法算好，取值再用常量偏移。
    /// `add xt, arr, xi, lsl #3` 接 `ldr xd, [xt, #32]` 就是 `arr[i]`——
    /// 元素区起点这次留在偏移里，下标寄存器不带偏置。判据是三者自洽：移位量正是元素宽，
    /// 偏移减去 32 后能被元素宽整除。对不上就不是下标寻址。
    pub(crate) fn try_lower_array_element_via_address(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        let receiver_index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        if operation.opcode != MachineOpcode::Load
            || receiver_index < 0
            || (receiver_index as usize) >= operation.inputs.len()
        {
            return None;
        }
        let displacement = Self::try_attribute_int_static(operation, "displacement")?;
        if displacement < ManagedArrayType::VECTOR_OFFSET {
            return None;
        }
        let size = Self::try_attribute_int_static(operation, "size")?;
        if size <= 0 {
            return None;
        }
        let address = self
            .definition(operation.inputs[receiver_index as usize])?
            .clone();
        if address.opcode != MachineOpcode::Add || address.inputs.len() != 2 {
            return None;
        }
        let shift = Self::shift_amount(&address)?;
        if !self.address_inputs_readable_at(&address, operation) {
            return None;
        }

        if (1 << shift) != size
            || (displacement - ManagedArrayType::VECTOR_OFFSET) % size != 0
            || self.is_wider_value_element(&address, 1 << shift)
        {
            return self.try_value_element_field(
                operation,
                &address,
                1 << shift,
                displacement,
                size,
            );
        }

        let left = self.value(address.inputs[0]);
        let right = self.value(address.inputs[1]);
        let left_is_array = ManagedArrayType::is_single_dimensional(&left.ty);
        let right_is_array = ManagedArrayType::is_single_dimensional(&right.ty);
        let (array, array_is_left) = if left_is_array {
            (left.clone(), true)
        } else if right_is_array {
            (right.clone(), false)
        } else {
            return None;
        };
        if left_is_array && right_is_array {
            return None;
        }
        let element = ManagedArrayType::try_element(&array.ty)?;
        let index = if array_is_left { right } else { left };
        let offset = (displacement - ManagedArrayType::VECTOR_OFFSET) / size;
        let lookup = self.resolvers.fields_adapter();
        let element = ArrayAddressing::refine_value_element(
            &element,
            lookup.as_deref(),
            Some(&self.source.method.declaring_type),
        );
        let slot_index = if offset == 0 {
            index.clone()
        } else {
            let index_ty = index.ty.clone();
            binary_expr(
                "+",
                index.clone(),
                const_i64_expr(offset as i64, index_ty.clone(), &operation.evidence),
                index_ty,
                &operation.evidence,
            )
        };
        let slot = array_element_expr(
            array,
            slot_index,
            element.clone(),
            &operation.evidence,
            None,
        );
        // `struct S { T[] items; }[]`：8 字节读出来的是首字段那个引用，不是整颗值类型。
        if size == 8
            && let Some(lookup) = &lookup
            && let Some(key) = ManagedArrayType::key_of(&element)
            && let Some(leading) = ArrayAddressing::try_leading_reference_field(
                Some(&key),
                &slot,
                lookup.as_ref(),
                Some(&self.source.method.declaring_type),
                &operation.evidence,
            )
        {
            return Some(Arc::new(leading));
        }
        Some(slot)
    }

    /// `add x, arr, i, lsl #k` 之后按另一个宽度访问：值类型元素（体积正好是 2^k）里的一层字段，`items[i].name`。
    /// 位移减去元素区起点后，整除步长的是第几颗元素，余数是元素里的位移，字段按布局找（`LeafAt`）。
    /// 引用 / 标量元素的步长就是访问宽度，对不上的仍不认。
    /// 元素体积也可以是步长的 c 倍（Vector3[] 上按 float 步长寻址，TMP_TextSelector_B 的 `add x8, arr, x10, lsl #2`、x10 = k * 3）：
    /// 这时下标数的是步长，不是元素，得拆得成 `k * c`（`ElementIndexOfScaled`）才知道是第 k 颗。
    fn try_value_element_field(
        &self,
        operation: &SsaOperation,
        address: &SsaOperation,
        mut stride: i32,
        displacement: i32,
        size: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let left = self.value(address.inputs[0]);
        let right = self.value(address.inputs[1]);
        let left_is_array = ManagedArrayType::is_single_dimensional(&left.ty);
        let right_is_array = ManagedArrayType::is_single_dimensional(&right.ty);
        let (array, array_is_left) = if left_is_array {
            (left.clone(), true)
        } else if right_is_array {
            (right.clone(), false)
        } else {
            return None;
        };
        if left_is_array && right_is_array {
            return None;
        }
        let element = ManagedArrayType::try_element(&array.ty)?;
        let lookup = self.resolvers.fields_adapter()?;
        let refined = ArrayAddressing::refine_value_element(
            &element,
            Some(lookup.as_ref()),
            Some(&self.source.method.declaring_type),
        );
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &refined else {
            return None;
        };
        let value_type = value_type.clone();
        let value_element = refined.clone();
        let element_size = lookup.unboxed_instance_size(&value_type, None)?;
        if element_size <= 0 || element_size % stride != 0 {
            return None;
        }
        let index_id = if array_is_left {
            address.inputs[1]
        } else {
            address.inputs[0]
        };
        let index = self.element_index_of_scaled(index_id, element_size / stride, 0)?;

        stride = element_size;
        let remainder = displacement - ManagedArrayType::VECTOR_OFFSET;
        let nth = remainder / stride;
        let slot_index = if nth == 0 {
            index.clone()
        } else {
            let index_ty = index.ty.clone();
            binary_expr(
                "+",
                index.clone(),
                const_i64_expr(nth as i64, index_ty.clone(), &operation.evidence),
                index_ty,
                &operation.evidence,
            )
        };
        let slot = array_element_expr(array, slot_index, value_element, &operation.evidence, None);
        self.leaf_at(&slot, (remainder % stride) as i64, size)
    }

    /// 数组元素是比步长宽的值类型：访问宽度等于步长也不是整颗元素（Vector3[] 上的 `ldr s0, [x8, #40]`、x8 = arr + 4i 是某颗元素的 .z），
    /// 交给 `TryValueElementField` 按元素体积换算。
    fn is_wider_value_element(&self, address: &SsaOperation, stride: i32) -> bool {
        let left = self.value(address.inputs[0]);
        let right = self.value(address.inputs[1]);
        let array = if ManagedArrayType::is_single_dimensional(&left.ty) {
            left
        } else if ManagedArrayType::is_single_dimensional(&right.ty) {
            right
        } else {
            return false;
        };
        let Some(element) = ManagedArrayType::try_element(&array.ty) else {
            return false;
        };
        let Some(lookup) = self.resolvers.fields_adapter() else {
            return false;
        };
        let refined = ArrayAddressing::refine_value_element(
            &element,
            Some(lookup.as_ref()),
            Some(&self.source.method.declaring_type),
        );
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &refined else {
            return false;
        };
        lookup
            .unboxed_instance_size(value_type, Some(&self.source.method.declaring_type))
            .is_some_and(|element_size| element_size > stride)
    }

    /// 按步长计的下标换成第几颗元素：元素是步长的 `factor` 倍时下标得是 `k * factor`
    /// （`mul`、`k + (k << s)`、`k << s`，外面可以套一层符号 / 零扩展），返回 k；拆不开是 null。
    fn element_index_of_scaled(
        &self,
        index: SsaValueId,
        factor: i32,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if factor == 1 {
            return Some(self.value(index));
        }
        if depth > 4 {
            return None;
        }
        let definition = self.definition(index)?.clone();
        if definition.inputs.is_empty() {
            return None;
        }
        match definition.opcode {
            MachineOpcode::Multiply if definition.inputs.len() == 2 => {
                if self.constant_of(definition.inputs[1]) == Some(factor as u64) {
                    Some(self.value(definition.inputs[0]))
                } else if self.constant_of(definition.inputs[0]) == Some(factor as u64) {
                    Some(self.value(definition.inputs[1]))
                } else {
                    None
                }
            }
            MachineOpcode::Add
                if definition.inputs.len() == 2
                    && definition.inputs[0] == definition.inputs[1]
                    && Self::shift_amount(&definition)
                        .is_some_and(|shift| 1 + (1 << shift) == factor) =>
            {
                Some(self.value(definition.inputs[0]))
            }
            MachineOpcode::ShiftLeft
                if definition.inputs.len() == 2
                    && self
                        .constant_of(definition.inputs[1])
                        .is_some_and(|amount| amount < 31 && (1i64 << amount) == factor as i64) =>
            {
                Some(self.value(definition.inputs[0]))
            }
            MachineOpcode::SignExtend | MachineOpcode::ZeroExtend | MachineOpcode::Copy
                if definition.inputs.len() == 1 =>
            {
                self.element_index_of_scaled(definition.inputs[0], factor, depth + 1)
            }
            _ => None,
        }
    }

    pub(crate) fn constant_of(&self, id: SsaValueId) -> Option<u64> {
        self.source.values.get(&id).and_then(|value| value.constant)
    }

    /// `smaddl xt, wn, wm, arr` / `umaddl` / `madd` 再
    /// `ldr/ldp [xt, #32]`。libil2cpp 的
    /// `il2cpp_array_addr_with_size(arr, size, idx)` 就是
    /// `arr + kIl2CppSizeOfArray + size * idx`；元素宽不是 2 次幂
    /// （`Vector3` 12）或编译器选了 32×32→64 长乘时，发的是乘加而不是
    /// `add …, lsl #k`。2020–6000 都是这套，不随 metadata 版本变。
    ///
    /// 乘加在 lowering 里已经是 `arr + i * size`。一维就是 `arr[i]`。
    /// 多维必须再看见 `j + bounds[1].length * i`，才能写成 `arr[i, j]`；
    /// 只凭线性下标会写出编不过的 `T[,][i]`。
    pub(crate) fn try_lower_array_element_via_scaled_product(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        let receiver_index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        if operation.opcode != MachineOpcode::Load
            || receiver_index < 0
            || (receiver_index as usize) >= operation.inputs.len()
            || !self.address_chain_readable_at(
                operation.inputs[receiver_index as usize],
                operation,
                0,
            )
        {
            return None;
        }
        let address = self.reconstruct_scaled_address(operation.inputs[receiver_index as usize], 0);
        let displacement = Self::try_attribute_int_static(operation, "displacement").unwrap_or(0);
        let access_size = Self::try_attribute_int_static(operation, "size").unwrap_or(0);
        self.try_array_element_from_scaled_address(
            &address,
            displacement,
            access_size,
            &operation.evidence,
        )
    }

    /// 写侧与 `TryLowerArrayElementViaScaledProduct` 同规。
    /// 这次写的字节比值的类型宽：`ldr d0, [常量池]; str d0, [elem]` 一次写满 8 字节的 Vector2，值却标成 f32。
    /// 在这里收成 `arr[i] = v` 就丢了写宽，后面按 f32 读出来只剩首分量（TextCore DrawTextHighlight 的 `uvs2[i] = new Vector2(0f, 1f)`
    /// 成了 `uvs2[i] = 0f`，y 丢掉）。留成带写宽的 store，交给按字节拆 lane 的那几趟。与元素是不是值类型无关（降层时 Vector2[] 的元素还标成引用），
    /// 值的类型说明不了写下的全部字节就不在这里收。值比写宽是截断写（`strb w8` 写 byte 元素），照收。
    fn narrower_than_the_store(
        _element: &TypeConstraint,
        value: &SemanticExpression,
        access_size: i32,
    ) -> bool {
        if access_size <= 0 {
            return false;
        }
        match &value.ty {
            TypeConstraint::Float { width, .. } => *width < access_size * 8,
            TypeConstraint::Integer { width, .. } if *width > 1 => *width < access_size * 8,
            _ => false,
        }
    }

    pub(crate) fn try_lower_array_element_store_via_scaled_product(
        &self,
        operation: &SsaOperation,
    ) -> Option<SemanticStatement> {
        let receiver_index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        let value_index = Self::try_attribute_int_static(operation, "valueInput")?;
        if operation.opcode != MachineOpcode::Store
            || value_index < 0
            || (value_index as usize) >= operation.inputs.len()
            || receiver_index < 0
            || (receiver_index as usize) >= operation.inputs.len()
            || !self.address_chain_readable_at(
                operation.inputs[receiver_index as usize],
                operation,
                0,
            )
        {
            return None;
        }
        let displacement = Self::try_attribute_int_static(operation, "displacement").unwrap_or(0);
        let access_size = Self::try_attribute_int_static(operation, "size").unwrap_or(0);
        let address = self.reconstruct_scaled_address(operation.inputs[receiver_index as usize], 0);
        let mut slot = self.try_array_element_from_scaled_address(
            &address,
            displacement,
            access_size,
            &operation.evidence,
        )?;

        // 比值类型元素窄、又没收窄到一个叶字段的写（ArtifactsManager.ArtifactEquipAction：`movi v0.2d, #-1; str d0, [elem]` 只写
        // 12 字节 ArtifactItem 的 state、id 两个 int）不是整颗元素的赋值：留给存值折叠按字段拆。首分量是浮点的（HFA 元素的 `str s0`）
        // 照旧给整颗元素，由 lane 处理按使用处投影。
        let written = self.value(operation.inputs[value_index as usize]);
        if Self::narrower_than_the_store(&slot.ty, &written, access_size) {
            return None;
        }

        if matches!(slot.kind, SemanticExpressionKind::ArrayElement { .. })
            && let TypeConstraint::ManagedValue {
                ty: element_type, ..
            } = &slot.ty
            && access_size > 0
        {
            let element_type = element_type.clone();
            if let Some(lookup) = self.resolvers.fields_adapter()
                && let Some(element_size) = lookup
                    .unboxed_instance_size(&element_type, Some(&self.source.method.declaring_type))
                && access_size < element_size
            {
                let leaf = self.leaf_at_start(&slot, 4)?;
                if !matches!(leaf.ty, TypeConstraint::Float { .. }) {
                    return None;
                }

                // 值就是一个标量（`str s3, [elem]`）：写的只是首分量。当整颗写，后面按缺的分量补 0，别的分量就被清掉了（`v[i] = new Vector3(x, 0f, 0f)`，g2 WarpTextExample）。
                if access_size == 4 && matches!(written.ty, TypeConstraint::Float { width: 32, .. })
                {
                    slot = leaf;
                }
            }
        }

        Some(assign_statement(slot, written, &operation.evidence))
    }

    fn try_array_element_from_scaled_address(
        &self,
        address: &SemanticExpression,
        displacement: i32,
        access_size: i32,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let (array, index, stride, header) = Self::try_split_scaled_array_address(address)?;
        if ManagedArrayType::rank_of(&array.ty) < 1 {
            return None;
        }
        let element_raw = ManagedArrayType::try_element(&array.ty)?;
        let mut element_type = Self::accept_element_stride(&element_raw, stride)?;

        // 步长大于指针宽时 AcceptElementStride 把元素猜成值类型；元数据说它是引用类型时这个猜测不成立——引用元素的
        // 步长只能是指针宽，移位 / 乘数就不是 element_size。引用元素只读了一部分也不是元素访问（整数标量的窄读是取低位）。
        let guessed_wrong = matches!(&element_type, TypeConstraint::ManagedValue { ty: guessed, .. } if self
            .resolvers
            .fields_adapter()
            .is_some_and(|lookup| lookup
                .is_value_type(guessed, Some(&self.source.method.declaring_type))
                == Some(false)));
        let narrow_reference = matches!(element_type, TypeConstraint::ManagedReference { .. })
            && access_size > 0
            && access_size < stride;
        if guessed_wrong || narrow_reference {
            return None;
        }

        // il2cpp_array_addr_with_size = arr + 32 + size*idx。32 可以留在
        // 取值位移里，也可以先加进基址（add arr, #32 再 smaddl）。两份加起来
        // 必须够到元素区；一次访问宽于一颗元素就是跨了两颗，不能收成 arr[i]。
        let effective = displacement + header;
        if effective < ManagedArrayType::VECTOR_OFFSET || (access_size > 0 && access_size > stride)
        {
            return None;
        }

        let remainder = effective - ManagedArrayType::VECTOR_OFFSET;
        let inner = remainder % stride;
        if inner != 0 {
            // 落在值类型元素内部：`items[i].y`。元素体积必须正好是步长。
            let lookup = self.resolvers.fields_adapter()?;
            let refined = ArrayAddressing::refine_value_element(
                &element_type,
                Some(lookup.as_ref()),
                Some(&self.source.method.declaring_type),
            );
            let TypeConstraint::ManagedValue { ty: value_type, .. } = &refined else {
                return None;
            };
            if lookup.unboxed_instance_size(value_type, None) != Some(stride) {
                return None;
            }
            element_type = refined;
        }

        let offset = remainder / stride;
        let mut index = index;
        let mut column: Option<SemanticExpression> = None;
        if ManagedArrayType::rank_of(&array.ty) >= 2 {
            let (row, rect_column, bounds_array) = self.try_rectangular_linear_index(&index)?;
            if !Self::same_array_base(&array, &bounds_array) {
                return None;
            }
            index = row;
            column = Some(rect_column);
        }

        if offset != 0 {
            let base = column.clone().unwrap_or_else(|| index.clone());
            let shifted_ty = base.ty.clone();
            let shifted = SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(base),
                    right: const_i64_expr(offset as i64, shifted_ty.clone(), evidence),
                },
                ty: shifted_ty,
                evidence: evidence.clone(),
            };
            if column.is_none() {
                index = shifted;
            } else {
                column = Some(shifted);
            }
        }

        let element = array_element_expr(
            Arc::new(array),
            Arc::new(index),
            element_type,
            evidence,
            column.map(Arc::new),
        );
        if inner != 0 {
            return self.leaf_at(&element, inner as i64, access_size);
        }

        // 比值类型元素窄的标量访问落在元素起点：读写的是起点上恰好那么宽的那一层字段（items[i].text），
        // 不是整颗元素。浮点首分量照旧给整颗元素（HFA 的 lane 由后面按使用处投影）。
        if access_size < stride
            && let Some(leaf) = self.leaf_at_start(&element, access_size)
            && !matches!(leaf.ty, TypeConstraint::Float { .. })
        {
            return Some(leaf);
        }

        Some(element)
    }

    /// `arr + (i * size)` / `arr + (i << k)`，以及交换后的加数。
    /// size 必须是编译器当场用的 `klass->element_size` 立即数。
    /// `header` 是已经折进基址的 `kIl2CppSizeOfArray`（0 或 32）。
    fn try_split_scaled_array_address(
        address: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression, i32, i32)> {
        let peeled = Self::peel_address_conversions(address);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "add") {
            return None;
        }
        if let Some((array, header)) = Self::try_array_base(left)
            && let Some((index, stride)) = Self::try_element_scale(right)
        {
            return Some((array, index, stride, header));
        }
        if let Some((array, header)) = Self::try_array_base(right)
            && let Some((index, stride)) = Self::try_element_scale(left)
        {
            return Some((array, index, stride, header));
        }
        None
    }

    /// 数组基址，或已经加上 `kIl2CppSizeOfArray` 的元素区起点。
    /// 只剥整整 32：元素内部的 +8/+16 不能当成数组头。
    fn try_array_base(expression: &SemanticExpression) -> Option<(SemanticExpression, i32)> {
        let peeled = Self::peel_address_conversions(expression);
        if ManagedArrayType::rank_of(&peeled.ty) >= 1 {
            return Some((peeled, 0));
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "add") {
            return None;
        }
        if ManagedArrayType::rank_of(&left.ty) >= 1
            && SemanticConstants::try_int64(&right) == Some(ManagedArrayType::VECTOR_OFFSET as i64)
        {
            return Some((expr_value(left), ManagedArrayType::VECTOR_OFFSET));
        }
        if ManagedArrayType::rank_of(&right.ty) >= 1
            && SemanticConstants::try_int64(&left) == Some(ManagedArrayType::VECTOR_OFFSET as i64)
        {
            return Some((expr_value(right), ManagedArrayType::VECTOR_OFFSET));
        }
        None
    }

    /// 乘加/加减的结果在 EmitResult 里已经赋给局部，`Value` 只剩
    /// `Local`。取值指令必须回到 SSA 定义把 `arr + i * size` 摊开，
    /// 否则 smaddl 之后的 ldr 永远认不出下标。
    fn reconstruct_scaled_address(&self, id: SsaValueId, depth: i32) -> Arc<SemanticExpression> {
        if depth > 8 {
            return self.value(id);
        }
        let Some(operation) = self.definition(id) else {
            return self.value(id);
        };
        if operation.opcode == MachineOpcode::Copy && operation.inputs.len() == 1 {
            return self.reconstruct_scaled_address(operation.inputs[0], depth + 1);
        }
        if operation.opcode == MachineOpcode::Multiply && operation.inputs.len() >= 3 {
            return binary_expr(
                "+",
                self.reconstruct_scaled_address(operation.inputs[2], depth + 1),
                binary_expr(
                    "*",
                    self.reconstruct_scaled_address(operation.inputs[0], depth + 1),
                    self.reconstruct_scaled_address(operation.inputs[1], depth + 1),
                    self.output_type(operation),
                    &operation.evidence,
                ),
                self.output_type(operation),
                &operation.evidence,
            );
        }
        if operation.opcode == MachineOpcode::Multiply && operation.inputs.len() == 2 {
            return binary_expr(
                "*",
                self.reconstruct_scaled_address(operation.inputs[0], depth + 1),
                self.reconstruct_scaled_address(operation.inputs[1], depth + 1),
                self.output_type(operation),
                &operation.evidence,
            );
        }
        if operation.opcode == MachineOpcode::Add && operation.inputs.len() >= 2 {
            if let Some(shifted) = self.try_lower_shifted_register(operation) {
                return shifted;
            }
            return binary_expr(
                "+",
                self.reconstruct_scaled_address(operation.inputs[0], depth + 1),
                self.reconstruct_scaled_address(operation.inputs[1], depth + 1),
                self.output_type(operation),
                &operation.evidence,
            );
        }
        self.value(id)
    }

    /// `j + bounds[1].length * i`。只认这次 bounds 乘加，偶然的
    /// `a + b * c` 不能收成下标。
    fn try_rectangular_linear_index(
        &self,
        index: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression, SemanticExpression)> {
        let expanded = self.expand_arithmetic(index);
        let peeled = Self::peel_address_conversions(&expanded);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "add") {
            return None;
        }
        if let Some((array, row)) = self.try_bounds_length_product(left) {
            let column_expr = self.expand_arithmetic(right);
            let column = Self::peel_address_conversions(&column_expr);
            return Some((row, column, array));
        }
        if let Some((array, row)) = self.try_bounds_length_product(right) {
            let column_expr = self.expand_arithmetic(left);
            let column = Self::peel_address_conversions(&column_expr);
            return Some((row, column, array));
        }
        None
    }

    fn try_bounds_length_product(
        &self,
        expression: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let expanded = self.expand_arithmetic(expression);
        let peeled = Self::peel_address_conversions(&expanded);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "*" | "mul") {
            return None;
        }
        if let Some(array) = self.try_second_dimension_length(left) {
            let row_expr = self.expand_arithmetic(right);
            let row = Self::peel_address_conversions(&row_expr);
            return Some((array, row));
        }
        if let Some(array) = self.try_second_dimension_length(right) {
            let row_expr = self.expand_arithmetic(left);
            let row = Self::peel_address_conversions(&row_expr);
            return Some((array, row));
        }
        None
    }

    fn try_second_dimension_length(
        &self,
        expression: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let peeled = Self::peel_address_conversions(expression);
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
            && let Some(array) = self.try_second_dimension_length_ssa(SsaValueId(*id))
        {
            return Some(array);
        }
        let bounds = Self::try_load_displacement(&peeled, ManagedArrayType::BOUNDS_STRIDE)?;
        let array = Self::try_load_displacement(&bounds, ManagedArrayType::BOUNDS_OFFSET)?;
        if ManagedArrayType::rank_of(&array.ty) >= 2 {
            Some(array)
        } else {
            None
        }
    }

    fn try_second_dimension_length_ssa(&self, id: SsaValueId) -> Option<SemanticExpression> {
        let id = self.follow_copies(id);
        let length = self.definition(id)?.clone();
        if length.opcode != MachineOpcode::Load
            || Self::try_attribute_int_static(&length, "displacement")
                != Some(ManagedArrayType::BOUNDS_STRIDE)
        {
            return None;
        }
        let bounds_id = self.follow_copies(self.address_input(&length)?);
        let bounds = self.definition(bounds_id)?.clone();
        if bounds.opcode != MachineOpcode::Load
            || Self::try_attribute_int_static(&bounds, "displacement")
                != Some(ManagedArrayType::BOUNDS_OFFSET)
        {
            return None;
        }
        let array_id = self.address_input(&bounds)?;
        let array = self.reconstruct_scaled_address(array_id, 0);
        let value = expr_value(&array);
        if ManagedArrayType::rank_of(&value.ty) >= 2 {
            Some(value)
        } else {
            None
        }
    }

    fn follow_copies(&self, id: SsaValueId) -> SsaValueId {
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut current = id;
        loop {
            if !seen.insert(current.0) {
                break;
            }
            match self.definition(current) {
                Some(definition)
                    if definition.opcode == MachineOpcode::Copy && definition.inputs.len() == 1 =>
                {
                    current = definition.inputs[0];
                }
                _ => break,
            }
        }
        current
    }

    pub(crate) fn address_input(&self, operation: &SsaOperation) -> Option<SsaValueId> {
        let index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        if index >= 0 && (index as usize) < operation.inputs.len() {
            Some(operation.inputs[index as usize])
        } else {
            None
        }
    }

    fn expand_arithmetic(&self, expression: &SemanticExpression) -> Arc<SemanticExpression> {
        let peeled = Self::peel_address_conversions(expression);
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind {
            self.reconstruct_scaled_address(SsaValueId(*id), 0)
        } else {
            Arc::new(peeled)
        }
    }

    fn try_load_displacement(
        expression: &SemanticExpression,
        expected: i32,
    ) -> Option<SemanticExpression> {
        let peeled = Self::peel_address_conversions(expression);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
        else {
            return None;
        };
        if matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(expected as i64)
        {
            Some(arguments[0].clone())
        } else {
            None
        }
    }

    fn same_array_base(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let left = Self::peel_address_conversions(left);
        let right = Self::peel_address_conversions(right);
        // NOTE(port): C# 的 ReferenceEquals 快路径在 Rust 值克隆下无对应物；
        // 下方 Local/Parameter/Field 结构比对覆盖其实际用途。
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first_id, .. },
                SemanticExpressionKind::Local { id: second_id, .. },
            ) => first_id == second_id,
            (
                SemanticExpressionKind::Parameter {
                    index: first_index, ..
                },
                SemanticExpressionKind::Parameter {
                    index: second_index,
                    ..
                },
            ) => first_index == second_index,
            (
                SemanticExpressionKind::Field {
                    key: first_key,
                    receiver: first_receiver,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: second_key,
                    receiver: second_receiver,
                    ..
                },
            ) => {
                first_key == second_key
                    && match (first_receiver, second_receiver) {
                        (None, None) => true,
                        (Some(first_receiver), Some(second_receiver)) => {
                            Self::same_array_base(first_receiver, second_receiver)
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn try_element_scale(expression: &SemanticExpression) -> Option<(SemanticExpression, i32)> {
        let peeled = Self::peel_address_conversions(expression);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return None;
        };
        if matches!(operator.as_ref(), "*" | "mul") {
            if let Some(factor) = SemanticConstants::try_int64(right)
                && Self::is_plausible_element_stride(factor)
            {
                return Some((expr_value(left), factor as i32));
            }
            if let Some(factor) = SemanticConstants::try_int64(left)
                && Self::is_plausible_element_stride(factor)
            {
                return Some((expr_value(right), factor as i32));
            }
            return None;
        }
        if matches!(operator.as_ref(), "<<" | "lsl")
            && let Some(bits) = SemanticConstants::try_int64(right)
            && (1..=10).contains(&bits)
            && Self::is_plausible_element_stride(1i64 << bits)
        {
            return Some((expr_value(left), 1 << bits));
        }
        None
    }

    fn is_plausible_element_stride(stride: i64) -> bool {
        (2..=1024).contains(&stride)
    }

    /// 引用数组的 element_size 永远是指针宽。机器乘出来的若不是 8，元素只能是
    /// 值类型——`ManagedArrayType.TryElement` 对非基元一律落成引用。
    fn accept_element_stride(element: &TypeConstraint, stride: i32) -> Option<TypeConstraint> {
        let measured = match element {
            TypeConstraint::ManagedReference { .. } => 8,
            TypeConstraint::Integer { width, .. } if *width > 0 => (*width + 7) / 8,
            TypeConstraint::Float { width, .. } if *width > 0 => (*width + 7) / 8,
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => (*width + 7) / 8,
                _ => 0,
            },
            _ => 0,
        };
        if measured > 0 && measured == stride {
            return Some(element.clone());
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(key),
            evidence,
        } = element
            && stride > 8
            && stride % 4 == 0
        {
            return Some(TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            });
        }
        if measured > 0 && stride > measured && stride - measured < 8 && stride % 4 == 0 {
            return Some(element.clone());
        }
        None
    }

    fn peel_address_conversions(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        for _depth in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        &**operator,
                        "sign_extend"
                            | "zero_extend"
                            | "truncate"
                            | "copy"
                            | "int_convert"
                            | "uint_convert"
                            | "cast"
                    ) =>
                {
                    current = SemanticExpression::clone(&**operand);
                }
                _ => return current,
            }
        }
        current
    }

    /// `arr[i] = v` 的写侧，判据与 `TryLowerArrayElementViaAddress` 完全同规。
    ///
    /// 读侧一直有这条路，写侧没有——同一个 `add xt, arr, xi, lsl #k` 算出来的地址，
    /// 取值认得出是元素读，存值却只能落成 `store.unknown(v, 地址, 位移)`。
    /// 数组元素赋值在 il2cpp 里到处都是，这个缺口占掉不少残留。
    ///
    /// 元素宽由移位量确定（`il2cpp_array_addr_with_size` 就是
    /// `arr + kIl2CppSizeOfArray + size * idx`），数组头偏移是 64 位下的 32 字节。
    /// 两者都不随 Unity 版本或 metadata 版本变。
    pub(crate) fn try_lower_array_element_store(
        &self,
        operation: &SsaOperation,
    ) -> Option<SemanticStatement> {
        let receiver_index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        let value_index = Self::try_attribute_int_static(operation, "valueInput")?;
        if operation.opcode != MachineOpcode::Store
            || value_index < 0
            || (value_index as usize) >= operation.inputs.len()
            || receiver_index < 0
            || (receiver_index as usize) >= operation.inputs.len()
        {
            return None;
        }
        let displacement = Self::try_attribute_int_static(operation, "displacement")?;
        if displacement < ManagedArrayType::VECTOR_OFFSET {
            return None;
        }
        let size = Self::try_attribute_int_static(operation, "size")?;
        if size <= 0 {
            return None;
        }
        let address = self
            .definition(operation.inputs[receiver_index as usize])?
            .clone();
        if address.opcode != MachineOpcode::Add || address.inputs.len() != 2 {
            return None;
        }
        let shift = Self::shift_amount(&address)?;
        if !self.address_inputs_readable_at(&address, operation) {
            return None;
        }

        if (1 << shift) != size
            || (displacement - ManagedArrayType::VECTOR_OFFSET) % size != 0
            || self.is_wider_value_element(&address, 1 << shift)
        {
            let field =
                self.try_value_element_field(operation, &address, 1 << shift, displacement, size)?;
            let written = self.value(operation.inputs[value_index as usize]);
            return Some(assign_statement(field, written, &operation.evidence));
        }

        let left = self.value(address.inputs[0]);
        let right = self.value(address.inputs[1]);
        let left_is_array = ManagedArrayType::is_single_dimensional(&left.ty);
        let right_is_array = ManagedArrayType::is_single_dimensional(&right.ty);
        let (array, array_is_left) = if left_is_array {
            (left.clone(), true)
        } else if right_is_array {
            (right.clone(), false)
        } else {
            return None;
        };
        // 两侧都像数组时认不出谁是下标，不猜。
        if left_is_array && right_is_array {
            return None;
        }
        let element = ManagedArrayType::try_element(&array.ty)?;
        let written = self.value(operation.inputs[value_index as usize]);
        if Self::narrower_than_the_store(&element, &written, size) {
            return None;
        }

        let index = if array_is_left { right } else { left };
        let offset = (displacement - ManagedArrayType::VECTOR_OFFSET) / size;
        let slot_index = if offset == 0 {
            index.clone()
        } else {
            let index_ty = index.ty.clone();
            binary_expr(
                "+",
                index.clone(),
                const_i64_expr(offset as i64, index_ty.clone(), &operation.evidence),
                index_ty,
                &operation.evidence,
            )
        };
        let slot = array_element_expr(array, slot_index, element, &operation.evidence, None);
        Some(assign_statement(slot, written, &operation.evidence))
    }

    /// 写侧对应 `TryLowerArrayElement`：
    /// `str xt, [arr, xi, lsl #k]`，位移 0，元素区起点折进下标。
    /// 读侧一直认这条，写侧原先只认 `add` 再 `str #32`，于是
    /// `arr[i] = v` 落成 `store.unknown(v, arr, i)`。
    pub(crate) fn try_lower_array_element_store_indexed(
        &self,
        operation: &SsaOperation,
    ) -> Option<SemanticStatement> {
        let value_index = Self::try_attribute_int_static(operation, "valueInput")?;
        let array_index = Self::try_attribute_int_static(operation, "addressInput")?;
        let index_index = Self::try_attribute_int_static(operation, "indexInput")?;
        if operation.opcode != MachineOpcode::Store
            || value_index < 0
            || array_index < 0
            || index_index < 0
            || (value_index as usize) >= operation.inputs.len()
            || (array_index as usize) >= operation.inputs.len()
            || (index_index as usize) >= operation.inputs.len()
            || value_index == array_index
            || value_index == index_index
            || array_index == index_index
        {
            return None;
        }
        if let Some(displacement) = Self::try_attribute_int_static(operation, "displacement")
            && displacement != 0
        {
            return None;
        }
        let array = self.value(operation.inputs[array_index as usize]);
        if !ManagedArrayType::is_single_dimensional(&array.ty)
            || self.is_derived_address_start(operation.inputs[array_index as usize])
        {
            return None;
        }
        let element = ManagedArrayType::try_element(&array.ty)?;

        let indexed = Self::try_attribute_int_static(operation, "index-shift");
        let shift = match indexed {
            Some(indexed) if (0..=4).contains(&indexed) => Some(indexed),
            _ => Self::shift_amount(operation),
        };
        let amount = shift?;

        let scale = 1 << amount;
        if ManagedArrayType::VECTOR_OFFSET % scale != 0 {
            return None;
        }
        let size = Self::try_attribute_int_static(operation, "size").unwrap_or(0);
        if size > 0 && size != scale {
            return None;
        }

        // 和读侧 TryLowerArrayElement 同规：值类型元素按值类型定型；一步下标走一颗元素，体积得正好是步长，
        // 按分量步长寻址（Vector3[] 上 `lsl #2`）写的是元素里的字段，不是 `arr[i] = v`。
        let lookup = self.resolvers.fields_adapter();
        let element = ArrayAddressing::refine_value_element(
            &element,
            lookup.as_deref(),
            Some(&self.source.method.declaring_type),
        );
        if let TypeConstraint::ManagedValue { ty: value_type, .. } = &element
            && let Some(lookup) = &lookup
            && let Some(element_size) =
                lookup.unboxed_instance_size(value_type, Some(&self.source.method.declaring_type))
            && element_size != scale
        {
            return None;
        }

        let index = self.arrays_apply_index_extend(
            operation,
            self.value(operation.inputs[index_index as usize]),
        );
        let written = self.value(operation.inputs[value_index as usize]);
        if Self::narrower_than_the_store(&element, &written, size) {
            return None;
        }
        let index_ty = index.ty.clone();
        let slot = array_element_expr(
            array,
            binary_expr(
                "-",
                index,
                const_i64_expr(
                    (ManagedArrayType::VECTOR_OFFSET / scale) as i64,
                    index_ty.clone(),
                    &operation.evidence,
                ),
                index_ty,
                &operation.evidence,
            ),
            element,
            &operation.evidence,
            None,
        );
        Some(assign_statement(slot, written, &operation.evidence))
    }

    /// `str wt, [xn, wm, lsl #k]` 的基址还不是 `T[]`。
    /// 把移位留在 `store.unknown` 里，和读侧的 `load.unknown(base, i << k)` 同形。
    /// NativeArray 等没有对象头的缓冲靠这个宽度认出元素。
    pub(crate) fn try_lower_scaled_index_store(
        &self,
        operation: &SsaOperation,
    ) -> Option<SemanticStatement> {
        let value_index = Self::try_attribute_int_static(operation, "valueInput")?;
        let address_index = Self::try_attribute_int_static(operation, "addressInput")?;
        let index_index = Self::try_attribute_int_static(operation, "indexInput")?;
        if operation.opcode != MachineOpcode::Store
            || value_index < 0
            || address_index < 0
            || index_index < 0
            || (value_index as usize) >= operation.inputs.len()
            || (address_index as usize) >= operation.inputs.len()
            || (index_index as usize) >= operation.inputs.len()
            || value_index == address_index
            || value_index == index_index
            || address_index == index_index
        {
            return None;
        }
        if let Some(displacement) = Self::try_attribute_int_static(operation, "displacement")
            && displacement != 0
        {
            return None;
        }

        let indexed = Self::try_attribute_int_static(operation, "index-shift");
        let shift = match indexed {
            Some(indexed) if (0..=4).contains(&indexed) => Some(indexed),
            _ => Self::shift_amount(operation),
        };
        let amount = shift?;
        if amount == 0 {
            return None;
        }

        let index = self.arrays_apply_index_extend(
            operation,
            self.value(operation.inputs[index_index as usize]),
        );
        let index_ty = index.ty.clone();
        let scaled = binary_expr(
            "<<",
            index,
            const_i64_expr(
                amount as i64,
                int32_ty(&operation.evidence),
                &operation.evidence,
            ),
            index_ty,
            &operation.evidence,
        );
        Some(SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: Arc::from("store.unknown"),
                arguments: Arc::from(vec![
                    expr_value(&self.value(operation.inputs[value_index as usize])),
                    expr_value(&self.value(operation.inputs[address_index as usize])),
                    expr_value(&scaled),
                ]),
                access_width: self.access_size(operation),
                value_count: 1,
                zero_from: 0,
            },
            evidence: operation.evidence.clone(),
        })
    }

    /// 基址来自一次数组分配、偏移是常量：这是值类型数组元素里某个字段的访问。
    ///
    /// `new T[n] { … }`（T 是值类型）在 il2cpp 里编成一次
    /// `RuntimeArray* SZArrayNew(RuntimeClass* arrayType, uint32_t length)`，
    /// 再跟一长串按常量偏移的读写。那个分配函数在 stripped 镜像里没有符号，helper 表
    /// 按名字授权绑不上，于是整串都落成 `store.unknown/store.compound(…, 基址, 偏移)`
    /// ——读的人只看到一堆偏移数字，看不出这是数组初始化。
    ///
    /// 判据全部来自 il2cpp 的定义，不随 Unity 版本或 metadata 版本变：分配调用的第一实参
    /// 是数组类型自己的类型槽（这个签名 2020.3/metadata 27 到 6000.3/metadata 39 没改过）；
    /// 元素区起点是 `kIl2CppSizeOfArray`（`ManagedArrayType.VectorOffset`）；
    /// 元素宽取 `Il2CppTypeDefinitionSizes.instance_size` 去掉对象头。
    ///
    /// 在 SSA 层认而不是等到语义层：这里的基址是 SSA 值，一个值只有一个定义；语义层的
    /// 局部编号是合并过的，同一个编号会承载别的值，按它追踪会把不相干的语句也算进来。
    pub(crate) fn try_lower_array_allocation_slot(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        let receiver_index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        if receiver_index < 0 || (receiver_index as usize) >= operation.inputs.len() {
            return None;
        }
        let displacement = Self::try_attribute_int_static(operation, "displacement")?;
        let lookup = self.resolvers.fields_adapter()?;

        // 「数组 + 常量」再按小偏移访问：两段偏移并起来才是真正的位置。
        let (array_value, total_offset) = self.peel_constant_address(
            operation.inputs[receiver_index as usize],
            displacement as i64,
        );
        if total_offset < ManagedArrayType::VECTOR_OFFSET as i64 {
            return None;
        }
        let (array_type, element) = self.allocated_array_element(array_value)?;
        // 基元元素没有字段可访问。元素类型一旦认错（把别的 helper 当成了数组分配，
        // 或者类型槽指的不是这个数组），按偏移查回来的会是某个不相干类型的字段名
        // ——那是看着像源码其实全错的东西，比留着 intrinsic 糟糕得多。
        if Self::is_primitive_element(&element) {
            return None;
        }
        // 只有值类型元素内联在数组里：引用类型元素的槽只是一枚指针，`[arr + 48]` 是 arr[2]，
        // 不是 arr[0] 指向的那个对象偏移 16 上的字段（那要先读出指针再访问）。
        if lookup.is_value_type(&element, None) != Some(true) {
            return None;
        }
        let stride = lookup.unboxed_instance_size(&element, None)?;
        if stride <= 0 {
            return None;
        }

        let byte_offset = total_offset - ManagedArrayType::VECTOR_OFFSET as i64;
        let field = lookup.find_instance_field(&element, byte_offset % stride as i64, None)?;

        // 访问宽度比字段还宽（`str x8` 压在 1 字节 bool 上、`str q0` 压在 8 字节 long 上）：
        // 这不是对那个字段的赋值，是 clang 展开的整颗结构体 memcpy 的一段。留成
        // 原始的 store/load，让分段拷贝折叠先拼回整颗；拼不回去时字段折叠仍会按偏移收。
        if operation.opcode == MachineOpcode::Store
            && Self::is_overwide_access(operation, Self::element_field_width(&field.ty, &*lookup))
        {
            return None;
        }

        let elem_index = byte_offset / stride as i64;
        if elem_index < 0 || elem_index > i32::MAX as i64 {
            return None;
        }

        let array = self.array_base(array_value, &array_type, &operation.evidence);
        let slot = field_expr(
            field.key.clone(),
            Some(array_element_expr(
                array,
                const_i32_expr(
                    elem_index as i32,
                    int32_ty(&operation.evidence),
                    &operation.evidence,
                ),
                TypeConstraint::ManagedValue {
                    ty: element.clone(),
                    evidence: operation.evidence.clone(),
                },
                &operation.evidence,
                None,
            )),
            false,
            field.ty.clone(),
            &if operation.opcode == MachineOpcode::Load
                && Self::is_overwide_access(
                    operation,
                    Self::element_field_width(&field.ty, &*lookup),
                )
            {
                WideAccessEvidence::tag(
                    &operation.evidence,
                    self.access_size(operation),
                    byte_offset % stride as i64,
                )
            } else {
                operation.evidence.clone()
            },
        );
        Some(slot)
    }

    /// 成对存储写进数组元素：`stp x0, x1, [arr, #偏移]` 一条指令写两个相邻的槽。
    ///
    /// 判据与单槽那条`TryLowerArrayAllocationSlot`同规，只多一步：值按顺序
    /// 落在连续的字段上，每个字段的宽度决定下一个从哪开始。任何一个值查不到字段、
    /// 或者越过了元素边界，整条都不折——只发一半会把另一半的赋值悄悄丢掉。
    pub(crate) fn try_lower_array_allocation_slots(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<[SemanticStatement]>> {
        let receiver_index = Self::try_attribute_int_static(operation, "addressInput")?;
        if receiver_index <= 0 || (receiver_index as usize) >= operation.inputs.len() {
            return None;
        }
        let displacement = Self::try_attribute_int_static(operation, "displacement")?;
        let lookup = self.resolvers.fields_adapter()?;

        let (array_value, total_offset) = self.peel_constant_address(
            operation.inputs[receiver_index as usize],
            displacement as i64,
        );
        if total_offset < ManagedArrayType::VECTOR_OFFSET as i64 {
            return None;
        }
        let (array_type, element) = self.allocated_array_element(array_value)?;
        if Self::is_primitive_element(&element)
            || lookup.is_value_type(&element, None) != Some(true)
        {
            return None;
        }
        let stride = lookup.unboxed_instance_size(&element, None)?;
        if stride <= 0 {
            return None;
        }

        let byte_offset = total_offset - ManagedArrayType::VECTOR_OFFSET as i64;
        let elem_index = byte_offset / stride as i64;
        if elem_index < 0 || elem_index > i32::MAX as i64 {
            return None;
        }

        let array = self.array_base(array_value, &array_type, &operation.evidence);
        let slot = array_element_expr(
            array,
            const_i32_expr(
                elem_index as i32,
                int32_ty(&operation.evidence),
                &operation.evidence,
            ),
            TypeConstraint::ManagedValue {
                ty: element.clone(),
                evidence: operation.evidence.clone(),
            },
            &operation.evidence,
            None,
        );
        // 第一路已经是元素类型的整颗结构体（9–16 字节的值类型按 AAPCS64 在 x0/x1 里，
        // `stp x0, x1` 写的就是整个元素）：这是 `arr[i] = v`，不是两个相邻字段各一半。
        if byte_offset % stride as i64 == 0
            && receiver_index == 2
            && let Some(whole) = self.arrays_try_input(operation, 0)
            && let TypeConstraint::ManagedValue { ty: whole_type, .. } = &whole.ty
            && TypeKey::same_definition(whole_type, &element)
        {
            return Some(Arc::from(vec![assign_statement(
                slot,
                whole,
                &operation.evidence,
            )]));
        }

        // 每一路的宽度是访问总宽除以寄存器数：`stp x0, x1` 各 8 字节，`stp q1, q0` 各 16，`stp s0, s1` 各 4。
        // 每一路按实际写入字节数前进（不能按外层结构体字段宽度跳：写 `ControlPoint.a` 的前 4 字节时
        // 下一个 4 字节是 `a.y`，不是 12 字节外的 `b`）。字段更宽且是值类型时按字节位移往里下钻到同宽字段。
        let lane_width = match Self::try_attribute_int_static(operation, "size") {
            Some(access_size) if access_size > 0 => access_size / receiver_index,
            _ => 0,
        };
        if lane_width <= 0 {
            return None;
        }

        let mut statements: Vec<SemanticStatement> = Vec::with_capacity(receiver_index as usize);
        let mut cursor = byte_offset % stride as i64;
        for index in 0..receiver_index {
            if cursor + lane_width as i64 > stride as i64 {
                return None;
            }
            let value = self.arrays_try_input(operation, index)?;
            let target = Self::resolve_exact_element_field(
                &slot,
                &element,
                cursor,
                lane_width,
                lookup.as_ref(),
                &operation.evidence,
            )?;
            statements.push(assign_statement(target, value, &operation.evidence));
            cursor += lane_width as i64;
        }

        Some(Arc::from(statements))
    }

    /// 在值类型数组元素 `element` 内字节偏移 `offset` 处找一个宽度正好为
    /// `width` 的字段链（允许钻进嵌套值类型字段，例如 `ControlPoint.a.x` / `ControlPoint.a.y`）。
    fn resolve_exact_element_field(
        receiver: &Arc<SemanticExpression>,
        owner: &TypeKey,
        offset: i64,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current_receiver = receiver.clone();
        let mut current_owner = owner.clone();
        let mut current_offset = offset;
        for _depth in 0..6 {
            if let Some(field) = lookup.find_instance_field(&current_owner, current_offset, None) {
                let field_expr = field_expr(
                    field.key.clone(),
                    Some(current_receiver.clone()),
                    false,
                    field.ty.clone(),
                    evidence,
                );
                let field_width = Self::element_field_width(&field.ty, lookup);
                if field_width == width as i64 {
                    return Some(field_expr);
                }
                if field_width > width as i64
                    && let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty
                    && lookup.is_value_type(nested, None) == Some(true)
                {
                    current_receiver = field_expr;
                    current_owner = nested.clone();
                    current_offset = 0;
                    continue;
                }
                return None;
            }

            if let Some((enclosing_field, start)) =
                lookup.find_enclosing_value_field(&current_owner, current_offset, None)
                && let TypeConstraint::ManagedValue { ty: enclosing, .. } = &enclosing_field.ty
                && lookup.is_value_type(enclosing, None) == Some(true)
            {
                current_receiver = field_expr(
                    enclosing_field.key.clone(),
                    Some(current_receiver),
                    false,
                    enclosing_field.ty.clone(),
                    evidence,
                );
                current_owner = enclosing.clone();
                current_offset -= start;
                continue;
            }

            return None;
        }
        None
    }

    /// 字段占几个字节。引用与拿不准的按一个槽算——这里和
    /// `ManagedArrayType.VectorOffset` 同属 64 位布局，两者要一致。
    fn element_field_width(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup) -> i64 {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => ((*width + 7) / 8) as i64,
            TypeConstraint::Float { width, .. } if *width > 0 => ((*width + 7) / 8) as i64,
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => ((*width + 7) / 8) as i64,
                _ => ELEMENT_SLOT_BYTES,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => lookup
                .unboxed_instance_size(key, None)
                .map(|size| size as i64)
                .unwrap_or(ELEMENT_SLOT_BYTES),
            _ => ELEMENT_SLOT_BYTES,
        }
    }

    /// 访存宽度（`size` 属性）严格大于落点字段的宽度。
    fn is_overwide_access(operation: &SsaOperation, field_width: i64) -> bool {
        Self::try_attribute_int_static(operation, "size").is_some_and(|access_size| {
            access_size > 0 && field_width > 0 && access_size as i64 > field_width
        })
    }

    /// 这个分配结果的每一处使用都是「常量偏移的元素访问」吗。
    ///
    /// 全是才敢把它的类型补成 `T[]`：补了之后元素访问才能渲染成 `arr[i].f`
    /// 而不是退回 intrinsic。但只要有一处是别的用法——按字节做算术、当指针传出去——
    /// 那里就会变成「数组 + 偏移」，既编不过也不是原义。
    ///
    /// 在 SSA 层数使用点：一个值只有一个定义，遍历所有指令就能穷尽它的用处，
    /// 不像语义层的局部编号会把别的值也算进来。
    fn all_uses_are_constant_element_access(&self, array: SsaValueId) -> bool {
        // 队列里带着「到这个值为止累加的常量偏移」：两步寻址的第二步偏移是 0，
        // 只看那一步会误判成在写数组头。
        let source = self.source;
        // 全部指令只拷一次：队列里每个值都要扫一遍所有使用点，逐值重新遍历所有块是 O(值数 × 指令数)。
        let operations: Vec<SsaOperation> = source
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .cloned()
            .collect();
        let mut pending: VecDeque<(SsaValueId, i64)> = VecDeque::new();
        let mut seen: HashSet<SsaValueId> = HashSet::new();
        pending.push_back((array, 0));
        let mut uses = 0;
        while let Some(item) = pending.pop_front() {
            if !seen.insert(item.0) {
                continue;
            }
            for operation in &operations {
                for (index, input) in operation.inputs.iter().enumerate() {
                    if *input != item.0 {
                        continue;
                    }
                    uses += 1;
                    // il2cpp 在每次数组访问前插一次判空，机器码就是 cbz/cbnz 与零比较。
                    // 判空对引用类型天经地义，补了类型照样成立，不该拦住整段。
                    if operation.opcode == MachineOpcode::ConditionalBranch
                        && operation
                            .attributes
                            .as_ref()
                            .and_then(|attrs| attrs.get("mnemonic"))
                            .is_some_and(|mnemonic| matches!(&**mnemonic, "cbz" | "cbnz"))
                    {
                        continue;
                    }

                    // 纯拷贝不改变这是个什么东西——寄存器分配把数组指针存进
                    // callee-saved 再取回来很常见。跟到拷贝的结果继续查。
                    if matches!(
                        operation.opcode,
                        MachineOpcode::Copy | MachineOpcode::BitCast
                    ) {
                        for output in operation.outputs.iter() {
                            pending.push_back((*output, item.1));
                        }
                        continue;
                    }

                    // 带移位的加法是下标寻址（`il2cpp_array_addr_with_size` 里的
                    // `size * idx`）。它的结果全被「宽度与移位量对得上」的访问消费时，
                    // 那些访问会认成元素访问、这条加法随之折掉，补类型不会留下
                    // 「数组 + 整数」。对不上就不能放行。
                    if operation.opcode == MachineOpcode::Add {
                        if self.shifted_add_feeds_element_access(operation, &operations) {
                            continue;
                        }

                        // 「数组 + 常量」是两步寻址的前半步：clang 对大偏移先加一个
                        // 立即数，再按小偏移访问。元素访问识别会穿过它把两段偏移并起来，
                        // 所以跟到它的结果继续查即可。
                        if let Some(addend) = self.constant_addend_of(operation) {
                            for output in operation.outputs.iter() {
                                pending.push_back((*output, item.1 + addend));
                            }
                            continue;
                        }
                        return false;
                    }

                    // 把数组指针存进字段或栈槽（`this.items = arr`）。它出现在值位置
                    // 而不是地址位置，存的是引用本身，补类型照样成立。
                    if operation.opcode == MachineOpcode::Store
                        && index as i32
                            != Self::try_attribute_int_static(operation, "addressInput")
                                .unwrap_or(0)
                    {
                        continue;
                    }

                    // 当实参传出去（`Call("vibrate", arr)`）。跟存进字段同理——传的是引用
                    // 本身，不是拿它当地址去解引用，补类型照样成立。`new T[n]{…}` 建完就
                    // 传走是源码里最常见的写法，拦住它等于这条路基本用不上。
                    if operation.opcode == MachineOpcode::Call {
                        continue;
                    }

                    let displacement = Self::try_attribute_int_static(operation, "displacement");
                    if !matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
                        || index as i32
                            != Self::try_attribute_int_static(operation, "addressInput")
                                .unwrap_or(0)
                        || displacement.is_none_or(|value| value < 0)
                    {
                        return false;
                    }
                    let displacement = displacement.unwrap() as i64;

                    // 元素区之前是数组自己的头：klass、monitor、bounds、max_length。
                    // 读它们照样是数组的用法——`arr.Length` 就是读 max_length；写头
                    // 才说明这个值被当成别的东西使唤了。
                    // 总偏移才是真正的位置：两步寻址里前一步的常量也要算进来。
                    if item.1 + displacement < ManagedArrayType::VECTOR_OFFSET as i64
                        && operation.opcode != MachineOpcode::Load
                    {
                        return false;
                    }
                }
            }
        }
        uses > 0
    }

    /// 基址的类型已经是数组、偏移是常量：这就是元素访问。
    ///
    /// 数组字段、数组参数、被 retyping 铺过类型的局部都是这个形状。读侧已有的那条路
    /// （`TryLowerArrayElementViaAddress`）只认 `add arr, i, lsl #k` 那种
    /// 变量下标寻址；源码里写死下标（`items[1]`）时编译器直接发一条常量偏移的取值，
    /// 那一路原先没人认，只能落成 `load.unknown(arr, 40)`。
    ///
    /// 元素宽按 il2cpp 的规则取：引用元素就是一个指针，值元素是
    /// `Il2CppTypeDefinitionSizes.instance_size` 去掉对象头。偏移正好落在元素边界
    /// 就是 `arr[i]`，落在元素内部就再查一层字段，得到 `arr[i].f`。
    pub(crate) fn try_lower_typed_array_element(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        let receiver_index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        if receiver_index < 0 || (receiver_index as usize) >= operation.inputs.len() {
            return None;
        }
        let displacement = Self::try_attribute_int_static(operation, "displacement")?;
        if displacement < ManagedArrayType::VECTOR_OFFSET {
            return None;
        }
        let receiver_id = operation.inputs[receiver_index as usize];
        let mut array = self.value(receiver_id);

        // 基址是「数组 ± 偏移」算出来的派生地址（`add x, arr, i, lsl #k`、`smaddl x, wi, wk, arr`）时它不是数组对象本身：
        // 沿用了数组类型也不能按它取第 n 个元素，否则下标寻址会读成 `(arr + (i << k))[0]`。下标寻址交给前面按移位 / 乘数
        // 核对步长的几条。每轮前进的游标（`p = arr + 32` 进循环、`p += 44`，定义是 φ）同理：`ldr x9, [p, #0x20]` 读的是当前元素
        // 偏移 32 处的字段，不是 `p[0]`（GameCamera.PushOutOfColliders 的 RaycastHit 循环）。
        if self.definition(receiver_id).is_some_and(|definition| {
            matches!(
                definition.opcode,
                MachineOpcode::Add | MachineOpcode::Subtract | MachineOpcode::Multiply
            )
        }) {
            return None;
        }
        let peeled_array = Self::peel_address_conversions(&array);
        if matches!(&peeled_array.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(&**operator, "+" | "-" | "add" | "sub"))
        {
            return None;
        }
        if self.is_derived_address_start(receiver_id) {
            return None;
        }

        if !ManagedArrayType::is_single_dimensional(&array.ty) {
            // 刚分配出来的数组还没定型：il2cpp 把 SZArrayNew 的结果当普通指针传下去，
            // 类型只在分配点的类型槽里。`new object[1]` 紧跟一条 `arr[0] = v` 就是这个
            // 形状，补不上类型的话整串都落成 store.unknown(v, 基址, 32)。
            if let Some(allocated) = self.allocated_array_base(receiver_id, &operation.evidence) {
                array = allocated;
            }
        }

        if !ManagedArrayType::is_single_dimensional(&array.ty) {
            return None;
        }
        let mut element = ManagedArrayType::try_element(&array.ty)?;

        // TryElement 对非基元元素一律给引用；metadata 说它是值类型时，元素按未装箱体积排布，
        // 不是 8 字节一个槽——否则 `[arr + 32 + 32]` 会被算成第 4 个元素而不是第 0 个的尾字段。
        if let TypeConstraint::ManagedReference {
            ty: Some(element_key),
            evidence: element_evidence,
        } = &element
            && self
                .resolvers
                .fields_adapter()
                .is_some_and(|lookup| lookup.is_value_type(element_key, None) == Some(true))
        {
            element = TypeConstraint::ManagedValue {
                ty: element_key.clone(),
                evidence: element_evidence.clone(),
            };
        }

        let stride = self.element_stride(&element)?;
        if stride <= 0 {
            return None;
        }

        // 访问比一个元素宽（`movi v0.2s, #2; stur d0, [arr, #0x24]` 一次写两个 int，`ldr q0, [arr, #0x20]` 一次读四个 float）：
        // 不是 `arr[i]` 这一个元素。按一个元素收就把后面那几个元素的写（读）丢了——game_9 Player.ResetValues 的
        // `structures[1] = 2; structures[2] = 2;` 只剩 `structures[1] = (int)2L`。留给按字节切宽读写的那几趟（与字段同一套），这里不认。
        if let Some(access_size) = Self::try_attribute_int_static(operation, "size")
            && access_size > stride
        {
            return None;
        }

        let byte_offset = displacement - ManagedArrayType::VECTOR_OFFSET;
        let slot = array_element_expr(
            array,
            const_i32_expr(
                byte_offset / stride,
                int32_ty(&operation.evidence),
                &operation.evidence,
            ),
            element.clone(),
            &operation.evidence,
            None,
        );
        let field_offset = byte_offset % stride;
        if field_offset == 0 {
            // 元素起点。值类型元素：
            // 1) 比元素窄的写是首字段（或整颗拷贝的第一段），落到下面按偏移查字段；
            // 2) 比元素窄的标量/枚举/引用读（如 20 字节结构体数组 arr[0] 上的 ldr w）读的是起点上恰好那么宽的叶字段，不是整颗元素；
            //    浮点首分量照旧给整颗元素（HFA 的 lane 由后面按使用处投影）。
            let narrow_size = Self::try_attribute_int_static(operation, "size")
                .filter(|size| *size > 0 && *size < stride);
            if matches!(element, TypeConstraint::ManagedValue { .. }) && narrow_size.is_some() {
                let narrow_size = narrow_size.unwrap();
                if operation.opcode == MachineOpcode::Load {
                    if let Some(leaf) = self.leaf_at_start(&slot, narrow_size)
                        && !matches!(leaf.ty, TypeConstraint::Float { .. })
                    {
                        return Some(leaf);
                    }
                    return Some(slot);
                }
                if operation.opcode != MachineOpcode::Store {
                    return Some(slot);
                }
                // Store 且比元素窄：落到下面按偏移 0 查字段。
            } else {
                return Some(slot);
            }
        }

        // 落在元素内部：只有值类型才有字段可查，查不到就不认。
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &element else {
            return None;
        };
        let lookup = self.resolvers.fields_adapter()?;
        let field = lookup.find_instance_field(value_type, field_offset as i64, None)?;
        if operation.opcode == MachineOpcode::Store
            && Self::is_overwide_access(operation, Self::element_field_width(&field.ty, &*lookup))
        {
            return None;
        }

        // 比字段宽的读（`ldr x9` 连 bool 和后面的 bool 一起搬）：起点解成字段，读宽记在证据里，同宽的写据此把相邻字段一起拷过去。
        let evidence = if operation.opcode == MachineOpcode::Load
            && Self::is_overwide_access(operation, Self::element_field_width(&field.ty, &*lookup))
        {
            WideAccessEvidence::tag(
                &operation.evidence,
                self.access_size(operation),
                field_offset as i64,
            )
        } else {
            operation.evidence.clone()
        };
        Some(field_expr(
            field.key.clone(),
            Some(slot),
            false,
            field.ty.clone(),
            &evidence,
        ))
    }

    /// 数组分配本身：`RuntimeArray* SZArrayNew(RuntimeClass* arrayType, uint32_t length)`
    /// 折回 `new T[n]`。
    ///
    /// 判据与元素访问那几条同源（见 `allocated_array_element`）：第一实参是数组
    /// 自己的类型槽。长度是第二实参——C 调用约定下参数按序摆，这个签名从 2020.3/metadata 27
    /// 到 6000.3/metadata 39 没改过。
    ///
    /// stripped 镜像里这个 helper 没有符号，helper 表按名字授权绑不上，整句就落成
    /// `call.unknown(typeof(T[]), n)`——「建一个多长的什么数组」明明都写在实参里了。
    pub(crate) fn try_lower_array_allocation(
        &mut self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        if operation.inputs.len() < 2 || operation.outputs.is_empty() {
            return None;
        }

        // 多维数组：GenArrayNew(RuntimeClass*, il2cpp_array_size_t* dimensions)（2020–6000 同签名），
        // 第二实参是栈上 dims 数组的地址，各维长度是调用前写进去的。
        if let Some((rectangular_type, rectangular_element, rank)) =
            self.rectangular_array_type(operation)
        {
            return self.try_lower_rectangular_allocation(
                operation,
                &rectangular_type,
                &rectangular_element,
                rank,
            );
        }

        // 不按实参个数判：这一层的 call 带着整套寄存器当输入（十几个是常态），
        // 而前两个参数的位置由 C 调用约定固定，够用了。
        let (array_type, element) = self.allocated_array_type(operation)?;

        // 长度是 uint32_t。取回来不是个整数就说明认错了对象，别把它写进 `new T[…]`。
        let length = self.value(operation.inputs[1]);
        if !matches!(
            length.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) {
            return None;
        }

        // 返回值确实被当数组使唤。这道检查是元素访问那几条路的安全底线，分配这条也得过：
        // 判据只有「第一实参是数组类型槽」时它太松，配上使用点才站得住。
        if !self.all_uses_are_constant_element_access(operation.outputs[0]) {
            return None;
        }

        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewArray {
                element_type: element,
                length,
                extra_lengths: Arc::from(Vec::<SemanticExpression>::new()),
                elements: Arc::from(Vec::<SemanticExpression>::new()),
                raw_byte_elements: Arc::from(Vec::<u8>::new()),
            },
            ty: TypeConstraint::ManagedReference {
                ty: Some(array_type),
                evidence: operation.evidence.clone(),
            },
            evidence: operation.evidence.clone(),
        }))
    }

    /// `GenArrayNew(klass, dims)`：dims 指向本帧上的 `il2cpp_array_size_t[rank]`（每维 8 字节）。
    /// 各维长度从同一块里紧挨在调用前的那几条栈写里取：`stp x8, x9, [sp, #off]` 是两个标量，
    /// `str q0, [sp, #off]` 是从只读段一次搬来的 16 字节常量（两维都是常数时 clang 就这么写），
    /// 直接按地址读镜像。找不到的那一维退成 `load.unknown(sp, off)`，结构仍是多维的。
    fn try_lower_rectangular_allocation(
        &mut self,
        operation: &SsaOperation,
        array_type: &TypeKey,
        element: &TypeKey,
        rank: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let (dims_base, dims_offset) = self.peel_constant_address(operation.inputs[1], 0);
        let frame = self.value(dims_base);
        let on_frame = self
            .source
            .values
            .get(&dims_base)
            .is_some_and(|value| matches!(&*value.variable, "sp" | "wsp"));
        if !on_frame
            && !self.is_frame_address(&frame, 0)
            && !self.is_frame_address(&self.value(operation.inputs[1]), 0)
        {
            return None;
        }

        let mut lengths: Vec<SemanticExpression> = Vec::with_capacity(rank.max(0) as usize);
        for dimension in 0..rank {
            let slot = dims_offset + 8 * dimension as i64;
            let resolved = self
                .try_dimension_length(operation, dims_base, slot)
                .unwrap_or_else(|| {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("load.unknown"),
                            arguments: Arc::from(vec![
                                expr_value(&frame),
                                expr_value(&const_i64_expr(
                                    slot,
                                    int64_ty(&operation.evidence),
                                    &operation.evidence,
                                )),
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
                        ty: int32_ty(&operation.evidence),
                        evidence: operation.evidence.clone(),
                    })
                });
            lengths.push(expr_value(&resolved));
        }

        let first = lengths.first()?.clone();
        let extra: Vec<SemanticExpression> = lengths.into_iter().skip(1).collect();
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewArray {
                element_type: element.clone(),
                length: Arc::new(first),
                extra_lengths: Arc::from(extra),
                elements: Arc::from(Vec::<SemanticExpression>::new()),
                raw_byte_elements: Arc::from(Vec::<u8>::new()),
            },
            ty: TypeConstraint::ManagedReference {
                ty: Some(array_type.clone()),
                evidence: operation.evidence.clone(),
            },
            evidence: operation.evidence.clone(),
        }))
    }

    fn try_dimension_length(
        &self,
        call: &SsaOperation,
        dims_base: SsaValueId,
        slot: i64,
    ) -> Option<Arc<SemanticExpression>> {
        // 先在本块里从调用往前找最近的一次写；clang 常把好几个 dims 数组的写一起提前到方法开头，
        // 本块找不到时，整方法里对这一格恰好只有一次写的，也是它。
        if let Some(block_id) = self.current_block
            && let Some(block) = self.source.blocks.get(&block_id)
            && let Some(index) = block
                .operations
                .iter()
                .position(|candidate| std::ptr::eq(candidate, call))
        {
            for cursor in (0..index).rev() {
                if let Some(length) =
                    self.try_dimension_store(&block.operations[cursor], dims_base, slot)
                {
                    return length;
                }
            }
        }

        let mut unique: Option<Arc<SemanticExpression>> = None;
        let mut matches = 0;
        for operation in self
            .source
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if let Some(length) = self.try_dimension_store(operation, dims_base, slot) {
                unique = length;
                matches += 1;
            }
        }

        if matches == 1 { unique } else { None }
    }

    /// 这条 store 写的是不是 dims 数组里 `slot` 那一维；是的话取出长度。
    /// 写了这一格但取不出值（如成对写的宽度对不上）也算命中，返回 null 的长度。
    fn try_dimension_store(
        &self,
        candidate: &SsaOperation,
        dims_base: SsaValueId,
        slot: i64,
    ) -> Option<Option<Arc<SemanticExpression>>> {
        let mut length: Option<Arc<SemanticExpression>> = None;
        let address_input = Self::try_attribute_int_static(candidate, "addressInput")?;
        if candidate.opcode != MachineOpcode::Store
            || address_input < 0
            || (address_input as usize) >= candidate.inputs.len()
        {
            return None;
        }
        let displacement = Self::try_attribute_int_static(candidate, "displacement")?;

        let (store_base, store_offset) = self.peel_constant_address(
            candidate.inputs[address_input as usize],
            displacement as i64,
        );
        if store_base != dims_base {
            return None;
        }

        let size = Self::try_attribute_int_static(candidate, "size").unwrap_or(8);
        if slot < store_offset || slot >= store_offset + size as i64 {
            return None;
        }

        let lane = slot - store_offset;
        // stp x8, x9：两个标量各 8 字节。
        if address_input >= 2 && size == 8 * address_input {
            let lane_index = (lane / 8) as i32;
            length = if lane_index >= 0 && lane_index < address_input {
                Some(self.dimension_value(candidate.inputs[lane_index as usize]))
            } else {
                None
            };
            return Some(length);
        }

        // str x8：单个标量。
        if address_input == 1 && size <= 8 {
            length = Some(self.dimension_value(candidate.inputs[0]));
            return Some(length);
        }

        // str q0：16 字节整段常量，从镜像里按地址读那一维。
        if address_input == 1
            && size == 16
            && let Some(address) = self.try_rodata_address(candidate.inputs[0], 0)
            && let Some(bytes) = self
                .resolvers
                .constants
                .as_ref()
                .and_then(|reader| reader.try_read(address.wrapping_add(lane as u64), 8))
            && bytes.len() == 8
        {
            let raw = i64::from_le_bytes(bytes[..8].try_into().ok()?);
            length = Some(const_i32_expr(
                raw as i32,
                int32_ty(&candidate.evidence),
                &candidate.evidence,
            ));
        }
        // NOTE(port): 算出来的 q0 分支（C# `SimdElement(candidate.Inputs[0], 64, lane/8, 0)`）
        // 在此略去——Expressions 的 `simd_element` 是模块私有 `&mut self` 方法，
        // 本条链在 Resolution 的 `lower_load(&self)` 口径下只能以 `&self` 运行，
        // 无法调用。略去时该维退成 `load.unknown(sp, off)`（结构不丢）。
        // lead 若把 `simd_element` 提升为 `pub(crate)` 且改 `&self`，在此补回：
        // else if … lane % 8 == 0 && simd_element(…, 64, (lane/8) as i32, 0) is { } element { length = element; }

        Some(length)
    }

    fn dimension_value(&self, id: SsaValueId) -> Arc<SemanticExpression> {
        let value = self.value(id);
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && let Some(length) = SemanticConstants::try_int64(&value)
        {
            return const_i32_expr(length as i32, int32_ty(&value.evidence), &value.evidence);
        }
        value
    }

    /// 这个 SSA 值是不是从只读段按常量地址装进来的（`adrp + ldr q, [x, #off]`）。
    /// 常量先被溅到某个栈槽、再从那里搬到 dims 数组时，顺着「整方法唯一一次写那个槽」再追一跳。
    pub(crate) fn try_rodata_address(&self, id: SsaValueId, depth: i32) -> Option<u64> {
        if depth > 3 {
            return None;
        }
        let load = self.definition(id)?.clone();
        if load.opcode != MachineOpcode::Load {
            return None;
        }
        let address_input = Self::try_attribute_int_static(&load, "addressInput")?;
        if address_input < 0 || (address_input as usize) >= load.inputs.len() {
            return None;
        }

        let displacement = Self::try_attribute_int_static(&load, "displacement").unwrap_or(0);
        let (base_value, total) =
            self.peel_constant_address(load.inputs[address_input as usize], displacement as i64);
        if let Some(page) = self.source.values.get(&base_value)
            && let Some(page_address) = page.constant
        {
            return Some(page_address.wrapping_add(total as u64));
        }

        let base_on_stack = self
            .source
            .values
            .get(&base_value)
            .is_some_and(|page| matches!(&*page.variable, "sp" | "wsp"));
        if !base_on_stack {
            return None;
        }

        let mut spilled: Option<SsaValueId> = None;
        let mut matches = 0;
        for operation in self
            .source
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            let Some(store_address) = Self::try_attribute_int_static(operation, "addressInput")
            else {
                continue;
            };
            if operation.opcode != MachineOpcode::Store
                || store_address != 1
                || (store_address as usize) >= operation.inputs.len()
            {
                continue;
            }
            let Some(store_displacement) =
                Self::try_attribute_int_static(operation, "displacement")
            else {
                continue;
            };
            let (store_base, store_offset) = self.peel_constant_address(
                operation.inputs[store_address as usize],
                store_displacement as i64,
            );
            if store_base == base_value && store_offset == total {
                spilled = Some(operation.inputs[0]);
                matches += 1;
            }
        }

        if matches == 1 {
            spilled.and_then(|source| self.try_rodata_address(source, depth + 1))
        } else {
            None
        }
    }

    /// 分配点带着数组类型的基址表达式。`allocated_array_element` 从分配调用的
    /// 类型槽拿到数组类型，`array_base` 负责判断补类型安不安全——这个值的所有
    /// 使用点都得是常量偏移的元素访问，否则补上去会留下「数组 + 整数」这种写不出来的东西。
    ///
    /// 补不成时返回 null，让调用方留着 intrinsic：不认识比认错好。
    pub(crate) fn allocated_array_base(
        &self,
        id: SsaValueId,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let (array_type, _element) = self.allocated_array_element(id)?;
        let typed = self.array_base(id, &array_type, evidence);
        if ManagedArrayType::is_single_dimensional(&typed.ty) {
            Some(typed)
        } else {
            None
        }
    }

    /// 数组里一个元素占几个字节：引用是一个指针，值类型按未装箱体积，基元按位宽。
    /// 指针宽与 `ManagedArrayType.VectorOffset` 同属 64 位布局，要一致。
    pub(crate) fn element_stride(&self, element: &TypeConstraint) -> Option<i32> {
        match element {
            TypeConstraint::ManagedReference { .. } => Some(ELEMENT_SLOT_BYTES as i32),
            TypeConstraint::ManagedValue { ty: key, .. } => self
                .resolvers
                .fields_adapter()
                .and_then(|lookup| lookup.unboxed_instance_size(key, None)),
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width + 7) / 8),
            TypeConstraint::Float { width, .. } if *width > 0 => Some((*width + 7) / 8),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width + 7) / 8),
                _ => None,
            },
            _ => None,
        }
    }

    /// 这条带移位的加法算出来的地址，是否只被「按元素宽缩放」的访问消费。
    ///
    /// 判据与 `TryLowerArrayElementViaAddress` 逐条同规：移位量决定元素宽，
    /// 取值宽度要与它相等，常量偏移要落在元素区内且按元素宽对齐。三者自洽，那些访问
    /// 就会被认成 `arr[i]`、这条加法在输出里消失；不自洽就说明这不是下标寻址，
    /// 补类型会留下编不过的算术。
    fn shifted_add_feeds_element_access(
        &self,
        add: &SsaOperation,
        operations: &[SsaOperation],
    ) -> bool {
        let Some(shift) = Self::shift_amount(add) else {
            return false;
        };
        let size = 1 << shift;
        let mut consumed = 0;
        for output in add.outputs.iter() {
            for operation in operations.iter() {
                for (index, input) in operation.inputs.iter().enumerate() {
                    if input != output {
                        continue;
                    }
                    consumed += 1;
                    let access_size = Self::try_attribute_int_static(operation, "size");
                    let displacement = Self::try_attribute_int_static(operation, "displacement");
                    if !matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
                        || index as i32
                            != Self::try_attribute_int_static(operation, "addressInput")
                                .unwrap_or(0)
                        || !access_size.is_some_and(|value| value == size)
                        || displacement.is_none_or(|value| {
                            value < ManagedArrayType::VECTOR_OFFSET
                                || (value - ManagedArrayType::VECTOR_OFFSET) % size != 0
                        })
                    {
                        return false;
                    }
                }
            }
        }
        consumed > 0
    }

    /// 元素访问里的数组表达式。所有使用都覆盖得住时补上 `T[]`，让访问渲染成
    /// `arr[i]`；否则保持原样，宁可退回 intrinsic 也不制造类型冲突。
    fn array_base(
        &self,
        id: SsaValueId,
        array_type: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let array = self.value(id);
        if !self.all_uses_are_constant_element_access(id) {
            return array;
        }
        let constraint = TypeConstraint::ManagedReference {
            ty: Some(array_type.clone()),
            evidence: evidence.clone(),
        };
        if matches!(
            array.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            let mut rebuilt = expr_value(&array);
            rebuilt.ty = constraint;
            Arc::new(rebuilt)
        } else {
            array
        }
    }

    fn is_primitive_element(element: &TypeKey) -> bool {
        &*element.namespace == "System" && ELEMENT_PRIMITIVES.contains(&element.name.as_ref())
    }

    /// 这条加法是「某个地址 + 常量」吗；是的话给出那个常量。带移位的下标寻址不算。
    fn constant_addend_of(&self, add: &SsaOperation) -> Option<i64> {
        if add.opcode != MachineOpcode::Add
            || add.inputs.len() != 2
            || Self::shift_amount(add).is_some()
        {
            return None;
        }
        for input in add.inputs.iter() {
            if let Some(value) = self.source.values.get(input)
                && let Some(bits) = value.constant
            {
                return Some(bits as i64);
            }
        }
        None
    }

    /// 沿「地址 + 常量」链往回走，把常量并进偏移。clang 对大偏移会先 add 一个立即数
    /// 再按小偏移访问，两步和一步等价。链长有上限，防病态输入。
    fn peel_constant_address(&self, id: SsaValueId, offset: i64) -> (SsaValueId, i64) {
        let mut current = id;
        let mut total = offset;
        for _depth in 0..4 {
            let definition = match self.definition(current) {
                Some(definition) if definition.opcode == MachineOpcode::Add => definition.clone(),
                _ => return (current, total),
            };
            let Some(addend) = self.constant_addend_of(&definition) else {
                return (current, total);
            };
            let next = definition
                .inputs
                .iter()
                .copied()
                .find(|input| {
                    !self
                        .source
                        .values
                        .get(input)
                        .is_some_and(|value| value.constant.is_some())
                })
                .unwrap_or(SsaValueId(0));
            if next == current {
                return (current, total);
            }
            current = next;
            total += addend;
        }
        (current, total)
    }

    fn allocated_array_element(&self, id: SsaValueId) -> Option<(TypeKey, TypeKey)> {
        let definition = self.definition(id)?.clone();
        self.allocated_array_type(&definition)
    }

    /// 这次调用是不是数组分配，是的话数组与元素类型各是什么。判据只有一条：第一实参是
    /// 数组自己的类型槽。`SZArrayNew(RuntimeClass*, uint32_t)` 这个签名从
    /// 2020.3/metadata 27 到 6000.3/metadata 39 没改过。
    fn allocated_array_type(&self, call: &SsaOperation) -> Option<(TypeKey, TypeKey)> {
        if call.opcode != MachineOpcode::Call || call.inputs.len() < 2 {
            return None;
        }
        let slot_operation = self.definition(call.inputs[0])?.clone();
        let fact = self
            .resolvers
            .metadata_usages
            .as_ref()
            .and_then(|resolver| resolver.resolve_usage(self.source, &slot_operation))?;
        if !fact.can_rewrite() {
            return None;
        }
        let array_type = fact.value.ty.clone()?;
        if ManagedArrayType::rank_of_name(&array_type.name) != 1 {
            return None;
        }
        let suffix = ManagedArrayType::rank_suffix(1);
        let name_len = array_type.name.len();
        if name_len < suffix.len() {
            return None;
        }
        let element_name = &array_type.name[..name_len - suffix.len()];
        let element = TypeKey {
            name: Arc::from(element_name),
            ..array_type.clone()
        };
        Some((array_type, element))
    }

    /// 第一实参是 rank ≥ 2 的数组类型槽：`GenArrayNew`。
    fn rectangular_array_type(&self, call: &SsaOperation) -> Option<(TypeKey, TypeKey, i32)> {
        if call.opcode != MachineOpcode::Call || call.inputs.len() < 2 {
            return None;
        }
        let slot_operation = self.definition(call.inputs[0])?.clone();
        let fact = self
            .resolvers
            .metadata_usages
            .as_ref()
            .and_then(|resolver| resolver.resolve_usage(self.source, &slot_operation))?;
        if !fact.can_rewrite() {
            return None;
        }
        let array_type = fact.value.ty.clone()?;
        let rank = ManagedArrayType::rank_of_name(&array_type.name);
        if rank < 2 {
            return None;
        }
        let suffix = ManagedArrayType::rank_suffix(rank);
        if !array_type.name.ends_with(&suffix) {
            return None;
        }
        let name_len = array_type.name.len();
        let element_name = &array_type.name[..name_len - suffix.len()];
        let element = TypeKey {
            name: Arc::from(element_name),
            ..array_type.clone()
        };
        Some((array_type, element, rank))
    }

    /// 定义某个 SSA 值的操作。数组下标寻址常被拆成"算地址"与"取值"两条指令，认第二条时
    /// 必须回头看第一条带的移位量——那是判定元素宽的唯一依据。
    pub(crate) fn definition(&self, id: SsaValueId) -> Option<&'a SsaOperation> {
        C_LOWER_DEFINITION.time(|| self.definition_inner(id))
    }

    fn definition_inner(&self, id: SsaValueId) -> Option<&'a SsaOperation> {
        if self.definition_positions.borrow().is_none() {
            let mut positions: std::collections::HashMap<SsaValueId, (usize, usize)> =
                std::collections::HashMap::new();
            for (block_position, (_, block)) in self.source.blocks.iter().enumerate() {
                for (op_position, operation) in block.operations.iter().enumerate() {
                    for output in operation.outputs.iter() {
                        positions.entry(*output).or_insert((block_position, op_position));
                    }
                }
            }
            *self.definition_positions.borrow_mut() = Some(positions);
        }
        let guard = self.definition_positions.borrow();
        let &(block_position, op_position) = guard.as_ref()?.get(&id)?;
        let (_, block) = self.source.blocks.get_index(block_position)?;
        block.operations.get(op_position)
    }

    /// 定义某颗值的操作所在的块序（与 `definition_positions` 同一次建表）；没有定义为空。
    pub(crate) fn definition_block_position(&self, id: SsaValueId) -> Option<usize> {
        self.definition(id)?;
        let guard = self.definition_positions.borrow();
        guard
            .as_ref()?
            .get(&id)
            .map(|&(block_position, _)| block_position)
    }

    fn receiver(&self, operation: &SsaOperation) -> Option<Arc<SemanticExpression>> {
        let index = Self::try_attribute_int_static(operation, "addressInput").unwrap_or(0);
        if index >= 0 && (index as usize) < operation.inputs.len() {
            Some(self.value(operation.inputs[index as usize]))
        } else {
            None
        }
    }

    /// `[base, xi, lsl #k]` 里的 k。反汇编文本是这条信息唯一的落点——机器层刻意把带
    /// 移位的寻址留成未建模，正好用它来判定"这是按元素宽缩放的下标寻址"。
    fn shift_amount(operation: &SsaOperation) -> Option<i32> {
        let text = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("operand-text"))?;
        let lower = text.to_lowercase();
        let marker = ", lsl #";
        let (at, length) = match lower.find(marker) {
            Some(found) => (found, marker.len()),
            None => {
                let mut found: Option<(usize, usize)> = None;
                for extend in [", sxtw", ", uxtw"] {
                    let Some(at) = lower.find(extend) else {
                        continue;
                    };
                    // ADD/LDR 的扩展寄存器形式：offset = Extend(Wm) << k（ARM ARM extended register）。
                    // il2cpp 的 int 下标几乎都是 `add x, arr, w, sxtw #k`；不带 #k 时比例为 1。
                    let rest = &lower[(at + extend.len())..];
                    if !rest.starts_with(" #") {
                        let trimmed = rest.trim_start();
                        return if rest.is_empty()
                            || trimmed.is_empty()
                            || !trimmed.as_bytes()[0].is_ascii_digit()
                        {
                            Some(0)
                        } else {
                            None
                        };
                    }
                    found = Some((at, extend.len() + 2));
                    break;
                }
                let (at, length) = found?;
                (at, length)
            }
        };
        let digits = &lower[(at + length)..];
        let end = digits
            .bytes()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if end == 0 {
            return None;
        }
        let shift: i32 = digits[..end].parse().ok()?;
        if (0..=4).contains(&shift) {
            Some(shift)
        } else {
            None
        }
    }

    /// C# `TryAttributeInt`（AllowLeadingSign 解析）。
    /// NOTE(port): 集成改名 `try_attribute_int_static`，与 Expressions 的
    /// 实例门面 `try_attribute_int(&self, …)` 区分（同名异形）。
    pub(crate) fn try_attribute_int_static(operation: &SsaOperation, name: &str) -> Option<i32> {
        let text = operation.attributes.as_ref()?.get(name)?;
        text.parse::<i32>().ok()
    }

    /// C# `TryInput`（Resolution partial 所有）的本地镜像，见文件头 NOTE：
    /// 本文件调用点的 refine 恒为 null，只承担越界检查与取值。
    fn arrays_try_input(
        &self,
        operation: &SsaOperation,
        index: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if index < 0 || (index as usize) >= operation.inputs.len() {
            return None;
        }
        Some(self.value(operation.inputs[index as usize]))
    }

    /// C# `ApplyIndexExtend`（Expressions partial 所有）的本地镜像，见文件头 NOTE。
    fn arrays_apply_index_extend(
        &self,
        operation: &SsaOperation,
        index: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let extend = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("index-extend"))
            .map(|text| text.to_lowercase());
        let Some(extend) = extend.filter(|text| matches!(text.as_str(), "sxtw" | "uxtw")) else {
            return index;
        };
        let signed = extend == "sxtw";
        let signedness = if signed {
            Signedness::Signed
        } else {
            Signedness::Unsigned
        };
        if let TypeConstraint::Integer {
            width,
            signedness: existing,
            ..
        } = &index.ty
            && *width <= 32
            && *existing == signedness
        {
            return index;
        }
        let word_ty = TypeConstraint::Integer {
            width: 32,
            signedness,
            evidence: operation.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let wide_ty = TypeConstraint::Integer {
            width: 64,
            signedness,
            evidence: operation.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let narrowed = if matches!(&index.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
        {
            index
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: index,
                },
                ty: word_ty,
                evidence: operation.evidence.clone(),
            })
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from(if signed { "sign_extend" } else { "zero_extend" }),
                operand: narrowed,
            },
            ty: wide_ty,
            evidence: operation.evidence.clone(),
        })
    }

    /// C# `ByteSize`（Resolution partial 所有）的本地镜像，见文件头 NOTE。
    fn arrays_byte_size(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Integer { width, .. } if *width > 0 => ((*width + 7) / 8).max(1),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => ((*width + 7) / 8).max(1),
                _ => 0,
            },
            TypeConstraint::Float { width, .. } if *width > 0 => ((*width + 7) / 8).max(1),
            _ => 0,
        }
    }
}
