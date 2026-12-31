//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.Expressions.cs`
//! (5357 lines) as an `impl SemanticLoweringSession` block. Only methods defined
//! in that C# partial file are ported here; per the C# split, `LowerLoad` /
//! `LowerStore` / `LowerCall` / `LowerAddress` live in Resolution.cs,
//! `CanonicalPointer` in LinearPointers.cs, the array-element lowerings in
//! Arrays.cs, `WithLoadExtension` / `RedundantNarrowMask` in
//! LoadExtension.cs, and `FoldLaneRead` / `RegisterWiderThanScalar` in
//! LaneBroadcast.cs — those are *called* here (`self.lower_load(…)`,
//! `self.with_load_extension(…)`, …) and must be provided by the sibling Rust
//! partial files / lead core.
//!
//! NOTE(port): the lead core file `semantic_lowering_session.rs` did not exist
//! yet when this file was written. This partial is coded against the agreed
//! core spec: fields per the spec struct, and core-provided methods
//! `value(id) -> Arc<SemanticExpression>`,
//! `value_with_type(id, &TypeConstraint) -> Arc<SemanticExpression>`,
//! `inputs(op) -> Arc<[SemanticExpression]>`,
//! `unknown(op, &str) -> Arc<SemanticExpression>`,
//! `output_type(op) -> TypeConstraint`,
//! `try_attribute_int(op, name) -> Option<i32>`, `access_size(op) -> i32`,
//! `representative(id) -> SsaValueId`, `definition(id) -> Option<&SsaOperation>`,
//! `consumers_of(id)`. All methods here take `&mut self` (the C# session
//! mutates caches such as `_shiftedLanes`); if the core ends up providing its
//! accessors on `&self`, calls from `&mut self` still work.
//!
//! Deviations / assumptions (flagged for the lead at integration):
//! - `EmitResult` (C# Expressions.cs:4410) and `MustEvaluate` (:4702) are also
//!   defined in the C# Expressions partial, but were *not* in this wave's
//!   assigned list nor in the core-provided spec list; omitted here to avoid a
//!   duplicate definition if the core file provides them. Same for
//!   `ValueCore` / `Cache` / `Refine` / `OutputType` / `Inputs` / `Unknown`
//!   (spec maps them to `value` / `value_with_type` / `output_type` /
//!   `inputs` / `unknown`). A thin local `value_core_opt` shim bridges
//!   `ValueCore(id, Option<TypeConstraint>)` call sites.
//! - `CoversLanes` measures the operand size through
//!   `resolvers.abi.try_classify_value_type_return` instead of C#'s
//!   `fields.UnboxedInstanceSize(type, context)` (`resolvers.fields` is an
//!   `IFieldOffsetResolver` in Rust and has no size query; `IInstanceFieldLookup`
//!   does, but it is not reachable from `SemanticResolverSet`). If the core
//!   exposes an `IInstanceFieldLookup`, switch to it.
//! - `WideFieldLane`'s static-field branch needs `IStaticFieldLookup`, which
//!   likewise is not part of `SemanticResolverSet`; that branch returns `None`
//!   here (documented divergence, falls back to the generic lane read).
//! - `shifted_lanes` cache key: spec types the map as
//!   `IndexMap<usize, Option<Arc<…>>>`; keyed here by `source_operation.0`.
//!   C# keys by operation reference identity.
//! - Trace-only branches (`IL2CPP_TRACE_LANE` / `IL2CPP_TRACE_LANEMEMBER` /
//!   `IL2CPP_TRACE_SIMDELEMENT` env-gated `Console.Error.WriteLine`) are
//!   omitted; they never affect the returned expression.
//! - `ProposalVerifier.WidthOf(type)` (byte width of a type) is approximated
//!   locally by `type_byte_width` (integer/float width / 8, enum underlying,
//!   managed value via ABI size when available, else 0).

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ConstValue, MachineOpcode, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, Signedness, SsaOperation,
    SsaValueId, TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::instance_offset_fields::InstanceOffsetFields;
use super::late_hfa_return_element_folding::LateHfaReturnElementFolding;
use super::late_second_return_lane_folding::LateSecondReturnLaneFolding;
use super::load_unknown_trace::LoadUnknownTrace;
use super::register_lanes::RegisterLanes;
use super::semantic_constants::SemanticConstants;
use super::semantic_lowering_session::SemanticLoweringSession;
use super::semantic_lowering_session::is_void_type;
use super::semantic_resolvers::{
    MetadataUsageKind, SemanticConstantValue, is_two_register_aggregate,
};
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::simd_byte_shuffle_folding::VectorFormatEvidence;
use super::wide_access_evidence::WideAccessEvidence;
use super::writeback_folding::ADDRESS_WRITEBACK;
use crate::analysis::origins::origin_scope::OriginScope;

// ---------------------------------------------------------------------------
// Small constructors / attribute helpers (mirror the C# record constructions).
// ---------------------------------------------------------------------------

fn int_ty(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn float_ty(width: i32, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Float {
        width,
        evidence: evidence.clone(),
    }
}

fn expr(
    kind: SemanticExpressionKind,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind,
        ty,
        evidence: evidence.clone(),
    })
}

fn const_i64(value: i64, ty: TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    expr(
        SemanticExpressionKind::Constant {
            value: ConstValue::I64(value),
            written_to_register: false,
        },
        ty,
        evidence,
    )
}

/// C# `new SemanticExpression.Constant(0UL, type, evidence)` — the value is the
/// ulong zero even when `ty` is a float type (lane-fill basis).
fn const_zero_u64(ty: TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    expr(
        SemanticExpressionKind::Constant {
            value: ConstValue::U64(0),
            written_to_register: false,
        },
        ty,
        evidence,
    )
}

fn binary_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    expr(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence,
    )
}

fn unary_expr(
    operator: &str,
    operand: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    expr(
        SemanticExpressionKind::Unary {
            operator: Arc::from(operator),
            operand,
        },
        ty,
        evidence,
    )
}

fn intrinsic_expr(
    name: &str,
    arguments: Vec<Arc<SemanticExpression>>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
    access_width: i32,
) -> Arc<SemanticExpression> {
    expr(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(name),
            arguments: Arc::from(
                arguments
                    .into_iter()
                    .map(|arg| (*arg).clone())
                    .collect::<Vec<_>>(),
            ),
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
        evidence,
    )
}

fn attr<'a>(operation: &'a SsaOperation, name: &str) -> Option<&'a str> {
    operation
        .attributes
        .as_ref()
        .and_then(|attrs| attrs.get(name))
        .map(|value| value.as_ref())
}

fn attr_string(operation: &SsaOperation, name: &str) -> Option<String> {
    attr(operation, name).map(str::to_string)
}

fn attr_contains_key(operation: &SsaOperation, name: &str) -> bool {
    operation
        .attributes
        .as_ref()
        .is_some_and(|attrs| attrs.contains_key(name))
}

fn parse_attr_int(operation: &SsaOperation, name: &str) -> Option<i32> {
    attr(operation, name).and_then(|text| text.trim().parse::<i32>().ok())
}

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

/// Byte width of a type (local stand-in for `ProposalVerifier.WidthOf`).
fn type_byte_width(ty: &TypeConstraint) -> i32 {
    match ty {
        TypeConstraint::Integer { width, .. } if *width > 0 => (*width + 7) / 8,
        TypeConstraint::Float { width, .. } if *width > 0 => (*width + 7) / 8,
        TypeConstraint::Enum { underlying, .. } => type_byte_width(underlying),
        TypeConstraint::Unknown { .. } => 0,
        _ => 0,
    }
}

pub(crate) static C_LOWER_VALUE: crate::prof::Counter = crate::prof::Counter::new("lower.value_core");
pub(crate) static C_LOWER_KILLED: crate::prof::Counter = crate::prof::Counter::new("lower.killed_by");

impl SemanticLoweringSession<'_> {
    /// `ValueCore(id, preferred)` 的桥：`preferred` 有则 `value_with_type`，否则 `value`。
    fn value_core_opt(
        &mut self,
        id: SsaValueId,
        preferred: Option<&TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        match preferred {
            Some(ty) => self.value_with_type(id, ty),
            None => self.value(id),
        }
    }

    /// C# `Intrinsic(operation, name)`: inputs lowered, output typed,
    /// load access width recorded on loads (Expressions.cs:3466).
    fn intrinsic(&mut self, operation: &SsaOperation, name: &str) -> Arc<SemanticExpression> {
        self.intrinsic_with_evidence(operation, Arc::from(name), None)
    }

    /// C# `Intrinsic(operation, name, evidence = null)` 的核心实现
    /// （Expressions.cs:3466）：实参 = `Inputs`，类型 = `OutputType`，证据 =
    /// 操作证据（有附加证据时并集），Load 时记访问宽度。Resolution 家族的
    /// 调用点传 `Option<&EvidenceSet>`，走此一处实现。
    pub(crate) fn intrinsic_with_evidence(
        &mut self,
        operation: &SsaOperation,
        name: Arc<str>,
        extra: Option<&EvidenceSet>,
    ) -> Arc<SemanticExpression> {
        let access_width = if operation.opcode == MachineOpcode::Load {
            self.access_size(operation)
        } else {
            0
        };
        let arguments: Vec<Arc<SemanticExpression>> = self
            .inputs(operation)
            .iter()
            .map(|arg| Arc::new(arg.clone()))
            .collect();
        let ty = self.output_type(operation);
        let evidence = match extra {
            Some(extra) => operation.evidence.union(extra),
            None => operation.evidence.clone(),
        };
        intrinsic_expr(&name, arguments, ty, &evidence, access_width)
    }

    /// C# `LowerPhi` (Expressions.cs:3482): `ssa.phi[b1,b2,…]` over inputs
    /// ordered by predecessor block id.
    fn lower_phi(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let mut phi_inputs: Vec<_> = operation.phi_inputs.iter().collect();
        phi_inputs.sort_by_key(|input| input.predecessor.0);
        let predecessors = phi_inputs
            .iter()
            .map(|input| format!("b{}", input.predecessor.0))
            .collect::<Vec<_>>()
            .join(",");
        let arguments: Vec<Arc<SemanticExpression>> = phi_inputs
            .iter()
            .map(|input| self.value(input.value))
            .collect();
        let ty = self.output_type(operation);
        intrinsic_expr(
            &format!("ssa.phi[{predecessors}]"),
            arguments,
            ty,
            &operation.evidence,
            0,
        )
    }

    pub(crate) fn lower_expression(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if crate::cached_env!("IL2CPP_TRACE_LOWER_PROGRESS").is_some() {
            eprintln!("[lower-op {:?}]", operation.opcode);
        }
        if Self::has_unmodeled_modifier(operation) {
            // 带移位的寻址里藏着数组下标访问，先认它。
            // 数据运算上的移位寄存器操作数（add xd, xn, xm, lsl #k）不是未建模：
            // ARM64 就是 xn + (xm << k)，丢掉移位会把 q*5 收成 q+q。
            if let Some(element) = self.try_lower_array_element(operation) {
                return element;
            }
            if let Some(shifted) = self.try_lower_shifted_register(operation) {
                return shifted;
            }
            if let Some(compared) = self.try_lower_modified_compare(operation) {
                return compared;
            }
            // 带 sxtw/lsl 的 ldr 不是未建模：基址 + (下标 << 比例) 就是表项/数组元素。
            // 丢掉移位会把 4 字节表收成「按下标字节去读」。
            if let Some(indexed) = self.try_lower_indexed_load(operation) {
                return indexed;
            }
            let mnemonic = attr(operation, "mnemonic").unwrap_or("unknown");
            let name = format!(
                "arm64.{}",
                format!("{}{}", mnemonic, Self::modifier_suffix(mnemonic, operation))
            );
            return self.intrinsic(operation, &name);
        }

        if matches!(
            operation.opcode,
            MachineOpcode::Add | MachineOpcode::Subtract
        ) && let Some(canonical) = self.canonical_pointer(operation)
        {
            return canonical;
        }

        match operation.opcode {
            MachineOpcode::Copy => self.lower_copy(operation),
            MachineOpcode::Add => self.binary(operation, "+"),
            MachineOpcode::Subtract => self.lower_subtract(operation),
            MachineOpcode::Multiply => self.lower_multiply(operation),
            MachineOpcode::SignedDivide => self.binary(operation, "/"),
            MachineOpcode::UnsignedDivide => self.binary(operation, "/u"),
            MachineOpcode::And => self.logical(operation, "&"),
            MachineOpcode::Or => self.logical(operation, "|"),
            MachineOpcode::Xor => self.logical(operation, "^"),
            MachineOpcode::ShiftLeft => self.binary(operation, "<<"),
            MachineOpcode::LogicalShiftRight => self.binary(operation, ">>u"),
            MachineOpcode::ArithmeticShiftRight => self.binary(operation, ">>"),
            MachineOpcode::FloatAdd => self.binary(operation, "+f"),
            MachineOpcode::FloatSubtract => self.binary(operation, "-f"),
            MachineOpcode::FloatNegate => self.lower_float_negate(operation),
            MachineOpcode::FloatMultiply => self.lower_float_multiply(operation),
            MachineOpcode::FloatDivide => self.binary(operation, "/f"),
            MachineOpcode::Compare => self.lower_integer_compare(operation),
            MachineOpcode::FloatCompare => self.lower_float_compare(operation),
            MachineOpcode::SignExtend => self.lower_extend(operation, "sign_extend"),
            MachineOpcode::ZeroExtend => self.lower_extend(operation, "zero_extend"),
            MachineOpcode::Truncate => self.unary(operation, "truncate"),
            MachineOpcode::BitCast => self.lower_bit_cast(operation),
            MachineOpcode::FloatConvert => self.lower_float_convert(operation),
            MachineOpcode::Piece => self.lower_piece(operation),
            MachineOpcode::Subpiece => self.lower_subpiece(operation),
            MachineOpcode::Select => self.lower_select(operation),
            MachineOpcode::Phi => self.lower_phi(operation),
            MachineOpcode::Address => self.lower_address(operation),
            MachineOpcode::Load => {
                let loaded = self.lower_load(operation);
                let loaded = self.with_load_extension(operation, loaded);
                self.wrap_vector_splat(operation, loaded)
            }
            MachineOpcode::Opaque => self.lower_opaque(operation),
            opcode => self.unknown(operation, &format!("未支持的 SSA 操作 {opcode:?}")),
        }
    }

    /// <c>ccmp</c> 与 <c>fccmp</c> 同一形状：条件成立则比较，否则把 NZCV 立即数写进标志。
    /// 写成 <c>select(cond, compare, nzcv)</c>，后面的 <c>cset</c> 收成 <c>&amp;&amp;</c> / <c>||</c>。
    fn lower_integer_compare(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if let Some(nzcv) = parse_attr_int(operation, "nzcv-immediate").map(i64::from)
            && operation.inputs.len() >= 3
        {
            let evidence = operation.evidence.clone();
            let flags = self.value(operation.inputs[0]);
            let raw_left = self.value(operation.inputs[1]);
            let raw_right = self.value(operation.inputs[2]);
            let (left, right) = self.compare_operands(operation, raw_left, raw_right);
            let code = attr_string(operation, "condition");
            let compare = binary_expr(
                "compare",
                left,
                right,
                self.output_type(operation),
                &evidence,
            );
            let condition = match code {
                Some(code) if !code.is_empty() => intrinsic_expr(
                    &format!("arm64.condition.{code}"),
                    vec![flags],
                    int_ty(1, Signedness::Unsigned, &evidence),
                    &evidence,
                    0,
                ),
                _ => flags,
            };
            return intrinsic_expr(
                "ssa.select",
                vec![
                    condition,
                    compare,
                    const_i64(nzcv, int_ty(4, Signedness::Unsigned, &evidence), &evidence),
                ],
                self.output_type(operation),
                &evidence,
                0,
            );
        }
        self.binary(operation, "compare")
    }

    /// <c>fccmp</c> 是带条件的 <c>fcmp</c>：成立则比较两个浮点，否则把 4 位 NZCV
    /// 立即数写进标志。写成 <c>select(cond, compare.f, nzcv)</c>，后面的
    /// <c>cset</c> 才能折成 <c>&amp;&amp;</c> / <c>||</c>。
    fn lower_float_compare(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if let Some(nzcv) = parse_attr_int(operation, "nzcv-immediate").map(i64::from)
            && operation.inputs.len() >= 3
        {
            let evidence = operation.evidence.clone();
            let float_width = if self.float_source_width(operation) == Some(64) {
                64
            } else {
                32
            };
            let float_type = float_ty(float_width, &evidence);
            let flags = self.value(operation.inputs[0]);
            let left = self.value_with_type(operation.inputs[1], &float_type);
            let right = self.value_with_type(operation.inputs[2], &float_type);
            let code = attr_string(operation, "condition");
            let compare = binary_expr(
                "compare.f",
                left,
                right,
                self.output_type(operation),
                &evidence,
            );
            let condition = match code {
                Some(code) if !code.is_empty() => intrinsic_expr(
                    &format!("arm64.condition.{code}"),
                    vec![flags],
                    int_ty(1, Signedness::Unsigned, &evidence),
                    &evidence,
                    0,
                ),
                _ => flags,
            };
            return intrinsic_expr(
                "ssa.select",
                vec![
                    condition,
                    compare,
                    const_i64(nzcv, int_ty(4, Signedness::Unsigned, &evidence), &evidence),
                ],
                self.output_type(operation),
                &evidence,
                0,
            );
        }
        self.binary(operation, "compare.f")
    }

    /// 条件选择。条件码在属性里，标志值在输入 0——只把标志当条件是错的：<c>cset w0, eq</c>
    /// 会被读成"标志非零"，正好与 <c>eq</c> 相反。按分支那套写成 <c>arm64.condition.eq(flags)</c>，
    /// ConditionCodeFolding 随后会把它折回 <c>a == b</c>。
    fn lower_select(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if operation.inputs.len() < 3 {
            return self.intrinsic(operation, "ssa.select");
        }
        let evidence = operation.evidence.clone();
        let flags = self.value(operation.inputs[0]);
        let code = attr_string(operation, "condition");
        let mut true_branch = self.value(operation.inputs[1]);
        let mut false_branch = self.value(operation.inputs[2]);
        if self.implicit_zero_extend_32_to_64()
            && self.operation_bits(operation) == 64
            && self.writes_general_purpose_register(operation)
        {
            true_branch =
                self.zero_extend_32bit_register_write(operation.inputs[1], true_branch, &evidence);
            false_branch =
                self.zero_extend_32bit_register_write(operation.inputs[2], false_branch, &evidence);
        }
        let condition = match code {
            Some(code) if !code.is_empty() => intrinsic_expr(
                &format!("arm64.condition.{code}"),
                vec![flags],
                int_ty(1, Signedness::Unsigned, &evidence),
                &evidence,
                0,
            ),
            _ => flags,
        };
        let true_branch = Self::transformed(operation, "true-transform", true_branch);
        let false_branch = Self::transformed(operation, "false-transform", false_branch);
        intrinsic_expr(
            "ssa.select",
            vec![condition, true_branch, false_branch],
            self.output_type(operation),
            &evidence,
            0,
        )
    }

    /// <c>csinc</c> 一族在某一侧多做的那一步：加一、按位取反、取负。
    fn transformed(
        operation: &SsaOperation,
        attribute: &str,
        value: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let Some(kind) = attr(operation, attribute).filter(|k| !k.is_empty()) else {
            return value;
        };
        let ty = if matches!(value.ty, TypeConstraint::Integer { .. }) {
            value.ty.clone()
        } else {
            int_ty(64, Signedness::Signed, &value.evidence)
        };
        match kind {
            "increment" => binary_expr(
                "+",
                value.clone(),
                const_i64(1, ty.clone(), &value.evidence),
                ty,
                &value.evidence,
            ),
            // csinv 的 wzr 臂：常数直接算出来，`c ? x : ~0` 就是 `c ? x : -1`。
            "invert" if matches!(value.kind, SemanticExpressionKind::Constant { .. }) => {
                match SemanticConstants::try_int64(&value) {
                    Some(bits) => {
                        // C#：32 位宽取 `(int)~bits`（截断到 32 位再符号扩展进常量），其余 `~bits`。
                        let folded = if matches!(&ty, TypeConstraint::Integer { width: 32, .. }) {
                            i64::from(!(bits as i32))
                        } else {
                            !bits
                        };
                        const_i64(folded, ty, &value.evidence)
                    }
                    None => unary_expr("~", value.clone(), ty, &value.evidence.clone()),
                }
            }
            "invert" => unary_expr("~", value.clone(), ty, &value.evidence.clone()),
            "negate" => unary_expr("-", value.clone(), ty, &value.evidence.clone()),
            _ => value,
        }
    }

    /// <c>dup</c> / <c>movi</c> / <c>mvni</c> / <c>ld1r</c> 的多通道结果。标量上下文后来还能剥回这一条，
    /// 整寄存器存储则是每一条 lane 都是同一个数。
    pub(crate) fn wrap_vector_splat(
        &mut self,
        operation: &SsaOperation,
        scalar: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if attr(operation, "vector-splat") == Some("true")
            && let Some(lanes) = parse_attr_int(operation, "simd-lanes")
            && matches!(lanes, 2 | 4 | 8 | 16)
        {
            // 元素宽优先取提升期写明的 element-width（ld1r），否则按排列记（`movi v0.2s, #5` 是 4、`movi v0.4h, #1` 是 2、`movi v0.8b, #1` 是 1、`fmov v0.2d, #1.0` 是 8）。
            let element_bytes = match parse_attr_int(operation, "element-width") {
                Some(bits) if matches!(bits, 8 | 16 | 32 | 64) => bits / 8,
                _ => {
                    match VectorFormatEvidence::parse(attr(operation, "operand-text").unwrap_or(""))
                    {
                        Some((bytes, _)) if matches!(bytes, 1 | 2 | 4 | 8) => bytes,
                        _ => 0,
                    }
                }
            };
            // 8 / 16 条 lane 只有 8、16 位元素：没有排列就说不清总宽。
            if element_bytes > 0 || matches!(lanes, 2 | 4) {
                // 寄存器总宽 = lane 数 × 元素宽；没有排列时按 32 位元素（2 条是 d、4 条是 q）。
                let total_bits = if element_bytes > 0 {
                    lanes * element_bytes * 8
                } else if lanes == 2 {
                    64
                } else {
                    128
                };
                // 8 / 16 / 64 位整数元素的广播（`movi v0.8b, #1` / `dup v0.2d, x10`）不是浮点向量：定成整数。
                let ty = if matches!(element_bytes, 1 | 2 | 8)
                    && !matches!(scalar.ty, TypeConstraint::Float { .. })
                {
                    int_ty(total_bits, Signedness::Unknown, &operation.evidence)
                } else {
                    float_ty(total_bits, &operation.evidence)
                };
                return intrinsic_expr(
                    "arm64.lane_splat",
                    vec![scalar],
                    ty,
                    &operation.evidence,
                    element_bytes,
                );
            }
        }
        scalar
    }

    fn lower_copy(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if attr(operation, "vector-splat") == Some("true") && !operation.inputs.is_empty() {
            let preferred = Self::float_immediate_type(operation);
            let scalar = self.value_core_opt(operation.inputs[0], preferred.as_ref());
            let wrapped = self.wrap_vector_splat(operation, scalar.clone());
            if !Arc::ptr_eq(&wrapped, &scalar) {
                return wrapped;
            }
        }

        // ARM64（ARM ARM C1.2.4）：`mov wD, wN` 写 32 位通用寄存器会截断 64 位源值并把高 32 位清零；
        // 当 CopyPropagationPass 为下游 64 位消费者（如 `lsr x0, x0, #1`）保留这条 `mov w` 时，
        // 降层必须显式保留 `(ulong)(uint)v`，绝不能退化成无操作拷贝丢掉高 32 位清零语义。
        if self.implicit_zero_extend_32_to_64()
            && self.pointer_bits() == 64
            && operation.inputs.len() == 1
            && operation.outputs.len() == 1
            && let Some(op_text) = attr(operation, "operand-text")
                .map(str::trim_start)
                .filter(|t| !t.is_empty())
            && self.try_get_operand_register_width(Some(op_text)) == Some(32)
            && let Some(src_ssa) = self.source.values.get(&operation.inputs[0])
            && !self.is_vector_or_float_register(&src_ssa.variable)
            && !src_ssa.variable.starts_with('v')
            && src_ssa.constant.is_none()
            && self
                .definition(operation.inputs[0])
                .is_none_or(|src_def| self.operation_bits(src_def) != 32)
        {
            let raw = self.unary_input(operation, "copy");
            if matches!(&raw.ty, TypeConstraint::Integer { width: 64, .. })
                && self.has_64bit_register_consumer(operation.outputs[0])
            {
                let evidence = operation.evidence.clone();
                let u32_ty = int_ty(32, Signedness::Unsigned, &evidence);
                let u64_ty = int_ty(64, Signedness::Unsigned, &evidence);
                return unary_expr(
                    "zero_extend",
                    unary_expr("cast", raw, u32_ty, &evidence),
                    u64_ty,
                    &evidence,
                );
            }
            return raw;
        }

        self.unary_input(operation, "copy")
    }

    fn has_64bit_register_consumer(&mut self, value: SsaValueId) -> bool {
        let mut visited: HashSet<SsaValueId> = HashSet::from([value]);
        let mut worklist: VecDeque<SsaValueId> = VecDeque::from([value]);
        // 直接遍历源块（只读），不复制整份操作表。
        let source = self.source;
        while let Some(current) = worklist.pop_front() {
            {
                for op in source
                    .blocks
                    .values()
                    .flat_map(|block| block.operations.iter())
                {
                    if op.opcode == MachineOpcode::Phi {
                        if op.phi_inputs.iter().any(|phi| phi.value == current)
                            && op.outputs.len() == 1
                            && visited.insert(op.outputs[0])
                        {
                            worklist.push_back(op.outputs[0]);
                        }
                        continue;
                    }
                    if !op.inputs.contains(&current) {
                        continue;
                    }
                    if self.operation_bits(op) == 64 {
                        return true;
                    }
                    // `str w9, [x8]` / `ldr w9, [x8]` 的地址/64 位下标基址消费 64 位寄存器。
                    if matches!(op.opcode, MachineOpcode::Load | MachineOpcode::Store) {
                        if let Some(addr_idx) = self.try_attribute_int(op, "addressInput")
                            && addr_idx >= 0
                            && (addr_idx as usize) < op.inputs.len()
                            && op.inputs[addr_idx as usize] == current
                        {
                            return true;
                        }
                        if let Some(idx_pos) = self.try_attribute_int(op, "indexInput")
                            && idx_pos >= 0
                            && (idx_pos as usize) < op.inputs.len()
                            && op.inputs[idx_pos as usize] == current
                        {
                            let op_text = attr(op, "operand-text").unwrap_or("");
                            if !op_text.to_ascii_lowercase().contains("sxtw")
                                && !op_text.to_ascii_lowercase().contains("uxtw")
                            {
                                return true;
                            }
                        }
                    }
                    // `fmov d0, x8` 消费 64 位 GPR。
                    if matches!(op.opcode, MachineOpcode::Copy | MachineOpcode::BitCast)
                        && let Some(move_text) = attr(op, "operand-text").filter(|t| !t.is_empty())
                        && let Some(comma) = move_text.find(',')
                        && comma > 0
                    {
                        let dst = move_text[..comma].trim_start();
                        let src = move_text[comma + 1..].trim_start();
                        if !dst.is_empty()
                            && !src.is_empty()
                            && matches!(dst.chars().next(), Some('d' | 'D'))
                            && matches!(src.chars().next(), Some('x' | 'X'))
                        {
                            return true;
                        }
                    }
                    if op.opcode == MachineOpcode::Return
                        && matches!(
                            &self.method_model.return_type,
                            TypeConstraint::Integer { width: 64, .. }
                        )
                    {
                        return true;
                    }
                    if matches!(op.opcode, MachineOpcode::Call | MachineOpcode::TailCall) {
                        let resolved = self.resolved_call(op);
                        if let Some(fact) = resolved.filter(|fact| fact.can_rewrite()) {
                            let binding = &fact.value;
                            let arg_idx = op.inputs.iter().position(|input| *input == current);
                            let param_pos = arg_idx.and_then(|idx| {
                                binding
                                    .argument_input_indices
                                    .iter()
                                    .position(|mapped| *mapped == idx as i32)
                            });
                            if let Some(param_pos) = param_pos
                                && param_pos < binding.parameter_types.len()
                                && matches!(
                                    &binding.parameter_types[param_pos],
                                    TypeConstraint::Integer { width: 64, .. }
                                )
                            {
                                return true;
                            }
                        } else if let Some(call_arg_val) = self.source.values.get(&current)
                            && (self.is_canonical_argument_register(&call_arg_val.variable)
                                || (call_arg_val.variable.len() >= 2
                                    && matches!(
                                        call_arg_val.variable.chars().next(),
                                        Some('x' | 'w')
                                    )
                                    && call_arg_val.variable[1..]
                                        .parse::<i32>()
                                        .ok()
                                        .is_some_and(|gpr| (0..=7).contains(&gpr))))
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn unary_input(&mut self, operation: &SsaOperation, fallback: &str) -> Arc<SemanticExpression> {
        if operation.inputs.len() != 1 {
            return self.intrinsic(operation, fallback);
        }
        let preferred = Self::float_immediate_type(operation);
        let value = self.value_core_opt(operation.inputs[0], preferred.as_ref());
        // `fmov w8, s0` 从逐 lane 的整数向量（`fcvtzs v0.2s`、`add v0.2s`）或整条重读的溅出值里取低位 lane 进整数寄存器：
        // 那条 lane 是 int，不按 float 定型——否则后面的 `scvtf s8, w8` 成了 float 到 float，`(float)(int)x` 被当成恒等并掉。
        if self.is_lane_vector_scalar_view(operation, 0) {
            let lane = self.compound_lane(value.clone(), 0, &operation.evidence, 4);
            let output_int = match self.output_type(operation) {
                ty @ TypeConstraint::Integer { width: 32, .. } => Some(ty),
                _ => None,
            };
            let input_def_is_load = self
                .definition(operation.inputs[0])
                .is_some_and(|def| def.opcode == MachineOpcode::Load);
            if let Some(integer) = output_int
                && matches!(&lane.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
                && (matches!(value.ty, TypeConstraint::Integer { .. })
                    || self.is_integer_lane_vector(operation.inputs[0])
                    || input_def_is_load)
            {
                return Arc::new(SemanticExpression {
                    kind: lane.kind.clone(),
                    ty: integer,
                    evidence: lane.evidence.clone(),
                });
            }
            return lane;
        }

        // `fmov s0, w1` 只搬 w1——低 32 位。x1 里若是更宽的值（按两枚寄存器传的结构体的前 8 字节、
        // 一次 8 字节读），搬进来的是它的第 0 条 32 位 lane，不是整颗值。
        if matches!(preferred, Some(TypeConstraint::Float { width: 32, .. }))
            && !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && Self::wider_than_four_bytes(&value.ty)
            && !self.narrow_at_every_definition(operation.inputs[0])
        {
            return self.compound_lane(value, 0, &operation.evidence, 4);
        }

        // `mov w8, w21` 截断 64 位整数并清零高 32 位：保留显式 32 位截断，供后续 64 位消费或零扩展识别。
        if preferred.is_none()
            && self.operation_bits(operation) == 32
            && !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width > 32)
        {
            let narrow = match self.output_type(operation) {
                ty @ TypeConstraint::Integer { width, .. } if width <= 32 => ty,
                _ => int_ty(32, Signedness::Unsigned, &operation.evidence),
            };
            return unary_expr("truncate", value, narrow, &operation.evidence);
        }

        value
    }

    fn wider_than_four_bytes(ty: &TypeConstraint) -> bool {
        matches!(ty,
            TypeConstraint::Integer { width, .. } if *width > 32)
            || matches!(ty, TypeConstraint::Float { width, .. } if *width > 32)
            || matches!(ty, TypeConstraint::ManagedValue { .. })
    }

    /// 到达这一读的每个机器定义写的都不超过 4 字节（<c>fmin s0, …</c>、<c>fcsel s0, …</c>、<c>ldr w8</c>、返回 float 的调用）：
    /// 低 32 位就是这颗值本身。φ 把同一寄存器上别处更宽的定义并进来时，合并出来的类型会被拉宽，那不是这一读的宽度。
    /// （C# 经 PhiWeb.All：相等网里每个来源满足谓词。本移植按 φ/copy 链重建相等网。）
    fn narrow_at_every_definition(&mut self, id: SsaValueId) -> bool {
        let sources = self.phi_web_sources(id);
        sources.iter().all(|source| {
            let Some(value) = self.source.values.get(source) else {
                return false;
            };
            if value.constant == Some(0) {
                return true;
            }
            let def = self.definition(*source);
            let narrow_value = (1..=32).contains(&value.width);
            let narrow_typed = type_byte_width(&self.value(*source).ty) > 0
                && type_byte_width(&self.value(*source).ty) <= 4;
            def.is_some() && (narrow_value || narrow_typed)
        })
    }

    /// 值的相等网（C# PhiWeb.Sources）：φ 输入与单输入 copy 的传递闭包。
    fn phi_web_sources(&mut self, id: SsaValueId) -> Vec<SsaValueId> {
        let mut seen: HashSet<SsaValueId> = HashSet::from([id]);
        let mut queue: VecDeque<SsaValueId> = VecDeque::from([id]);
        let mut sources = vec![id];
        while let Some(current) = queue.pop_front() {
            let Some(def) = self.definition(current).cloned() else {
                continue;
            };
            let mut next_inputs: Vec<SsaValueId> = Vec::new();
            if def.opcode == MachineOpcode::Phi {
                next_inputs.extend(def.phi_inputs.iter().map(|phi| phi.value));
            } else if def.opcode == MachineOpcode::Copy && def.inputs.len() == 1 {
                next_inputs.push(def.inputs[0]);
            }
            let _ = &def;
            for next in next_inputs {
                if seen.insert(next) {
                    sources.push(next);
                    queue.push_back(next);
                }
            }
        }
        sources
    }

    /// <c>fmov</c> 搬进寄存器的位串是浮点编码，只有提升那一层知道；不在这里说清楚，
    /// <c>1f</c> 就会写成 <c>1065353216</c>。
    fn float_immediate_type(operation: &SsaOperation) -> Option<TypeConstraint> {
        let bits = parse_attr_int(operation, "float-immediate")?;
        let width = if bits <= 16 {
            16
        } else if bits <= 32 {
            32
        } else {
            64
        };
        Some(float_ty(width, &operation.evidence))
    }

    /// IEEE 754 <c>fneg</c> 精确符号位翻转：标量发成一元 <c>-x</c>，向量（.2s/.4s/.2d）按真实元素宽逐 lane 发成一元 <c>-lane</c>。
    fn lower_float_negate(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if operation.inputs.len() != 1 {
            return self.intrinsic(operation, "ssa.floatnegate");
        }
        if let Some(lanes) = Self::try_simd_lane_count(operation).filter(|lanes| *lanes > 1) {
            let evidence = operation.evidence.clone();
            let element_bytes = if Self::try_element_bytes(operation) == Some(8) {
                8
            } else {
                4
            };
            let element_bits = element_bytes * 8;
            let scalar = float_ty(element_bits, &evidence);
            let source = self.value(operation.inputs[0]);
            let mut packed = if self.covers_lanes(&source, lanes, element_bytes) {
                source.clone()
            } else {
                const_zero_u64(float_ty(lanes * element_bits, &evidence), &evidence)
            };
            for lane in 0..lanes {
                let lane_expr = Self::typed_lane(
                    self.compound_lane(source.clone(), lane, &evidence, element_bytes),
                    element_bytes,
                );
                let negated = unary_expr("-", lane_expr, scalar.clone(), &evidence);
                packed = Self::insert_lane(
                    packed,
                    lane,
                    negated,
                    &evidence,
                    if element_bytes == 8 { 8 } else { 0 },
                );
            }
            return packed;
        }

        let operand_type = match self.output_type(operation) {
            ty @ TypeConstraint::Float { .. } => Some(ty),
            _ => None,
        };
        let operand = self.lane_input(operation, 0, operand_type.as_ref());
        unary_expr(
            "-",
            operand,
            self.output_type(operation),
            &operation.evidence,
        )
    }

    fn try_element_bytes(operation: &SsaOperation) -> Option<i32> {
        if let Some(bits) =
            parse_attr_int(operation, "element-width").filter(|b| matches!(b, 8 | 16 | 32 | 64))
        {
            return Some(bits / 8);
        }
        VectorFormatEvidence::parse(attr(operation, "operand-text").unwrap_or(""))
            .map(|(bytes, _)| bytes)
    }

    /// <c>fnmul Sd, Sn, Sm</c> 计算 <c>-(Sn * Sm)</c>（ARM ARM C7.2.155），不能直接落成 <c>Sn * Sm</c> 丢弃负号。
    fn lower_float_multiply(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let product = self.binary(operation, "*f");
        if attr(operation, "mnemonic") == Some("fnmul") {
            let ty = product.ty.clone();
            return unary_expr("-", product, ty, &operation.evidence);
        }
        product
    }

    /// 带舍入模式的标量浮点转整数（<c>fcvtms/u</c>、<c>fcvtps/u</c>、<c>fcvtns/u</c>、<c>fcvtas/u</c>）
    /// 不能压成截断向零的 <c>float_convert</c>；按 <c>arm64.&lt;mnemonic&gt;</c> 保留完整舍入与符号语义。
    fn lower_float_convert(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let mnemonic = attr_string(operation, "mnemonic");
        if operation.inputs.len() == 1
            && !attr_contains_key(operation, "simd-lanes")
            && mnemonic.as_deref().is_some_and(|m| {
                matches!(
                    m,
                    "fcvtms"
                        | "fcvtmu"
                        | "fcvtps"
                        | "fcvtpu"
                        | "fcvtns"
                        | "fcvtnu"
                        | "fcvtas"
                        | "fcvtau"
                )
            })
        {
            let argument = self.value(operation.inputs[0]);
            let ty = self.output_type(operation);
            return intrinsic_expr(
                &format!("arm64.{}", mnemonic.unwrap()),
                vec![argument],
                ty,
                &operation.evidence,
                0,
            );
        }
        self.unary(operation, "float_convert")
    }

    /// C# `LowerBitCast`：向量寄存器里 `float-to-int` 的位转换直接取第 0 条整数 lane，
    /// 有符号性变化时补一层 `cast`。
    fn lower_bit_cast(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if operation.inputs.len() == 1
            && operation.outputs.len() == 1
            && attr(operation, "bitcast-kind") == Some("float-to-int")
            && self.in_vector_register(&[operation.inputs[0]])
        {
            let out_type = self.output_type(operation);
            let out_bits = match &out_type {
                TypeConstraint::Integer { width, .. } => *width,
                _ => self
                    .source
                    .values
                    .get(&operation.outputs[0])
                    .map(|out_val| out_val.width)
                    .unwrap_or(0),
            };
            if matches!(out_bits, 32 | 64)
                && self.is_integer_lane_vector(operation.inputs[0])
                && let Some(lane_zero) = self.simd_element(operation.inputs[0], out_bits, 0, 0)
            {
                if let (
                    TypeConstraint::Integer {
                        signedness: out_signedness,
                        ..
                    },
                    TypeConstraint::Integer {
                        width: lane_width,
                        signedness: lane_signedness,
                        ..
                    },
                ) = (&out_type, &lane_zero.ty)
                    && *lane_width == out_bits
                    && lane_signedness != out_signedness
                    && *out_signedness != Signedness::Unknown
                {
                    return unary_expr(
                        "cast",
                        lane_zero,
                        out_type.clone(),
                        &operation.evidence,
                    );
                }
                return lane_zero;
            }
        }
        self.unary(operation, "bit_cast")
    }

    fn unwrap_int_bit_cast(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "bit_cast"
            && matches!(
                &operand.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedValue { .. }
            )
        {
            return operand.clone();
        }
        expression
    }

    fn unary(&mut self, operation: &SsaOperation, name: &str) -> Arc<SemanticExpression> {
        // ARM64 的 fcvt / scvtf / ucvtf 常带着舍入模式、目的宽度这类立即数。
        // 那不是 C# 值，多出来的操作数若留成 ssa.float_convert leftover，
        // 源码里一次 `(float)i` 就会变成 Invoke。
        if !operation.inputs.is_empty() && Self::is_numeric_convert(name) {
            if let Some(converted) = self.lane_wise_convert(operation, name) {
                return converted;
            }
            let convert_mnemonic = attr(operation, "mnemonic");
            let mut convert_input = self.value(operation.inputs[0]);
            if name == "float_convert"
                && matches!(convert_mnemonic, Some("scvtf" | "ucvtf"))
            {
                if let Some(bit_cast_def) = self.definition(operation.inputs[0])
                    && bit_cast_def.opcode == MachineOpcode::BitCast
                    && bit_cast_def.inputs.len() == 1
                    && attr(bit_cast_def, "bitcast-kind") == Some("int-to-float")
                {
                    convert_input = self.value(bit_cast_def.inputs[0]);
                } else {
                    convert_input = Self::unwrap_int_bit_cast(convert_input);
                }
                if convert_mnemonic == Some("ucvtf")
                    && let TypeConstraint::Integer {
                        width, signedness, ..
                    } = &convert_input.ty
                    && *signedness != Signedness::Unsigned
                {
                    let width = *width;
                    convert_input = unary_expr(
                        "cast",
                        convert_input,
                        int_ty(width, Signedness::Unsigned, &operation.evidence),
                        &operation.evidence,
                    );
                }
            }
            let conversion = unary_expr(
                name,
                convert_input,
                self.output_type(operation),
                &operation.evidence,
            );
            return match self.fixed_point_bits(operation) {
                Some(fbits) => {
                    let float_width = self
                        .float_source_width(operation)
                        .or_else(|| match self.output_type(operation) {
                            TypeConstraint::Float { width, .. } => Some(width),
                            _ => None,
                        })
                        .unwrap_or(32);
                    let to_float = matches!(convert_mnemonic, Some("scvtf" | "ucvtf"));
                    Self::fixed_point(conversion, fbits, float_width, to_float)
                }
                None => conversion,
            };
        }

        if operation.inputs.len() == 1 {
            let operand = self.value(operation.inputs[0]);
            unary_expr(
                name,
                operand,
                self.output_type(operation),
                &operation.evidence,
            )
        } else {
            self.intrinsic(operation, &format!("ssa.{name}"))
        }
    }

    /// <c>sxtb / sxth / sxtw</c>（<c>uxtb / uxth</c>）只看源寄存器的低 8 / 16 / 32 位。只写成 <c>sign_extend(x)</c> 不记源宽度时，
    /// C# 里是 <c>(int)x</c>：<c>int a = (short)b</c> 的 sxth 成了 <c>(int)b</c>（错码），寄存器里打包的小结构体
    /// （sanandreas 的 <c>Range { short lower, higher }</c>）取低半字也认不出是 <c>lower</c>。操作数比源宽（或宽度说不清）时先截到源宽度。
    fn lower_extend(&mut self, operation: &SsaOperation, name: &str) -> Arc<SemanticExpression> {
        let extended = self.unary(operation, name);
        let source = match attr(operation, "mnemonic") {
            Some("sxtb" | "uxtb") => 8,
            Some("sxth" | "uxth") => 16,
            Some("sxtw") => 32,
            _ => 0,
        };
        let SemanticExpressionKind::Unary { operator, operand } = &extended.kind else {
            return extended;
        };
        if source == 0
            || matches!(&operand.ty, TypeConstraint::Integer { width, .. } if *width <= source)
        {
            return extended.clone();
        }
        let _ = operator;
        let narrow = int_ty(
            source,
            if name == "sign_extend" {
                Signedness::Signed
            } else {
                Signedness::Unsigned
            },
            &operation.evidence,
        );
        let truncated = unary_expr("truncate", operand.clone(), narrow, &operation.evidence);
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: match &extended.kind {
                    SemanticExpressionKind::Unary { operator, .. } => operator.clone(),
                    _ => unreachable!(),
                },
                operand: truncated,
            },
            ty: extended.ty.clone(),
            evidence: extended.evidence.clone(),
        })
    }

    /// <c>.2s</c> / <c>.4s</c> 的整数 / 浮点互转（<c>fcvtzs</c>、<c>fcvtzu</c>、<c>scvtf</c>、<c>ucvtf</c>）逐元素作用（ARM ARM）：拆成每条 lane
    /// 一个标量转换再插回，与逐 lane 的比较 / 位选择同一套。定点形式（带 <c>#fbits</c>）每条 lane 同样按小数位还原；64 位元素不拆。
    fn lane_wise_convert(
        &mut self,
        operation: &SsaOperation,
        name: &str,
    ) -> Option<Arc<SemanticExpression>> {
        let mnemonic = attr_string(operation, "mnemonic");
        let text = attr(operation, "operand-text").unwrap_or("");
        let (lanes, element_bytes) = if text.contains(".4s") {
            (4, 4)
        } else if text.contains(".2s") {
            (2, 4)
        } else if text.contains(".2d") {
            (2, 8)
        } else {
            (0, 0)
        };
        let fbits = self.fixed_point_bits(operation);
        if lanes == 0
            || operation.inputs.len() != if fbits.is_some() { 2 } else { 1 }
            || !mnemonic
                .as_deref()
                .is_some_and(|m| matches!(m, "fcvtzs" | "fcvtzu" | "scvtf" | "ucvtf"))
        {
            return None;
        }
        let bits = element_bytes * 8;
        let evidence = operation.evidence.clone();
        let lane_type = match mnemonic.as_deref() {
            Some("fcvtzs") => int_ty(bits, Signedness::Signed, &evidence),
            Some("fcvtzu") => int_ty(bits, Signedness::Unsigned, &evidence),
            _ => float_ty(bits, &evidence),
        };
        let input = self.value(operation.inputs[0]);
        let is_int_to_float = matches!(mnemonic.as_deref(), Some("scvtf" | "ucvtf"));
        let mut packed = const_zero_u64(float_ty(lanes * bits, &evidence), &evidence);
        for lane in 0..lanes {
            let source_lane = if is_int_to_float
                && let Some(simd_elem) =
                    self.simd_element(operation.inputs[0], bits, lane, 0)
            {
                let mut source_lane = Self::unwrap_int_bit_cast(simd_elem);
                if mnemonic.as_deref() == Some("ucvtf")
                    && let TypeConstraint::Integer {
                        width, signedness, ..
                    } = &source_lane.ty
                    && *signedness != Signedness::Unsigned
                {
                    let width = *width;
                    source_lane = unary_expr(
                        "cast",
                        source_lane,
                        int_ty(width, Signedness::Unsigned, &evidence),
                        &evidence,
                    );
                } else if mnemonic.as_deref() == Some("scvtf") {
                    let truncated_inner = if let SemanticExpressionKind::Unary {
                        operator,
                        operand,
                    } = &source_lane.kind
                        && operator.as_ref() == "truncate"
                        && matches!(
                            &operand.ty,
                            TypeConstraint::Integer {
                                width,
                                signedness: Signedness::Signed,
                                ..
                            } if *width == bits
                        )
                    {
                        Some(operand.clone())
                    } else {
                        None
                    };
                    if let Some(inner) = truncated_inner {
                        source_lane = inner;
                    } else if let TypeConstraint::Integer {
                        width, signedness, ..
                    } = &source_lane.ty
                        && *signedness == Signedness::Unsigned
                    {
                        let width = *width;
                        source_lane = unary_expr(
                            "cast",
                            source_lane,
                            int_ty(width, Signedness::Signed, &evidence),
                            &evidence,
                        );
                    }
                }
                source_lane
            } else {
                let source_lane = if element_bytes == 8 {
                    self.input_lane(input.clone(), lane, &evidence, 8)
                } else {
                    Self::word_lane(self.compound_lane(input.clone(), lane, &evidence, 4))
                };
                if is_int_to_float {
                    Self::unwrap_int_bit_cast(source_lane)
                } else {
                    source_lane
                }
            };
            let converted = unary_expr(name, source_lane, lane_type.clone(), &evidence);
            let converted = match fbits {
                Some(fixed_bits) => Self::fixed_point(
                    converted,
                    fixed_bits,
                    bits,
                    matches!(mnemonic.as_deref(), Some("scvtf" | "ucvtf")),
                ),
                None => converted,
            };
            packed = Self::insert_lane(
                packed,
                lane,
                converted,
                &evidence,
                if element_bytes == 8 { 8 } else { 0 },
            );
        }
        Some(packed)
    }

    /// 定点形式的整数 / 浮点互转（ARM ARM：SCVTF / UCVTF / FCVTZS / FCVTZU 的 fixed-point 编码，标量与向量）多一个 <c>#fbits</c>：
    /// 整数一侧是带 fbits 位二进制小数的定点数。它不是舍入模式之类的附加信息，是值的一部分。
    fn fixed_point_bits(&mut self, operation: &SsaOperation) -> Option<i32> {
        if operation.inputs.len() == 2
            && matches!(
                attr(operation, "mnemonic"),
                Some("scvtf" | "ucvtf" | "fcvtzs" | "fcvtzu")
            )
            && let Some(fbits) = self.constant_of(operation.inputs[1])
            && (1..=64).contains(&fbits)
        {
            Some(fbits as i32)
        } else {
            None
        }
    }

    /// 把一次转换按定点小数位写全：转成浮点的再除以 2^fbits（<c>scvtf s3, w10, #1</c> 是 <c>(float)w10 / 2f</c>），转成整数的先乘 2^fbits
    /// （<c>fcvtzs w0, s0, #4</c> 是 <c>(int)(s0 * 16f)</c>）。2 的幂的乘除在浮点里是精确的，结果与指令那一次舍入相同。
    fn fixed_point(
        conversion: Arc<SemanticExpression>,
        fbits: i32,
        float_width: i32,
        to_float: bool,
    ) -> Arc<SemanticExpression> {
        let evidence = conversion.evidence.clone();
        let floating_width = if float_width == 64 { 64 } else { 32 };
        let floating = float_ty(floating_width, &evidence);
        let scale_value = if floating_width == 64 {
            ConstValue::F64(2f64.powi(fbits))
        } else {
            ConstValue::F32(2f32.powi(fbits))
        };
        let scale = expr(
            SemanticExpressionKind::Constant {
                value: scale_value,
                written_to_register: false,
            },
            floating.clone(),
            &evidence,
        );
        if to_float {
            binary_expr("/f", conversion, scale, floating, &evidence)
        } else {
            let SemanticExpressionKind::Unary { operator, operand } = &conversion.kind else {
                return conversion;
            };
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: binary_expr("*f", operand.clone(), scale, floating.clone(), &evidence),
                },
                ty: conversion.ty.clone(),
                evidence: conversion.evidence.clone(),
            })
        }
    }

    /// 指令读的浮点源寄存器视图的宽度（升层记的 <c>fp-source-width</c>：s 是 32、d 是 64）；源是整数时没有。
    pub(crate) fn float_source_width(&self, operation: &SsaOperation) -> Option<i32> {
        parse_attr_int(operation, "fp-source-width")
    }

    /// 第 <paramref name="index"/> 个输入在指令里写成标量视图 <c>sN</c>（<c>fmov w8, s2</c>），而它的值是按 lane 拼出来的向量：
    /// 标量视图读的是低位那条 32 位 lane（ARM ARM 的 SIMD&amp;FP 寄存器视图），不是整颗。只写过 lane 0 的寄存器本身就是那个标量。
    fn is_lane_vector_scalar_view(&mut self, operation: &SsaOperation, index: usize) -> bool {
        let text = attr(operation, "operand-text").unwrap_or("");
        let registers: Vec<&str> = text
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .collect();
        if index >= operation.inputs.len() || registers.len() <= index + 1 {
            return false;
        }
        let view = registers[index + 1];
        if view.len() < 2
            || !view.starts_with('s')
            || !view[1..].chars().all(|c| c.is_ascii_digit())
        {
            return false;
        }
        let Some(definition) = self.definition(operation.inputs[index]).cloned() else {
            return false;
        };
        (self.is_lane_tuple(&definition)
            && !self.narrow_at_every_definition(operation.inputs[index]))
            || (definition.opcode == MachineOpcode::Load && self.access_size(&definition) > 4)
            || (definition.opcode == MachineOpcode::Phi
                && !self.narrow_at_every_definition(operation.inputs[index])
                && self.wide_at_some_definition(operation.inputs[index]))
    }

    /// 值的相等网里有没有一个来源是按 lane 拼出来的向量、或宽于 4 字节的读。
    fn wide_at_some_definition(&mut self, id: SsaValueId) -> bool {
        let sources = self.phi_web_sources(id);
        sources.iter().any(|source| {
            let Some(definition) = self.definition(*source).cloned() else {
                return false;
            };
            self.is_lane_tuple(&definition)
                || (definition.opcode == MachineOpcode::Load && self.access_size(&definition) > 4)
        })
    }

    /// 没有单独建模的标量浮点指令（<c>fabs s8, s0</c>、<c>fmaxnm s0, s1, s2</c>、<c>frintm s0, s1</c>）只读源寄存器的 s 视图——整颗向量值的低 32 位 lane：
    /// 源是按 lane 拼出来的向量、或比 4 字节宽的重读时，实参写成那条 lane。只认操作数按书写次序就是输入次序的单 / 双源运算。
    fn with_scalar_views(
        &mut self,
        intrinsic: Arc<SemanticExpression>,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Arc<SemanticExpression> {
        if !matches!(
            mnemonic,
            "fabs"
                | "fneg"
                | "fsqrt"
                | "fmax"
                | "fmin"
                | "fmaxnm"
                | "fminnm"
                | "fabd"
                | "frinta"
                | "frinti"
                | "frintm"
                | "frintn"
                | "frintp"
                | "frintx"
                | "frintz"
        ) {
            return intrinsic;
        }
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &intrinsic.kind else {
            return intrinsic;
        };
        let mut new_arguments: Vec<SemanticExpression> = arguments.iter().cloned().collect();
        let mut changed = false;
        for index in 0..operation.inputs.len().min(new_arguments.len()) {
            if self.is_lane_vector_scalar_view(operation, index) {
                // s 视图是 4 字节：记进读宽，按 lane 解的那一层才知道这是一颗更宽的值的低 4 字节，不是它本身（广播 / 整颗聚合）。
                let lane = self.compound_lane(
                    Arc::new(new_arguments[index].clone()),
                    0,
                    &operation.evidence,
                    4,
                );
                let lane = if matches!(&lane.kind, SemanticExpressionKind::RuntimeIntrinsic { name, access_width: 0, .. } if name.as_ref() == "load.compound_part")
                {
                    Arc::new(SemanticExpression {
                        kind: match &lane.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                name,
                                arguments,
                                access,
                                is_slot_address,
                                structure_return,
                                calls_resolved_method,
                                float_registers,
                                argument_registers,
                                usage_method,
                                usage_field,
                                ..
                            } => SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                name: name.clone(),
                                arguments: arguments.clone(),
                                access: access.clone(),
                                is_slot_address: *is_slot_address,
                                access_width: 4,
                                structure_return: structure_return.clone(),
                                calls_resolved_method: *calls_resolved_method,
                                float_registers: float_registers.clone(),
                                argument_registers: argument_registers.clone(),
                                usage_method: usage_method.clone(),
                                usage_field: usage_field.clone(),
                            },
                            _ => unreachable!(),
                        },
                        ty: lane.ty.clone(),
                        evidence: lane.evidence.clone(),
                    })
                } else {
                    lane
                };
                new_arguments[index] = (*lane).clone();
                changed = true;
            }
        }
        if !changed {
            return intrinsic;
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.clone(),
                    _ => unreachable!(),
                },
                arguments: Arc::from(new_arguments),
                access: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { access, .. } => access.clone(),
                    _ => None,
                },
                is_slot_address: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        is_slot_address, ..
                    } => *is_slot_address,
                    _ => false,
                },
                access_width: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
                    _ => 0,
                },
                structure_return: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        structure_return, ..
                    } => structure_return.clone(),
                    _ => None,
                },
                calls_resolved_method: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        calls_resolved_method,
                        ..
                    } => *calls_resolved_method,
                    _ => false,
                },
                float_registers: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        float_registers, ..
                    } => float_registers.clone(),
                    _ => Arc::from(Vec::<SemanticExpression>::new()),
                },
                argument_registers: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        argument_registers, ..
                    } => argument_registers.clone(),
                    _ => Arc::from(Vec::<Arc<str>>::new()),
                },
                usage_method: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { usage_method, .. } => {
                        usage_method.clone()
                    }
                    _ => None,
                },
                usage_field: match &intrinsic.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { usage_field, .. } => {
                        usage_field.clone()
                    }
                    _ => None,
                },
            },
            ty: intrinsic.ty.clone(),
            evidence: intrinsic.evidence.clone(),
        })
    }

    /// 这条定义的结果是按 32/64 位 lane 拼出来的向量：逐 lane 的 SIMD 比较 / 位选择、带 lane 数的 SIMD 算术、lane 插入。
    fn is_lane_tuple(&mut self, definition: &SsaOperation) -> bool {
        self.lane_wise_simd_shape(definition).0 > 0
            || Self::try_simd_lane_count(definition).is_some()
            || attr(definition, "vector-insert") == Some("true")
            || self.shifted_lanes(definition).is_some()
    }

    fn is_numeric_convert(name: &str) -> bool {
        matches!(
            name,
            "float_convert"
                | "int_convert"
                | "uint_convert"
                | "cast"
                | "sign_extend"
                | "zero_extend"
                | "truncate"
                | "bit_cast"
        )
    }

    fn binary(&mut self, operation: &SsaOperation, name: &str) -> Arc<SemanticExpression> {
        // fcmp s0, #0.0 常常只抬出寄存器一侧，#0 被当成隐式操作数。
        // 落成 ssa.floatcompare(x) 之后条件码折叠看不见右操作数，源码里的
        // `x <= 0f` 就变成 arm64.condition.le(ssa.floatcompare(x))。
        if operation.inputs.len() == 1 && matches!(name, "compare" | "compare.f") {
            let float_width =
                if name == "compare.f" && self.float_source_width(operation) == Some(64) {
                    64
                } else {
                    32
                };
            let compared_ty =
                (name == "compare.f").then(|| float_ty(float_width, &operation.evidence));
            let compared = self.value_core_opt(operation.inputs[0], compared_ty.as_ref());
            let (zero, zero_ty) = if name == "compare.f" {
                (
                    if float_width == 64 {
                        ConstValue::F64(0.0)
                    } else {
                        ConstValue::F32(0.0)
                    },
                    float_ty(float_width, &operation.evidence),
                )
            } else {
                (
                    ConstValue::I64(0),
                    int_ty(64, Signedness::Signed, &operation.evidence),
                )
            };
            let zero_expr = expr(
                SemanticExpressionKind::Constant {
                    value: zero,
                    written_to_register: false,
                },
                zero_ty,
                &operation.evidence,
            );
            return binary_expr(
                name,
                compared,
                zero_expr,
                self.output_type(operation),
                &operation.evidence,
            );
        }

        if operation.inputs.len() != 2 {
            let lowered = format!("{:?}", operation.opcode).to_ascii_lowercase();
            return self.intrinsic(operation, &format!("ssa.{lowered}"));
        }

        // 浮点运算的两侧就是浮点：立即数在寄存器里只是一串位，不按结果类型解读就会写成
        // `1123024896UL` 这种读不出含义的东西，而它其实是 `119f`。
        let operand = if matches!(name, "+f" | "-f" | "*f" | "/f")
            && let TypeConstraint::Float { .. } = self.output_type(operation)
        {
            Some(self.output_type(operation))
        } else {
            None
        };
        if matches!(name, "+f" | "-f" | "*f" | "/f")
            && let Some(lanes) = Self::try_simd_lane_count(operation).filter(|lanes| *lanes > 1)
        {
            return self.packed_float_binary(operation, name, lanes);
        }
        if matches!(name, "+" | "-" | "*")
            && let Some(packed_integers) = self.packed_integer_binary(operation, name)
        {
            return packed_integers;
        }

        let mut left = self.lane_input(operation, 0, operand.as_ref());
        let mut right = self.lane_input(operation, 1, operand.as_ref());
        // 寄存器里放的是对象引用或 byref 时，机器层的加减是指针算术（基址 + 字段偏移），
        // C# 里没有 `object + long`。发成显式的地址计算，别造出编译不过的表达式。
        //
        // 值类型（含按值传递的枚举）的加减是整数运算。写 W 寄存器的加减结果只有 32 位，装不下地址：仍是整数运算。
        if matches!(name, "+" | "-")
            && self.operation_bits(operation) == self.pointer_bits()
            && (self.is_address_operand(&left.ty) || self.is_address_operand(&right.ty))
        {
            let ty = self.pointer_arithmetic_type(name, &left, &right, self.output_type(operation));
            return intrinsic_expr(
                if name == "+" {
                    "ptr.add"
                } else {
                    "ptr.subtract"
                },
                vec![left, right],
                ty,
                &operation.evidence,
                0,
            );
        }

        // ARM64（ARM ARM C1.2.4）：64 位通用寄存器算术/移位读由 32 位 W 指令写的寄存器时，高 32 位已硬件清零；
        // 若不显式零扩展，C# 按有符号 int→long 符号扩展会污染高 32 位（仅标量整数运算，不触碰地址/浮点/比较）。
        if self.implicit_zero_extend_32_to_64()
            && self.operation_bits(operation) == 64
            && self.writes_general_purpose_register(operation)
            && matches!(name, "+" | "-" | "*" | "/" | "/u" | "<<" | ">>" | ">>u")
        {
            left = self.zero_extend_32bit_register_write(
                operation.inputs[0],
                left,
                &operation.evidence,
            );
            if !matches!(name, "<<" | ">>" | ">>u") {
                right = self.zero_extend_32bit_register_write(
                    operation.inputs[1],
                    right,
                    &operation.evidence,
                );
            }
        }

        if name == "compare" {
            let (new_left, new_right) = self.compare_operands(operation, left, right);
            left = new_left;
            right = new_right;
        }

        if name == "-f" && attr(operation, "mnemonic") == Some("fneg") {
            return unary_expr("-", right, self.output_type(operation), &operation.evidence);
        }

        binary_expr(
            name,
            left,
            right,
            self.output_type(operation),
            &operation.evidence,
        )
    }

    /// 标量浮点把 SIMD 寄存器的指定 lane 当操作数：<c>fmul s1, s12, v6.s[1]</c>
    /// 是 <c>s12 * v6[1]</c>，不是整颗 v6。
    fn lane_input(
        &mut self,
        operation: &SsaOperation,
        index: usize,
        preferred: Option<&TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        let value = self.value_core_opt(operation.inputs[index], preferred);
        if let Some(lane) =
            parse_attr_int(operation, &format!("input-lane-{index}")).filter(|lane| *lane >= 0)
        {
            let lane_bytes = if matches!(preferred, Some(TypeConstraint::Float { width: 64, .. })) {
                8
            } else {
                4
            };
            // fmul v4.2s, v6.2s, v18.s[0]：v18 由只写 32 位的指令（fcsel s18）定义时，第 0 条 lane 就是它。
            if lane == 0
                && lane_bytes == 4
                && self.narrow_at_every_definition(operation.inputs[index])
            {
                return value;
            }
            return Self::typed_lane(
                self.compound_lane(value, lane, &operation.evidence, lane_bytes),
                lane_bytes,
            );
        }

        // 标量 fadd/fsub/fmul/fdiv 的操作数是 sN：只读 vN 的第 0 条 32 位 lane。
        if matches!(preferred, Some(TypeConstraint::Float { width: 32, .. }))
            && matches!(&value.ty, TypeConstraint::Float { width, .. } | TypeConstraint::Integer { width, .. } if *width > 32)
            && Self::try_simd_lane_count(operation).is_none()
            && !self.narrow_at_every_definition(operation.inputs[index])
        {
            return self.compound_lane(value, 0, &operation.evidence, 4);
        }

        value
    }

    /// <c>fmul v1.2s, v6.2s, v0.s[0]</c> / <c>fadd v1.2d, v1.2d, v0.2d</c> 是按元素宽逐 lane 运算，
    /// 右操作数按索引广播时同理。结果按真实元素宽插回对应 lane。
    fn packed_float_binary(
        &mut self,
        operation: &SsaOperation,
        name: &str,
        lanes: i32,
    ) -> Arc<SemanticExpression> {
        let evidence = operation.evidence.clone();
        let element_bytes = if Self::try_element_bytes(operation) == Some(8) {
            8
        } else {
            4
        };
        let element_bits = element_bytes * 8;
        let scalar = float_ty(element_bits, &evidence);
        let is_negate = name == "-f" && attr(operation, "mnemonic") == Some("fneg");
        let left = self.value(operation.inputs[0]);
        let right = self.value(operation.inputs[1]);
        let broadcast = attr_contains_key(operation, "input-lane-1")
            .then(|| self.lane_input(operation, 1, Some(&scalar)));
        // 第一个操作数当底，结果才跟着定成它的类型。但只算了它的前几条 lane 时不能这样：
        // `fneg v.2s, vn.2s` 升层带隐式零操作数，真正的操作数在 right，且 IEEE 754 语义是一元取负 `-x`。
        let basis = if is_negate {
            right.clone()
        } else {
            left.clone()
        };
        let mut packed = if self.covers_lanes(&basis, lanes, element_bytes) {
            basis
        } else {
            const_zero_u64(float_ty(lanes * element_bits, &evidence), &evidence)
        };
        for lane in 0..lanes {
            let right_lane = match &broadcast {
                Some(b) => b.clone(),
                None => Self::typed_lane(
                    self.compound_lane(right.clone(), lane, &evidence, element_bytes),
                    element_bytes,
                ),
            };
            let product = if is_negate {
                unary_expr("-", right_lane, scalar.clone(), &evidence)
            } else {
                let left_lane = Self::typed_lane(
                    self.compound_lane(left.clone(), lane, &evidence, element_bytes),
                    element_bytes,
                );
                binary_expr(name, left_lane, right_lane, scalar.clone(), &evidence)
            };
            packed = Self::insert_lane(
                packed,
                lane,
                product,
                &evidence,
                if element_bytes == 8 { 8 } else { 0 },
            );
        }
        packed
    }

    /// <c>.2s</c> / <c>.4s</c> / <c>.2d</c> 运算读的 lane 宽度明确（4 或 8 字节一条）：记在读上。
    fn word_lane(lane: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        Self::typed_lane(lane, 4)
    }

    fn typed_lane(lane: Arc<SemanticExpression>, element_bytes: i32) -> Arc<SemanticExpression> {
        if matches!(&lane.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
        {
            Arc::new(SemanticExpression {
                kind: match &lane.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access,
                        is_slot_address,
                        structure_return,
                        calls_resolved_method,
                        float_registers,
                        argument_registers,
                        usage_method,
                        usage_field,
                        ..
                    } => SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: arguments.clone(),
                        access: access.clone(),
                        is_slot_address: *is_slot_address,
                        access_width: element_bytes,
                        structure_return: structure_return.clone(),
                        calls_resolved_method: *calls_resolved_method,
                        float_registers: float_registers.clone(),
                        argument_registers: argument_registers.clone(),
                        usage_method: usage_method.clone(),
                        usage_field: usage_field.clone(),
                    },
                    _ => unreachable!(),
                },
                ty: lane.ty.clone(),
                evidence: lane.evidence.clone(),
            })
        } else {
            lane
        }
    }

    /// 值类型的操作数放得进这几条 lane（<c>.2s</c> 的 Vector2，<c>.4s</c> 的 Vector3 / Vector4 / Color，<c>.2d</c> 的双 double 结构体）。
    /// NOTE(port): 尺寸经 ABI 分类器量（见文件头假设说明），量不出按放不进处理。
    fn covers_lanes(
        &mut self,
        operand: &Arc<SemanticExpression>,
        lanes: i32,
        element_bytes: i32,
    ) -> bool {
        if !matches!(&operand.ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        self.resolvers
            .abi
            .as_ref()
            .and_then(|abi| abi.try_classify_value_type_return(&operand.ty))
            .is_some_and(|layout| layout.size <= lanes * element_bytes)
    }

    /// <c>add v0.2s, v1.2s, v0.2s</c> / <c>add v0.2d, v0.2d, v1.2d</c> 这类 32/64 位元素的整数向量算术逐元素作用（ARM ARM）。
    fn packed_integer_binary(
        &mut self,
        operation: &SsaOperation,
        name: &str,
    ) -> Option<Arc<SemanticExpression>> {
        let text = attr(operation, "operand-text").unwrap_or("");
        let mut element_bytes = match Self::try_element_bytes(operation) {
            Some(eb @ (4 | 8)) => eb,
            _ => 0,
        };
        let mut lanes = match Self::try_simd_lane_count(operation) {
            Some(sl @ (2 | 4)) => sl,
            _ => 0,
        };
        if (element_bytes == 0 || lanes == 0)
            && let Some((eb, sl)) = VectorFormatEvidence::parse(text)
                .filter(|(eb, sl)| matches!(eb, 4 | 8) && matches!(sl, 2 | 4))
        {
            element_bytes = eb;
            lanes = sl;
        }
        if lanes == 0
            || element_bytes == 0
            || operation.inputs.len() != 2
            || Self::try_simd_lane_count(operation).is_none()
            || attr_contains_key(operation, "input-lane-1")
        {
            return None;
        }
        let evidence = operation.evidence.clone();
        let element_bits = element_bytes * 8;
        let element = int_ty(element_bits, Signedness::Unknown, &evidence);
        let left = self.value(operation.inputs[0]);
        let right = self.value(operation.inputs[1]);
        let zero_ty = if element_bytes == 8 {
            int_ty(lanes * element_bits, Signedness::Unknown, &evidence)
        } else {
            float_ty(lanes * element_bits, &evidence)
        };
        let mut packed = const_zero_u64(zero_ty, &evidence);
        for lane in 0..lanes {
            let product = binary_expr(
                name,
                self.integer_lane(left.clone(), lane, &evidence, element_bytes),
                self.integer_lane(right.clone(), lane, &evidence, element_bytes),
                element.clone(),
                &evidence,
            );
            packed = Self::insert_lane(
                packed,
                lane,
                product,
                &evidence,
                if element_bytes == 8 { 8 } else { 0 },
            );
        }
        Some(packed)
    }

    /// 整数向量的第 <paramref name="lane"/> 条 32/64 位 lane：取 lane 的读按整数定型（CompoundLane 默认按 float）。
    fn integer_lane(
        &mut self,
        value: Arc<SemanticExpression>,
        lane: i32,
        evidence: &EvidenceSet,
        element_bytes: i32,
    ) -> Arc<SemanticExpression> {
        let part = self.input_lane(value, lane, evidence, element_bytes);
        let element = int_ty(element_bytes * 8, Signedness::Unknown, evidence);
        match &part.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "load.compound_part" =>
            {
                let typed = Self::typed_lane(part.clone(), element_bytes);
                Arc::new(SemanticExpression {
                    kind: typed.kind.clone(),
                    ty: element,
                    evidence: typed.evidence.clone(),
                })
            }
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(v),
                ..
            } if *v == 0.0 => const_i64(0, element, evidence),
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(v),
                ..
            } if *v == 0.0 => const_i64(0, element, evidence),
            _ => part,
        }
    }

    fn try_simd_lane_count(operation: &SsaOperation) -> Option<i32> {
        parse_attr_int(operation, "simd-lanes").filter(|lanes| *lanes > 1)
    }

    fn compound_lane(
        &mut self,
        value: Arc<SemanticExpression>,
        lane: i32,
        evidence: &EvidenceSet,
        element_bytes: i32,
    ) -> Arc<SemanticExpression> {
        let element_bits = element_bytes * 8;
        // 寄存器比标量宽的值（`fmul v1.2s` 的积定成了 f32）第 0 条 lane 只是低 4/8 字节，不是整颗值。
        if lane == 0
            && let TypeConstraint::Float {
                width: scalar_bits, ..
            } = value.ty
            && scalar_bits == element_bits
            && !matches!(&value.kind, SemanticExpressionKind::Local { id, .. }
                    if self.register_wider_than_scalar(SsaValueId(*id), &value.ty))
        {
            return value.clone();
        }

        if let Some(adjacent) = self.wide_field_lane(&value, lane, evidence, element_bytes) {
            return adjacent;
        }

        // 取 lane 之前先问一句：这个值是不是**每条 lane 都等于同一个标量**（splat 链）？
        if let Some(folded_lane) = self.fold_lane_read(&value) {
            let folded_bytes = type_byte_width(&folded_lane.ty);
            if folded_bytes > 0 && folded_bytes <= element_bytes {
                return folded_lane;
            }
        }

        let index = const_i64(
            lane as i64,
            int_ty(32, Signedness::Signed, evidence),
            evidence,
        );
        intrinsic_expr(
            &LoadUnknownTrace::name_with_site("LoadSubpiece", "load.compound_part"),
            vec![value, index],
            float_ty(element_bits, evidence),
            evidence,
            if element_bytes == 8 { 8 } else { 0 },
        )
    }

    /// <c>ldr d1, [x19, #0x30]</c> / <c>ldr q0, [x19, #0x20]</c> 一次读进两个相邻 32 位（float/int）或 64 位（double/long）字段：
    /// 降层按起点解成第一个字段，宽度记在证据里。第 k 条 lane 是起点 + elementBytes * k 处的同宽字段，不是第一个字段的广播。
    /// 落在别的类型或空隙上就不认，留给通用的 lane 读。
    /// NOTE(port): 静态字段分支需要 IStaticFieldLookup（不在 SemanticResolverSet 中），返回 None。
    fn wide_field_lane(
        &mut self,
        value: &Arc<SemanticExpression>,
        lane: i32,
        evidence: &EvidenceSet,
        element_bytes: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let field_expr: Option<Arc<SemanticExpression>> = match &value.kind {
            SemanticExpressionKind::Field { .. } => Some(value.clone()),
            SemanticExpressionKind::Local { id, .. } => self
                .wide_field_reads
                .borrow()
                .get(id)
                .cloned()
                .or_else(|| {
                    let rep = self.representative(SsaValueId(*id));
                    self.wide_field_reads.borrow().get(&rep.0).cloned()
                })
                .map(|field| Arc::new(field)),
            _ => None,
        };
        let field_expr = field_expr?;
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field_expr.kind
        else {
            return None;
        };
        if lane < 0 {
            return None;
        }
        let (read_width, read_offset) = WideAccessEvidence::read(&field_expr.evidence)?;
        if i64::from(element_bytes) * i64::from(lane) >= i64::from(read_width) {
            return None;
        }
        let element_bits = element_bytes * 8;
        let matches_lane_type = |member_type: &TypeConstraint| {
            matches!(member_type, TypeConstraint::Float { width, .. } if *width == element_bits)
                || matches!(member_type, TypeConstraint::Integer { width, .. } if *width == element_bits)
        };
        // 静态字段同理：klass->static_fields 里相邻的两个同宽标量字段。（NOTE(port)：见文件头。）
        if *is_static {
            return None;
        }
        let receiver = receiver.clone()?;
        let owner: TypeKey = match &receiver.ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => reference.clone(),
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => key.declaring_type.clone(),
        };
        let declaring = self.source.method.declaring_type.clone();
        let member = self.resolvers.fields.as_ref().and_then(|fields| {
            fields.find_instance_field(
                &owner,
                read_offset + i64::from(element_bytes) * i64::from(lane),
                Some(&declaring),
            )
        })?;
        if !matches_lane_type(&member.ty) {
            return None;
        }
        Some(expr(
            SemanticExpressionKind::Field {
                key: member.key.clone(),
                receiver: Some(receiver),
                is_static: false,
            },
            member.ty.clone(),
            evidence,
        ))
    }

    /// lane 级运算（逐 lane 作用，lane 一致时等价于标量运算）。比较类不在内：结果是掩码，折成标量会把语义换掉。
    /// 注意：本方法在 C# 里仅供诊断打印调用（IL2CPP_TRACE_LANEMEMBER=1）以及少数路径使用；
    /// 这里按原体移植（不含 trace 打印）。
    pub(crate) fn lane_member(
        &mut self,
        aggregate: &Arc<SemanticExpression>,
        lane: i32,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let owner: Option<TypeKey> = match &aggregate.ty {
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedByRef { ty, .. } => ty.clone(),
            _ => None,
        };
        let owner = owner?;
        if lane < 0 {
            return None;
        }
        let declaring = self.source.method.declaring_type.clone();
        let member = self.resolvers.fields.as_ref().and_then(|fields| {
            fields.find_instance_field(&owner, 4 * i64::from(lane), Some(&declaring))
        })?;
        Some(expr(
            SemanticExpressionKind::Field {
                key: member.key.clone(),
                receiver: Some(aggregate.clone()),
                is_static: false,
            },
            float_ty(32, evidence),
            evidence,
        ))
    }

    /// <c>mov v0.s[0], v3.s[0]</c> 取的也只是一条 lane：源寄存器是整颗向量时和取别的 lane 一样写出来；写 sN 的标量本身就是那一条。
    fn wider_than_element(source: &TypeConstraint, operation: &SsaOperation) -> bool {
        parse_attr_int(operation, "element-width").is_some_and(|bits| {
            matches!(bits, 32 | 64)
                && (matches!(source, TypeConstraint::ManagedValue { .. })
                    || matches!(source, TypeConstraint::Float { width, .. } if *width > bits))
        })
    }

    fn insert_lane(
        aggregate: Arc<SemanticExpression>,
        lane: i32,
        value: Arc<SemanticExpression>,
        evidence: &EvidenceSet,
        element_bytes: i32,
    ) -> Arc<SemanticExpression> {
        let index = const_i64(
            lane as i64,
            int_ty(32, Signedness::Signed, evidence),
            evidence,
        );
        let ty = aggregate.ty.clone();
        intrinsic_expr(
            "insert.compound_part",
            vec![aggregate, index, value],
            ty,
            evidence,
            element_bytes,
        )
    }

    /// <c>msub xd, xn, xm, xa</c> 是 <c>xa - xn * xm</c>；<c>mneg xd, xn, xm</c> 是 <c>-(xn * xm)</c>。
    fn lower_subtract(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let mnemonic = attr_string(operation, "mnemonic");
        if matches!(mnemonic.as_deref(), Some("mneg" | "smnegl" | "umnegl"))
            && operation.inputs.len() == 2
        {
            let type_ = self.output_type(operation);
            let negated_product = match mnemonic.as_deref() {
                Some("smnegl") => self.signed_long_multiply(operation),
                Some("umnegl") => self.unsigned_long_multiply(operation),
                _ => binary_expr(
                    "*",
                    self.value(operation.inputs[0]),
                    self.value(operation.inputs[1]),
                    type_.clone(),
                    &operation.evidence,
                ),
            };
            return unary_expr("-", negated_product, type_, &operation.evidence);
        }
        if operation.inputs.len() < 3 {
            return self.binary(operation, "-");
        }
        let type_ = self.output_type(operation);
        let product = match mnemonic.as_deref() {
            Some("smsubl") => self.signed_long_multiply(operation),
            Some("umsubl") => self.unsigned_long_multiply(operation),
            _ => binary_expr(
                "*",
                self.value(operation.inputs[0]),
                self.value(operation.inputs[1]),
                type_.clone(),
                &operation.evidence,
            ),
        };
        binary_expr(
            "-",
            self.value(operation.inputs[2]),
            product,
            type_,
            &operation.evidence,
        )
    }

    /// <c>madd xd, xn, xm, xa</c> 是 <c>xa + xn * xm</c>。三条输入时按乘加展开，两条仍是普通乘法。
    fn lower_multiply(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let mnemonic = attr_string(operation, "mnemonic");
        if operation.inputs.len() == 2 && mnemonic.as_deref() == Some("umull") {
            return self.unsigned_long_multiply(operation);
        }
        // 仅当结果明确用于指针寻址且步长是小常量时，才省略 64 位宽乘的显式强转以便下游数组步长识别。
        let has_small_constant = operation.inputs.iter().take(2).any(|input| {
            self.constant_through_copies(*input)
                .is_some_and(|c| (1..=0xFFFF).contains(&c))
        });
        let is_address_stride = (operation.inputs.len() >= 3
            && self.is_address_operand(&self.value(operation.inputs[2]).ty))
            || (has_small_constant
                && !operation.outputs.is_empty()
                && self.is_used_only_as_address_offset(operation.outputs[0]));
        if operation.inputs.len() == 2 && mnemonic.as_deref() == Some("smull") && !is_address_stride
        {
            return self.signed_long_multiply(operation);
        }
        if operation.inputs.len() < 3 {
            return self.binary(operation, "*");
        }
        let type_ = self.output_type(operation);
        let product = match mnemonic.as_deref() {
            Some("smaddl") if !is_address_stride => self.signed_long_multiply(operation),
            Some("umaddl") if !is_address_stride => self.unsigned_long_multiply(operation),
            _ => binary_expr(
                "*",
                self.value(operation.inputs[0]),
                self.value(operation.inputs[1]),
                type_.clone(),
                &operation.evidence,
            ),
        };
        binary_expr(
            "+",
            self.value(operation.inputs[2]),
            product,
            type_,
            &operation.evidence,
        )
    }

    fn is_used_only_as_address_offset(&mut self, value: SsaValueId) -> bool {
        let mut any_use = false;
        let source = self.source;
        for op in source
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if !op.inputs.contains(&value) {
                continue;
            }
            any_use = true;
            if matches!(
                op.opcode,
                MachineOpcode::Load | MachineOpcode::Store | MachineOpcode::Address
            ) {
                continue;
            }
            if matches!(op.opcode, MachineOpcode::Add | MachineOpcode::Subtract)
                && op.inputs.len() == 2
                && op
                    .inputs
                    .iter()
                    .any(|other| *other != value && self.is_address_operand(&self.value(*other).ty))
            {
                continue;
            }
            return false;
        }
        any_use
    }

    /// 立即数（<c>mov w21, #0x178</c> 提前放进 callee-saved 寄存器，循环里反复用，φ 各路都是它）。
    fn constant_through_copies(&mut self, id: SsaValueId) -> Option<u64> {
        let mut seen: HashSet<SsaValueId> = HashSet::new();
        self.resolve_constant(id, &mut seen)
    }

    fn resolve_constant(
        &mut self,
        current: SsaValueId,
        seen: &mut HashSet<SsaValueId>,
    ) -> Option<u64> {
        if let Some(constant) = self.constant_of(current) {
            return Some(constant);
        }
        if !seen.insert(current) || seen.len() > 16 {
            return None;
        }
        let Some(definition) = self.definition(current) else {
            return None;
        };
        if definition.opcode == MachineOpcode::Copy && definition.inputs.len() == 1 {
            let input = definition.inputs[0];
            return self.resolve_constant(input, seen);
        }
        if definition.phi_inputs.is_empty() {
            return None;
        }
        let mut agreed: Option<u64> = None;
        for input in definition.phi_inputs.iter() {
            // 回边上是自己（已经在 seen 里）的那一路不算。
            if seen.contains(&input.value) {
                continue;
            }
            let value = self.resolve_constant(input.value, seen)?;
            if agreed.is_some_and(|other| other != value) {
                return None;
            }
            agreed = Some(value);
        }
        agreed
    }

    /// <c>umull xd, wn, wm</c>：两个 w 寄存器按无符号读、零扩展成 64 位再乘，积是完整的 64 位（ARM ARM）。
    fn unsigned_long_multiply(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let evidence = operation.evidence.clone();
        let wide = int_ty(64, Signedness::Unsigned, &evidence);
        let word = int_ty(32, Signedness::Unsigned, &evidence);
        let widen = |value: Arc<SemanticExpression>| {
            let viewed = if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
                value
            } else {
                unary_expr("cast", value, word.clone(), &evidence)
            };
            unary_expr("zero_extend", viewed, wide.clone(), &evidence)
        };
        binary_expr(
            "*",
            widen(self.value(operation.inputs[0])),
            widen(self.value(operation.inputs[1])),
            wide,
            &evidence,
        )
    }

    /// <c>smull xd, wn, wm</c>：两个 w 寄存器按有符号读、符号扩展成 64 位再乘。
    fn signed_long_multiply(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let evidence = operation.evidence.clone();
        let wide = int_ty(64, Signedness::Signed, &evidence);
        let word = int_ty(32, Signedness::Signed, &evidence);
        let widen = |value: Arc<SemanticExpression>| match SemanticConstants::try_int64(&value) {
            Some(bits) => const_i64((bits as i32) as i64, wide.clone(), &evidence),
            None => unary_expr(
                "sign_extend",
                unary_expr("cast", value, word.clone(), &evidence),
                wide.clone(),
                &evidence,
            ),
        };
        binary_expr(
            "*",
            widen(self.value(operation.inputs[0])),
            widen(self.value(operation.inputs[1])),
            wide,
            &evidence,
        )
    }

    /// 向量指令的排布记在证据上（搬字节的那几条要按它算每个字节去了哪）。
    fn vector_format(
        lowered: Arc<SemanticExpression>,
        operation: &SsaOperation,
    ) -> Arc<SemanticExpression> {
        let Some((element, count)) =
            VectorFormatEvidence::parse(attr(operation, "operand-text").unwrap_or(""))
        else {
            return lowered;
        };
        if matches!(
            lowered.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) {
            Arc::new(SemanticExpression {
                kind: lowered.kind.clone(),
                ty: lowered.ty.clone(),
                evidence: VectorFormatEvidence::tag(&lowered.evidence, element, count),
            })
        } else {
            lowered
        }
    }

    /// 尚未单独建模的指令不再写成 Unknown，而是保留助记符。后续折叠至少看得见 `arm64.fmin` 而不是「不透明 SSA」。
    fn lower_opaque(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let mnemonic = attr_string(operation, "mnemonic")
            .or_else(|| attr_string(operation, "family"))
            .unwrap_or_else(|| "opaque".to_string());
        if let Some(expr) = self.packed_multiply_accumulate(operation, &mnemonic) {
            return expr;
        }
        if mnemonic == "rsb" && operation.inputs.len() == 2 {
            let type_ = self.output_type(operation);
            return binary_expr(
                "-",
                self.value(operation.inputs[1]),
                self.value(operation.inputs[0]),
                type_,
                &operation.evidence,
            );
        }
        if let Some(expr) = self.scalar_fma(operation, &mnemonic) {
            return expr;
        }
        if let Some(expr) = self.lower_extract_bitfield(operation, &mnemonic) {
            return expr;
        }
        if let Some(expr) = self.converted_float_lanes(operation, &mnemonic) {
            return expr;
        }
        if let Some(expr) = self.lane_wise_simd(operation, &mnemonic) {
            return expr;
        }
        if let Some(expr) = self.lane_permutation(operation, &mnemonic) {
            return expr;
        }
        if let Some(expr) = self.widened_lanes(operation, &mnemonic) {
            return expr;
        }
        if let Some(expr) = self.shifted_lanes(operation) {
            return expr;
        }
        let intrinsic = self.intrinsic(operation, &format!("arm64.{mnemonic}"));
        let intrinsic = self.with_scalar_views(intrinsic, operation, &mnemonic);
        let intrinsic = Self::vector_format(intrinsic, operation);
        self.general_register_width(intrinsic, operation, &mnemonic)
    }

    /// ARM64 标量融合乘加/乘减（ARM ARM C6.2.104–111）：
    /// fmadd = Sa + Sn * Sm；fmsub = Sa - Sn * Sm；fnmadd = -(Sa + Sn * Sm)；fnmsub = Sn * Sm - Sa。
    fn scalar_fma(
        &mut self,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(mnemonic, "fmadd" | "fmsub" | "fnmadd" | "fnmsub")
            || operation.inputs.len() != 3
        {
            return None;
        }
        let evidence = operation.evidence.clone();
        let width = match attr(operation, "fp-source-width")
            .or_else(|| attr(operation, "float-src-width"))
        {
            Some("32") => 32,
            Some("64") => 64,
            _ => match self.output_type(operation) {
                TypeConstraint::Float {
                    width: w @ (32 | 64),
                    ..
                } => w,
                _ => 32,
            },
        };
        let float_type = float_ty(width, &evidence);
        let sn = self.scalar_float_operand(self.value(operation.inputs[0]), width, &evidence);
        let sm = self.scalar_float_operand(self.value(operation.inputs[1]), width, &evidence);
        let sa = self.scalar_float_operand(self.value(operation.inputs[2]), width, &evidence);
        let product = binary_expr("*f", sn, sm, float_type.clone(), &evidence);
        match mnemonic {
            "fmadd" => Some(binary_expr("+f", sa, product, float_type, &evidence)),
            "fmsub" => Some(binary_expr("-f", sa, product, float_type, &evidence)),
            "fnmadd" => Some(unary_expr(
                "-",
                binary_expr("+f", sa, product, float_type.clone(), &evidence),
                float_type,
                &evidence,
            )),
            "fnmsub" => Some(binary_expr("-f", product, sa, float_type, &evidence)),
            _ => None,
        }
    }

    fn scalar_float_operand(
        &mut self,
        operand: Arc<SemanticExpression>,
        width_bits: i32,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if width_bits == 32
            && matches!(&operand.ty, TypeConstraint::Float { width, .. } if *width > 32)
        {
            return Self::word_lane(operand);
        }
        if width_bits == 64
            && matches!(&operand.ty, TypeConstraint::Float { width, .. } if *width > 64)
        {
            return Self::typed_lane(self.compound_lane(operand, 0, evidence, 8), 8);
        }
        if matches!(&operand.ty, TypeConstraint::ManagedValue { .. }) {
            let abi = self.resolvers.abi.as_deref();
            if super::hfa_value_packing::HfaValuePacking::homogeneous_count(&operand.ty, abi) > 1 {
                let element = super::hfa_value_packing::HfaValuePacking::element_type(
                    &operand.ty,
                    abi,
                    evidence,
                );
                return super::hfa_value_packing::HfaValuePacking::compound_part(
                    &operand, 0, &element, evidence,
                );
            }
        }
        operand
    }

    /// <c>extr Rd, Rn, Rm, #lsb</c>（双寄存器拼接右移；<c>Rn == Rm</c> 即循环右移 <c>ror</c>）：
    /// 对常位移 <c>0 &lt; lsb &lt; W</c> 正规降层为按位逻辑拼接，避免残留 <c>arm64.extr</c>。
    fn lower_extract_bitfield(
        &mut self,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Option<Arc<SemanticExpression>> {
        if mnemonic != "extr" || operation.inputs.len() != 3 {
            return None;
        }
        let lsb_raw = self.source.values.get(&operation.inputs[2])?.constant?;
        let lsb = lsb_raw as i64;
        let width = if !operation.outputs.is_empty()
            && let Some(output_value) = self.source.values.get(&operation.outputs[0])
            && matches!(output_value.width, 32 | 64)
        {
            output_value.width
        } else {
            match self.output_type(operation) {
                TypeConstraint::Integer {
                    width: bits @ (32 | 64),
                    ..
                } => bits,
                _ => 64,
            }
        };
        if lsb <= 0 || lsb >= i64::from(width) {
            return None;
        }
        let evidence = operation.evidence.clone();
        let unsigned_type = int_ty(width, Signedness::Unsigned, &evidence);
        let mut high = self.value(operation.inputs[0]);
        let mut low = self.value(operation.inputs[1]);
        if width == 64 {
            high = self.zero_extend_32bit_register_write(operation.inputs[0], high, &evidence);
            low = self.zero_extend_32bit_register_write(operation.inputs[1], low, &evidence);
        }
        let shift_right = const_i64(lsb, int_ty(32, Signedness::Signed, &evidence), &evidence);
        let shift_left = const_i64(
            i64::from(width) - lsb,
            int_ty(32, Signedness::Signed, &evidence),
            &evidence,
        );
        let left_part = binary_expr("<<", high, shift_left, unsigned_type.clone(), &evidence);
        let right_part = binary_expr(">>u", low, shift_right, unsigned_type.clone(), &evidence);
        Some(binary_expr(
            "|",
            left_part,
            right_part,
            unsigned_type,
            &evidence,
        ))
    }

    /// ARM64 NEON 逐 lane 浮点精度窄化 / 宽化（ARM ARM C7.2.72–73）：fcvtn / fcvtn2 / fcvtl / fcvtl2。
    /// 逐 lane 降层为标准 insert.compound_part + float_convert。
    fn converted_float_lanes(
        &mut self,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(mnemonic, "fcvtn" | "fcvtn2" | "fcvtl" | "fcvtl2") {
            return None;
        }
        let text = attr(operation, "operand-text").unwrap_or("");
        let (dst_element_bytes, dst_lanes) = VectorFormatEvidence::parse(text)?;
        let evidence = operation.evidence.clone();
        match mnemonic {
            "fcvtn" if dst_element_bytes == 4 && dst_lanes == 2 && !operation.inputs.is_empty() => {
                let source = self.value(operation.inputs[0]);
                let f32_ty = float_ty(32, &evidence);
                let mut packed = const_zero_u64(float_ty(64, &evidence), &evidence);
                for lane in 0..2 {
                    let src_lane =
                        Self::typed_lane(self.compound_lane(source.clone(), lane, &evidence, 8), 8);
                    let converted =
                        unary_expr("float_convert", src_lane, f32_ty.clone(), &evidence);
                    packed = Self::insert_lane(packed, lane, converted, &evidence, 0);
                }
                Some(packed)
            }
            "fcvtn2" if dst_element_bytes == 4 && dst_lanes == 4 && operation.inputs.len() >= 2 => {
                let mut packed = self.value(operation.inputs[0]);
                let source = self.value(operation.inputs[1]);
                let f32_ty = float_ty(32, &evidence);
                for lane in 0..2 {
                    let src_lane =
                        Self::typed_lane(self.compound_lane(source.clone(), lane, &evidence, 8), 8);
                    let converted =
                        unary_expr("float_convert", src_lane, f32_ty.clone(), &evidence);
                    packed = Self::insert_lane(packed, lane + 2, converted, &evidence, 0);
                }
                Some(packed)
            }
            "fcvtl" | "fcvtl2"
                if dst_element_bytes == 8 && dst_lanes == 2 && !operation.inputs.is_empty() =>
            {
                let source = self.value(operation.inputs[0]);
                let base_lane = if mnemonic == "fcvtl2" { 2 } else { 0 };
                let f64_ty = float_ty(64, &evidence);
                let mut packed = const_zero_u64(float_ty(128, &evidence), &evidence);
                for lane in 0..2 {
                    let src_lane = Self::typed_lane(
                        self.compound_lane(source.clone(), base_lane + lane, &evidence, 4),
                        4,
                    );
                    let converted =
                        unary_expr("float_convert", src_lane, f64_ty.clone(), &evidence);
                    packed = Self::insert_lane(packed, lane, converted, &evidence, 8);
                }
                Some(packed)
            }
            _ => None,
        }
    }

    /// 向量乘加 / 乘减（<c>mla</c> / <c>mls</c> / <c>fmla</c> / <c>fmls</c>）：逐 lane 拆成普通乘加再插回。
    fn packed_multiply_accumulate(
        &mut self,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(mnemonic, "mla" | "mls" | "fmla" | "fmls") || operation.inputs.len() != 3 {
            return None;
        }
        let is_float = mnemonic.starts_with('f');
        let is_sub = mnemonic.ends_with('s');
        let text = attr(operation, "operand-text").unwrap_or("");
        let (element_bytes, lanes) = VectorFormatEvidence::parse(text).unwrap_or((0, 0));
        if is_float {
            if !(element_bytes == 4 && matches!(lanes, 2 | 4) || element_bytes == 8 && lanes == 2) {
                return None;
            }
        } else if element_bytes != 4 || !matches!(lanes, 2 | 4) {
            return None;
        }
        let evidence = operation.evidence.clone();
        let element_bits = element_bytes * 8;
        let acc = self.value(operation.inputs[0]);
        let left = self.value(operation.inputs[1]);
        let right = self.value(operation.inputs[2]);
        let has_indexed_right = attr_contains_key(operation, "input-lane-2");
        if is_float {
            let scalar = float_ty(element_bits, &evidence);
            let broadcast = has_indexed_right.then(|| self.lane_input(operation, 2, Some(&scalar)));
            let mut packed = if self.covers_lanes(&acc, lanes, element_bytes) {
                acc.clone()
            } else {
                const_zero_u64(float_ty(lanes * element_bits, &evidence), &evidence)
            };
            for lane in 0..lanes {
                let acc_lane = Self::typed_lane(
                    self.compound_lane(acc.clone(), lane, &evidence, element_bytes),
                    element_bytes,
                );
                let left_lane = Self::typed_lane(
                    self.compound_lane(left.clone(), lane, &evidence, element_bytes),
                    element_bytes,
                );
                let right_lane = match &broadcast {
                    Some(b) => b.clone(),
                    None => Self::typed_lane(
                        self.compound_lane(right.clone(), lane, &evidence, element_bytes),
                        element_bytes,
                    ),
                };
                let product = binary_expr("*f", left_lane, right_lane, scalar.clone(), &evidence);
                let combined = binary_expr(
                    if is_sub { "-f" } else { "+f" },
                    acc_lane,
                    product,
                    scalar.clone(),
                    &evidence,
                );
                packed = Self::insert_lane(
                    packed,
                    lane,
                    combined,
                    &evidence,
                    if element_bytes == 8 { 8 } else { 0 },
                );
            }
            return Some(packed);
        }

        let int_element = int_ty(32, Signedness::Unknown, &evidence);
        let int_broadcast = if has_indexed_right {
            let raw_right = self.lane_input(operation, 2, Some(&int_element));
            // C#：广播读若是 load.compound_part，改定型为 intElement 并记 AccessWidth=4。
            Some(
                if matches!(&raw_right.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
                {
                    Arc::new(SemanticExpression {
                        kind: Self::typed_lane(raw_right.clone(), 4).kind.clone(),
                        ty: int_element.clone(),
                        evidence: raw_right.evidence.clone(),
                    })
                } else {
                    raw_right
                },
            )
        } else {
            None
        };
        let mut int_packed = const_zero_u64(float_ty(lanes * 32, &evidence), &evidence);
        for lane in 0..lanes {
            let acc_lane = self.integer_lane(acc.clone(), lane, &evidence, 4);
            let left_lane = self.integer_lane(left.clone(), lane, &evidence, 4);
            let right_lane = match &int_broadcast {
                Some(b) => b.clone(),
                None => self.integer_lane(right.clone(), lane, &evidence, 4),
            };
            let product = binary_expr("*", left_lane, right_lane, int_element.clone(), &evidence);
            let combined = binary_expr(
                if is_sub { "-" } else { "+" },
                acc_lane,
                product,
                int_element.clone(),
                &evidence,
            );
            int_packed = Self::insert_lane(int_packed, lane, combined, &evidence, 0);
        }
        Some(int_packed)
    }

    /// 只作用于通用寄存器的整数运算（<c>ror</c>）：结果宽度就是目的寄存器的宽度（w 是 32 位、x 是 64 位）。
    fn general_register_width(
        &mut self,
        lowered: Arc<SemanticExpression>,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Arc<SemanticExpression> {
        if !matches!(
            mnemonic,
            "ror" | "adc" | "adcs" | "sbc" | "sbcs" | "ngc" | "ngcs"
        ) || !matches!(&lowered.ty, TypeConstraint::Unknown { .. })
            || operation.outputs.len() != 1
        {
            return lowered;
        }
        let Some(operands) = attr(operation, "operand-text") else {
            return lowered;
        };
        let width = match self.try_get_operand_register_width(Some(operands)) {
            Some(width) if matches!(width, 32 | 64) => width,
            _ => {
                let Some(register) = operands
                    .split(',')
                    .next()
                    .map(str::trim)
                    .filter(|r| r.len() >= 2)
                else {
                    return lowered;
                };
                if !matches!(register.chars().next(), Some('w' | 'W' | 'x' | 'X'))
                    || !register[1..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_digit())
                {
                    return lowered;
                }
                if matches!(register.chars().next(), Some('w' | 'W')) {
                    32
                } else {
                    64
                }
            }
        };
        Arc::new(SemanticExpression {
            kind: lowered.kind.clone(),
            ty: int_ty(width, Signedness::Unknown, &lowered.evidence),
            evidence: lowered.evidence.clone(),
        })
    }

    /// 按向量逐元素移位（ushl / sshl 立即数右移 sshr / ushr）：逐 lane 降层。
    /// 缓存键为 `source_operation.0`（见文件头假设）。
    fn shifted_lanes(&mut self, operation: &SsaOperation) -> Option<Arc<SemanticExpression>> {
        let key = operation.source_operation.0.abs() as usize;
        if let Some(known) = self.shifted_lanes.get(&key) {
            return known.clone();
        }
        let mut packed: Option<Arc<SemanticExpression>> = None;
        let mnemonic = attr_string(operation, "mnemonic");
        let text = attr(operation, "operand-text").unwrap_or("");
        if matches!(mnemonic.as_deref(), Some("ushl" | "sshl"))
            && operation.inputs.len() == 2
            && operation.outputs.len() == 1
            && let Some((4, lanes @ (2 | 4))) = VectorFormatEvidence::parse(text)
        {
            let evidence = operation.evidence.clone();
            let mut current = const_zero_u64(float_ty(lanes * 32, &evidence), &evidence);
            let mut ok = true;
            for lane in 0..lanes {
                match self.simd_element(operation.outputs[0], 32, lane, 0) {
                    Some(element) => {
                        current = Self::insert_lane(current, lane, element, &evidence, 0);
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                packed = Some(current);
            }
        } else if matches!(mnemonic.as_deref(), Some("sshr" | "ushr"))
            && operation.inputs.len() == 2
            && operation.outputs.len() == 1
            && let Some(shift_imm) = self.constant_of(operation.inputs[1])
            && let Some(elem_bytes @ (4 | 8)) = Self::try_element_bytes(operation)
            && let Some(imm_lanes @ (2 | 4)) = Self::try_simd_lane_count(operation)
                .or_else(|| VectorFormatEvidence::parse(text).map(|(_, count)| count))
        {
            // NEON 立即数右移（sshr / ushr，32/64 位 lane）：逐 lane 展开成算术右移 >> / 逻辑右移 >>u。
            let evidence = operation.evidence.clone();
            let elem_bits = elem_bytes * 8;
            let signed = mnemonic.as_deref() == Some("sshr");
            let shift_amount = shift_imm as i32;
            let shift_op = if signed { ">>" } else { ">>u" };
            let lane_type = int_ty(
                elem_bits,
                if signed {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                },
                &evidence,
            );
            let count_type = int_ty(32, Signedness::Signed, &evidence);
            let source_expr = self.value(operation.inputs[0]);
            let zero_ty = if elem_bytes == 8 {
                int_ty(imm_lanes * elem_bits, Signedness::Unknown, &evidence)
            } else {
                float_ty(imm_lanes * elem_bits, &evidence)
            };
            let mut current = const_zero_u64(zero_ty, &evidence);
            for lane in 0..imm_lanes {
                let lane_source = self
                    .simd_element(operation.inputs[0], elem_bits, lane, 0)
                    .unwrap_or_else(|| {
                        self.integer_lane(source_expr.clone(), lane, &evidence, elem_bytes)
                    });
                let shifted_lane = if shift_amount <= 0 {
                    lane_source
                } else if shift_amount >= elem_bits && !signed {
                    const_i64(0, lane_type.clone(), &evidence)
                } else if shift_amount >= elem_bits {
                    binary_expr(
                        ">>",
                        lane_source,
                        const_i64(i64::from(elem_bits - 1), count_type.clone(), &evidence),
                        lane_type.clone(),
                        &evidence,
                    )
                } else {
                    binary_expr(
                        shift_op,
                        lane_source,
                        const_i64(i64::from(shift_amount), count_type.clone(), &evidence),
                        lane_type.clone(),
                        &evidence,
                    )
                };
                current = Self::insert_lane(
                    current,
                    lane,
                    shifted_lane,
                    &evidence,
                    if elem_bytes == 8 { 8 } else { 0 },
                );
            }
            packed = Some(current);
        }

        self.shifted_lanes.insert(key, packed.clone());
        packed
    }

    /// 无符号扩宽（ushll / uxtl）逐元素作用：只认不移位的扩宽；带符号扩宽只认比较掩码。
    fn widened_lanes(
        &mut self,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(mnemonic, "ushll" | "uxtl" | "sshll") || operation.inputs.is_empty() {
            return None;
        }
        let text = attr(operation, "operand-text").unwrap_or("");
        let (elem_bytes, lanes) = VectorFormatEvidence::parse(text)?;
        if elem_bytes != 4 || !matches!(lanes, 2 | 4) {
            return None;
        }
        // 只认不移位的扩宽（`ushll …, #0` / `uxtl`）：带移位的没有见到实例。
        // C# `ConstantOf(...) is not 0UL`：非常量（None）同样不认。
        if operation.inputs.len() > 1 && self.constant_of(operation.inputs[1]) != Some(0) {
            return None;
        }
        let evidence = operation.evidence.clone();
        let element = int_ty(32, Signedness::Unsigned, &evidence);
        let mut packed = const_zero_u64(float_ty(lanes * 32, &evidence), &evidence);
        for lane in 0..lanes {
            // 带符号的扩宽（sshll / sxtl）只认比较掩码：全 0 / 全 1 的元素截掉高半再按符号扩回来还是原来那条掩码 lane。
            let widened = if mnemonic.starts_with('s') {
                self.mask_lane(operation.inputs[0], 16, lane, 0)
            } else {
                self.simd_element(operation.inputs[0], 16, lane, 0)
                    .map(|half| unary_expr("zero_extend", half, element.clone(), &evidence))
            }?;
            packed = Self::insert_lane(packed, lane, widened, &evidence, 0);
        }
        Some(packed)
    }

    /// SIMD 值第 lane 个 bits 位元素是某条 32 位比较掩码 lane 截下来的一段：给出那条掩码 lane。
    fn mask_lane(
        &mut self,
        value: SsaValueId,
        bits: i32,
        lane: i32,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 16 {
            return None;
        }
        let Some(definition) = self.definition(value).cloned() else {
            return None;
        };
        let parse =
            |op: &SsaOperation| VectorFormatEvidence::parse(attr(op, "operand-text").unwrap_or(""));
        match definition.opcode {
            MachineOpcode::Opaque if attr(&definition, "family") == Some("simd-compare") => {
                if bits == 32
                    && let Some((4, count)) = parse(&definition)
                    && lane < count
                {
                    let evidence = definition.evidence.clone();
                    let lowered = self.value(value);
                    return Some(self.integer_lane(lowered, lane, &evidence, 4));
                }
                None
            }
            MachineOpcode::Opaque
                if attr(&definition, "mnemonic") == Some("xtn")
                    && definition.inputs.len() == 1
                    && parse(&definition)
                        .is_some_and(|(narrow_bytes, _)| narrow_bytes * 8 == bits) =>
            {
                self.mask_lane(definition.inputs[0], 2 * bits, lane, depth + 1)
            }
            MachineOpcode::Piece
                if attr(&definition, "vector-insert") == Some("true")
                    && definition.inputs.len() == 2
                    && parse_attr_int(&definition, "element-width")
                        .is_some_and(|inserted| inserted >= bits && inserted % bits == 0)
                    && parse_attr_int(&definition, "vector-lane").is_some() =>
            {
                let inserted_bits = parse_attr_int(&definition, "element-width").unwrap();
                let inserted_lane = parse_attr_int(&definition, "vector-lane").unwrap();
                let ratio = inserted_bits / bits;
                let start_lane = inserted_lane * ratio;
                let end_lane = start_lane + ratio;
                if lane < start_lane || lane >= end_lane {
                    return self.mask_lane(definition.inputs[0], bits, lane, depth + 1);
                }
                let source_lane = parse_attr_int(&definition, "source-lane")?;
                self.mask_lane(
                    definition.inputs[1],
                    bits,
                    source_lane * ratio + (lane - start_lane),
                    depth + 1,
                )
            }
            _ => None,
        }
    }

    /// SIMD 值第 lane 个 bits 位元素的标量式，沿 SSA 按每条指令自己的排列逐个算。
    #[allow(clippy::too_many_lines)]
    fn simd_element(
        &mut self,
        value: SsaValueId,
        bits: i32,
        lane: i32,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > 16 {
            return None;
        }
        let Some(definition) = self.definition(value).cloned() else {
            return None;
        };
        let evidence = definition.evidence.clone();
        let mnemonic = attr_string(&definition, "mnemonic");
        let m = mnemonic.as_deref();
        let unsigned = int_ty(bits, Signedness::Unsigned, &evidence);
        let lane_mask: u64 = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let parse =
            |op: &SsaOperation| VectorFormatEvidence::parse(attr(op, "operand-text").unwrap_or(""));

        // 向量的旧值就是一颗通用寄存器（SSA 把 `fmov s2, w9` 这次拷贝省了，插 lane 的底座直接是 w9）。
        if !self.in_vector_register(&[value])
            && let Some(scalar) = self.source.values.get(&value)
            && scalar.constant.is_none()
            && scalar.variable.len() >= 2
            && matches!(scalar.variable.chars().next(), Some('x' | 'w'))
            && scalar.variable[1..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit())
            && matches!(scalar.width, 32 | 64)
        {
            if (lane + 1) * bits > scalar.width {
                return None;
            }
            let width = scalar.width;
            let mut bits_of = self.value(value);
            if lane > 0 {
                bits_of = binary_expr(
                    ">>",
                    bits_of,
                    const_i64(
                        i64::from(lane * bits),
                        int_ty(32, Signedness::Signed, &evidence),
                        &evidence,
                    ),
                    int_ty(width, Signedness::Unsigned, &evidence),
                    &evidence,
                );
            }
            return Some(if bits == width {
                bits_of
            } else {
                unary_expr("truncate", bits_of, unsigned, &evidence)
            });
        }

        match definition.opcode {
            MachineOpcode::Opaque
                if m == Some("xtn")
                    && definition.inputs.len() == 1
                    && parse(&definition)
                        .is_some_and(|(narrow_bytes, _)| narrow_bytes * 8 == bits) =>
            {
                let wide = self.simd_element(definition.inputs[0], 2 * bits, lane, depth + 1)?;
                Some(unary_expr("truncate", wide, unsigned, &evidence))
            }
            MachineOpcode::Opaque
                if matches!(m, Some("bit" | "bif"))
                    && definition.inputs.len() == 3
                    && definition.inputs[0] == definition.inputs[1] =>
            {
                self.simd_element(definition.inputs[0], bits, lane, depth + 1)
            }
            // 32 位元素的整数向量算术逐元素作用：两边各取这个元素再算。
            MachineOpcode::Add | MachineOpcode::Subtract | MachineOpcode::Multiply
                if bits == 32
                    && definition.inputs.len() == 2
                    && Self::try_simd_lane_count(&definition).is_some()
                    && !attr_contains_key(&definition, "input-lane-1")
                    && Self::word_lanes(attr(&definition, "operand-text").unwrap_or("")) > lane =>
            {
                let left_element =
                    self.stored_or_computed(definition.inputs[0], bits, lane, depth)?;
                let right_element =
                    self.stored_or_computed(definition.inputs[1], bits, lane, depth)?;
                let op_name = match definition.opcode {
                    MachineOpcode::Add => "+",
                    MachineOpcode::Subtract => "-",
                    _ => "*",
                };
                if matches!(left_element.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(right_element.kind, SemanticExpressionKind::Constant { .. })
                    && let (Some(left_bits), Some(right_bits)) = (
                        SemanticConstants::try_int64(&left_element),
                        SemanticConstants::try_int64(&right_element),
                    )
                {
                    let folded = match definition.opcode {
                        MachineOpcode::Add => {
                            (left_bits as i32).wrapping_add(right_bits as i32) as u32
                        }
                        MachineOpcode::Subtract => {
                            (left_bits as i32).wrapping_sub(right_bits as i32) as u32
                        }
                        _ => (left_bits as i32).wrapping_mul(right_bits as i32) as u32,
                    };
                    return Some(const_i64(
                        i64::from(folded),
                        int_ty(32, Signedness::Unknown, &evidence),
                        &evidence,
                    ));
                }
                Some(binary_expr(
                    op_name,
                    left_element,
                    right_element,
                    int_ty(32, Signedness::Unknown, &evidence),
                    &evidence,
                ))
            }
            // 逐元素浮点转整数（`fcvtzs v0.2s, v0.2s`，不带定点小数位）。
            _ if matches!(m, Some("fcvtzs" | "fcvtzu"))
                && bits == 32
                && definition.inputs.len() == 1
                && Self::word_lanes(attr(&definition, "operand-text").unwrap_or("")) > lane =>
            {
                let source = self.value(definition.inputs[0]);
                let lane_expr = Self::word_lane(self.compound_lane(source, lane, &evidence, 4));
                Some(unary_expr(
                    "float_convert",
                    lane_expr,
                    int_ty(
                        32,
                        if m == Some("fcvtzs") {
                            Signedness::Signed
                        } else {
                            Signedness::Unsigned
                        },
                        &evidence,
                    ),
                    &evidence,
                ))
            }
            // 扩宽（sshll / ushll / sxtl / uxtl）：第 k 个宽元素是源第 k 个窄元素按符号 / 零扩展。
            MachineOpcode::Opaque
                if matches!(m, Some("sshll" | "ushll" | "sxtl" | "uxtl"))
                    && !definition.inputs.is_empty()
                    && (definition.inputs.len() == 1
                        || self.constant_of(definition.inputs[1]) == Some(0))
                    && parse(&definition).is_some_and(|(wide_bytes, _)| wide_bytes * 8 == bits)
                    && matches!(bits, 32 | 64) =>
            {
                let signed_widen = m.is_some_and(|name| name.starts_with('s'));
                if signed_widen
                    && bits == 64
                    && let Some(mut mask_lane) = self.compare_lane(definition.inputs[0], lane)
                {
                    mask_lane = Arc::new(SemanticExpression {
                        kind: mask_lane.kind.clone(),
                        ty: int_ty(bits, Signedness::Unknown, &evidence),
                        evidence: mask_lane.evidence.clone(),
                    });
                    return Some(mask_lane);
                }
                let narrow = self.simd_element(definition.inputs[0], bits / 2, lane, depth + 1)?;
                Some(unary_expr(
                    if signed_widen {
                        "sign_extend"
                    } else {
                        "zero_extend"
                    },
                    narrow,
                    int_ty(
                        bits,
                        if signed_widen {
                            Signedness::Signed
                        } else {
                            Signedness::Unsigned
                        },
                        &evidence,
                    ),
                    &evidence,
                ))
            }
            // 按位选择（bit / bif / bsl）按任何元素宽切开。
            MachineOpcode::Opaque
                if matches!(m, Some("bit" | "bif" | "bsl"))
                    && definition.inputs.len() == 3
                    && matches!(bits, 32 | 64) =>
            {
                let mut parts = Vec::new();
                for index in 0..3 {
                    parts.push(self.simd_element(
                        definition.inputs[index],
                        bits,
                        lane,
                        depth + 1,
                    )?);
                }
                let name = format!("arm64.{}", m.unwrap());
                Some(intrinsic_expr(
                    &name,
                    parts,
                    int_ty(bits, Signedness::Unknown, &evidence),
                    &evidence,
                    0,
                ))
            }
            // 通用寄存器广播进各元素（dup v1.2d, x8）。
            MachineOpcode::Opaque
                if m == Some("dup")
                    && !definition.inputs.is_empty()
                    && !self.in_vector_register(&[definition.inputs[0]])
                    && parse(&definition).is_some_and(|(dup_bytes, _)| dup_bytes * 8 == bits) =>
            {
                if let Some(duplicated) = self.constant_of(definition.inputs[0]) {
                    return Some(const_i64(
                        (duplicated & lane_mask) as i64,
                        int_ty(bits, Signedness::Unknown, &evidence),
                        &evidence,
                    ));
                }
                let dup_source = self.source.values.get(&definition.inputs[0])?;
                if !matches!(dup_source.width, 32 | 64) {
                    return None;
                }
                let width = dup_source.width;
                let source_value = self.value(definition.inputs[0]);
                if bits == width {
                    Some(source_value)
                } else if bits < width {
                    Some(unary_expr("truncate", source_value, unsigned, &evidence))
                } else {
                    None
                }
            }
            // 按向量逐元素移位（ushl / sshl）：移位量按有符号数，负数是右移（ARM ARM）。
            MachineOpcode::Opaque
                if matches!(m, Some("ushl" | "sshl"))
                    && definition.inputs.len() == 2
                    && parse(&definition)
                        .is_some_and(|(shifted_bytes, _)| shifted_bytes * 8 == bits)
                    && self
                        .constant_simd_element(definition.inputs[1], bits, lane, depth + 1)
                        .is_some() =>
            {
                let shift_element = self
                    .constant_simd_element(definition.inputs[1], bits, lane, depth + 1)
                    .unwrap();
                let amount = (shift_element as u8) as i8 as i32;
                let shifted = self.simd_element(definition.inputs[0], bits, lane, depth + 1)?;
                let signed = m.is_some_and(|name| name.starts_with('s'));
                let count = int_ty(32, Signedness::Signed, &evidence);
                let lane_type = int_ty(
                    bits,
                    if signed {
                        Signedness::Signed
                    } else {
                        Signedness::Unsigned
                    },
                    &evidence,
                );
                if amount == 0 {
                    Some(shifted)
                } else if amount >= bits {
                    Some(const_i64(0, unsigned, &evidence))
                } else if amount < 0 && -amount >= bits && !signed {
                    Some(const_i64(0, unsigned, &evidence))
                } else if amount < 0 && -amount >= bits {
                    Some(binary_expr(
                        ">>",
                        shifted,
                        const_i64(i64::from(bits - 1), count, &evidence),
                        lane_type,
                        &evidence,
                    ))
                } else if amount > 0 {
                    Some(binary_expr(
                        "<<",
                        shifted,
                        const_i64(i64::from(amount), count, &evidence),
                        lane_type,
                        &evidence,
                    ))
                } else {
                    Some(binary_expr(
                        if signed { ">>" } else { ">>u" },
                        shifted,
                        const_i64(i64::from(-amount), count, &evidence),
                        lane_type,
                        &evidence,
                    ))
                }
            }
            MachineOpcode::Opaque
                if matches!(m, Some("shl" | "sshr" | "ushr"))
                    && definition.inputs.len() == 2
                    && self.constant_of(definition.inputs[1]).is_some()
                    && Self::try_element_bytes(&definition).is_some_and(|eb| eb * 8 == bits) =>
            {
                let imm_amount = self.constant_of(definition.inputs[1]).unwrap();
                let source_lane = self.simd_element(definition.inputs[0], bits, lane, depth + 1)?;
                let amount = imm_amount as i32;
                let signed = m == Some("sshr");
                let count = int_ty(32, Signedness::Signed, &evidence);
                let lane_type = int_ty(
                    bits,
                    if signed {
                        Signedness::Signed
                    } else {
                        Signedness::Unsigned
                    },
                    &evidence,
                );
                if amount <= 0 {
                    return Some(source_lane);
                }
                if m == Some("shl") {
                    return Some(if amount >= bits {
                        const_i64(0, unsigned, &evidence)
                    } else {
                        binary_expr(
                            "<<",
                            source_lane,
                            const_i64(i64::from(amount), count, &evidence),
                            lane_type,
                            &evidence,
                        )
                    });
                }
                Some(if amount >= bits {
                    if signed {
                        binary_expr(
                            ">>",
                            source_lane,
                            const_i64(i64::from(bits - 1), count, &evidence),
                            lane_type,
                            &evidence,
                        )
                    } else {
                        const_i64(0, unsigned, &evidence)
                    }
                } else {
                    binary_expr(
                        if signed { ">>" } else { ">>u" },
                        source_lane,
                        const_i64(i64::from(amount), count, &evidence),
                        lane_type,
                        &evidence,
                    )
                })
            }
            MachineOpcode::And | MachineOpcode::Or | MachineOpcode::Xor
                if definition.inputs.len() == 2
                    && self.in_vector_register(&definition.outputs)
                    && 64 % bits == 0 =>
            {
                let op_name = match definition.opcode {
                    MachineOpcode::And => "&",
                    MachineOpcode::Or => "|",
                    _ => "^",
                };
                // 一边是常量、另一边算得出。
                let left_const = self.constant_of(definition.inputs[0]);
                let right_const = self.constant_of(definition.inputs[1]);
                let shift = (lane * bits % 64) as u32;
                let left_masked = left_const.map(|pattern| (pattern >> shift) & lane_mask);
                let right_masked = right_const.map(|pattern| (pattern >> shift) & lane_mask);
                let left_element = if left_masked.is_none() {
                    self.simd_element(definition.inputs[0], bits, lane, depth + 1)
                } else {
                    None
                };
                let right_element = if right_masked.is_none() {
                    self.simd_element(definition.inputs[1], bits, lane, depth + 1)
                } else {
                    None
                };
                let operand = left_element.clone().or_else(|| right_element.clone());
                let mask = left_masked.or(right_masked);
                let Some(operand) = operand else {
                    return None;
                };
                let Some(mask) = mask else {
                    return None;
                };
                // C# 的守卫：两边恰一边是常量（算出的那侧非空、常量那侧为空）。
                if (left_element.is_some() == left_masked.is_some())
                    || (right_element.is_some() == right_masked.is_some())
                {
                    return None;
                }
                match (op_name, mask) {
                    ("&", 0) => Some(const_i64(0, unsigned, &evidence)),
                    ("&", _) if mask == lane_mask => Some(operand),
                    ("|" | "^", 0) => Some(operand),
                    // 截宽之后再掩：掩码在 lane 宽以内，截不截一样，直接掩原值，少一层转换。
                    ("&", _) if matches!(&operand.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "truncate") =>
                    {
                        let whole = match &operand.kind {
                            SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                            _ => unreachable!(),
                        };
                        Some(binary_expr(
                            "&",
                            whole,
                            const_i64(mask as i64, unsigned.clone(), &evidence),
                            unsigned,
                            &evidence,
                        ))
                    }
                    _ => Some(binary_expr(
                        op_name,
                        operand,
                        const_i64(mask as i64, unsigned.clone(), &evidence),
                        unsigned,
                        &evidence,
                    )),
                }
            }
            MachineOpcode::Piece
                if attr(&definition, "vector-insert") == Some("true")
                    && definition.inputs.len() == 2
                    && parse_attr_int(&definition, "element-width").is_some()
                    && parse_attr_int(&definition, "vector-lane").is_some() =>
            {
                let inserted_bits = parse_attr_int(&definition, "element-width").unwrap();
                let inserted_lane = parse_attr_int(&definition, "vector-lane").unwrap();
                // 插进来的元素盖不到要的这一段：照旧是插入之前的值。
                if (inserted_lane + 1) * inserted_bits <= lane * bits
                    || (lane + 1) * bits <= inserted_lane * inserted_bits
                {
                    return self.simd_element(definition.inputs[0], bits, lane, depth + 1);
                }
                if attr_contains_key(&definition, "memory-element") {
                    return None;
                }
                // 从另一颗向量的某个元素搬进来（INS (element) 按位拷贝）。
                if let Some(source_element) = parse_attr_int(&definition, "source-lane") {
                    let within = lane * bits - inserted_lane * inserted_bits;
                    return (within >= 0
                        && within + bits <= inserted_bits
                        && (source_element * inserted_bits + within) % bits == 0)
                        .then(|| {
                            self.simd_element(
                                definition.inputs[1],
                                bits,
                                (source_element * inserted_bits + within) / bits,
                                depth + 1,
                            )
                        })
                        .flatten();
                }
                if inserted_bits != bits {
                    return None;
                }
                if self.in_vector_register(&[definition.inputs[1]]) {
                    return None;
                }
                Some(unary_expr(
                    "truncate",
                    self.value(definition.inputs[1]),
                    unsigned,
                    &evidence,
                ))
            }
            // `dup v.4s, w` / `fmov s, w`：通用寄存器的位进向量（常量广播）。
            MachineOpcode::Copy
                if definition.inputs.len() == 1
                    && attr(&definition, "vector-splat") == Some("true")
                    && self.constant_of(definition.inputs[0]).is_some()
                    && parse(&definition)
                        .is_some_and(|(splat_bytes, _)| splat_bytes * 8 == bits) =>
            {
                let splatted = self.constant_of(definition.inputs[0]).unwrap();
                Some(const_i64(
                    (splatted & lane_mask) as i64,
                    int_ty(bits, Signedness::Unknown, &evidence),
                    &evidence,
                ))
            }
            MachineOpcode::Copy | MachineOpcode::BitCast
                if definition.inputs.len() == 1
                    && !self.in_vector_register(&definition.inputs)
                    && self
                        .source
                        .values
                        .get(&definition.inputs[0])
                        .is_some_and(|general| matches!(general.width, 32 | 64)) =>
            {
                let general_width = self.source.values.get(&definition.inputs[0]).unwrap().width;
                let splat = definition.opcode == MachineOpcode::Copy
                    && attr(&definition, "vector-splat") == Some("true");
                if (splat && bits != 32 && bits != general_width)
                    || (!splat && (lane + 1) * bits > general_width && lane * bits < general_width)
                {
                    return None;
                }
                if !splat && lane * bits >= general_width {
                    return Some(const_i64(0, unsigned, &evidence));
                }
                let offset = if splat { 0 } else { lane * bits };
                if let Some(const_gpr) = self.constant_of(definition.inputs[0]) {
                    return Some(const_i64(
                        ((const_gpr >> (offset as u32)) & lane_mask) as i64,
                        unsigned,
                        &evidence,
                    ));
                }
                let mut source = self.value(definition.inputs[0]);
                if offset > 0 {
                    source = binary_expr(
                        ">>u",
                        source,
                        const_i64(
                            i64::from(offset),
                            int_ty(32, Signedness::Signed, &evidence),
                            &evidence,
                        ),
                        int_ty(general_width, Signedness::Unsigned, &evidence),
                        &evidence,
                    );
                }
                Some(if bits == general_width {
                    source
                } else {
                    unary_expr("truncate", source, unsigned, &evidence)
                })
            }
            _ => {
                if bits == 32 && self.is_integer_lane_vector(value) {
                    let lowered = self.value(value);
                    return Some(self.integer_lane(lowered, lane, &evidence, 4));
                }
                None
            }
        }
    }

    /// 操作数的这条 lane：寄存器里的立即数 / 只读段上读来的常量，否则沿定义接着算。
    fn stored_or_computed(
        &mut self,
        input: SsaValueId,
        bits: i32,
        lane: i32,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(stored) = self.stored_simd_element(input, bits, lane) {
            let evidence = self
                .definition(input)
                .map(|def| def.evidence.clone())
                .unwrap_or_default();
            return Some(const_i64(
                stored as i64,
                int_ty(bits, Signedness::Unknown, &evidence),
                &evidence,
            ));
        }
        self.simd_element(input, bits, lane, depth + 1)
    }

    /// 比较指令（fcmgt 一族，32 位元素）的第 lane 条：两颗输入各取那条 lane 再比。
    fn compare_lane(&mut self, value: SsaValueId, lane: i32) -> Option<Arc<SemanticExpression>> {
        let Some(compare) = self.definition(value).cloned() else {
            return None;
        };
        if attr(&compare, "family") != Some("simd-compare") {
            return None;
        }
        let name = attr_string(&compare, "mnemonic")?;
        if lane >= Self::word_lanes(attr(&compare, "operand-text").unwrap_or("")) {
            return None;
        }
        let evidence = compare.evidence.clone();
        let mut arguments = Vec::new();
        for input in compare.inputs.iter() {
            let lowered = self.value(*input);
            arguments.push(self.input_lane(lowered, lane, &evidence, 4));
        }
        Some(intrinsic_expr(
            &format!("arm64.{name}"),
            arguments,
            int_ty(32, Signedness::Unknown, &evidence),
            &evidence,
            0,
        ))
    }

    /// SIMD 值第 lane 个 bits 位元素是常量时给出它的位。
    fn constant_simd_element(
        &mut self,
        value: SsaValueId,
        bits: i32,
        lane: i32,
        depth: i32,
    ) -> Option<u64> {
        if !matches!(bits, 8 | 16 | 32 | 64) || lane < 0 {
            return None;
        }
        let mask: u64 = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        if let Some(stored) = self.stored_simd_element(value, bits, lane) {
            return Some(stored);
        }
        if self.constant_of(value).is_some() {
            return None;
        }
        let mut computed = self.simd_element(value, bits, lane, depth)?;
        while matches!(&computed.kind, SemanticExpressionKind::Unary { operator, operand: _ }
            if matches!(operator.as_ref(), "truncate" | "zero_extend"))
        {
            computed = match &computed.kind {
                SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                _ => unreachable!(),
            };
        }
        let bits_value = SemanticConstants::try_int64(&computed)?;
        Some((bits_value as u64) & mask)
    }

    /// 不用算的常量元素：寄存器里的立即数（movi）的那一段，或只读段上的一次读里的那几个字节。
    fn stored_simd_element(&mut self, value: SsaValueId, bits: i32, lane: i32) -> Option<u64> {
        if !matches!(bits, 8 | 16 | 32 | 64) || lane < 0 {
            return None;
        }
        let mask: u64 = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        if let Some(immediate) = self.constant_of(value) {
            return (lane * bits < 64).then(|| (immediate >> (lane * bits)) & mask);
        }
        let address = self.try_rodata_address(value, 0)?;
        let constants = self.resolvers.constants.as_ref()?;
        let read_address = address + ((lane * bits / 8) as u64);
        let size = bits / 8;
        if !constants.is_read_only(read_address, size) {
            return None;
        }
        let data = constants.try_read(read_address, size)?;
        if data.len() != size as usize {
            return None;
        }
        let mut read: u64 = 0;
        for index in (0..data.len()).rev() {
            read = (read << 8) | u64::from(data[index]);
        }
        Some(read)
    }

    /// 这几个值都在 SIMD 寄存器里（v / q / d / s / h / b）。
    fn in_vector_register(&self, values: &[SsaValueId]) -> bool {
        !values.is_empty()
            && values.iter().all(|value| {
                self.source.values.get(value).is_some_and(|described| {
                    described.constant.is_none()
                        && described.variable.len() >= 2
                        && matches!(
                            described.variable.chars().next(),
                            Some('v' | 'q' | 'd' | 's' | 'h' | 'b')
                        )
                        && described.variable[1..]
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_ascii_digit())
                })
            })
    }

    /// 32 位元素的两路置换（zip1 / uzp1 / trn1 …）与 rev64：只搬 lane，直接写成逐 lane 的插入。
    fn lane_permutation(
        &mut self,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Option<Arc<SemanticExpression>> {
        if mnemonic == "ext" {
            return self.lane_rotation(operation);
        }
        let lanes = Self::word_lanes(attr(operation, "operand-text").unwrap_or(""));
        // `rev64 v0.2s, v1.2s`：每个 64 位双字里的 32 位元素倒序，即相邻两条 lane 对调。
        if mnemonic == "rev64" && lanes > 0 && operation.inputs.len() == 1 {
            let source = self.value(operation.inputs[0]);
            let mut swapped = const_zero_u64(
                float_ty(lanes * 32, &operation.evidence),
                &operation.evidence,
            );
            for lane in 0..lanes {
                let lane_expr = self.input_lane(source.clone(), lane ^ 1, &operation.evidence, 4);
                swapped = Self::insert_lane(swapped, lane, lane_expr, &operation.evidence, 0);
            }
            return Some(swapped);
        }
        if lanes == 0 || operation.inputs.len() != 2 {
            return None;
        }
        // 每条结果 lane 的来源：(第几个操作数, 第几条 lane)。
        let order: Vec<(usize, i32)> = match (mnemonic, lanes) {
            ("zip1" | "uzp1" | "trn1", 2) => vec![(0, 0), (1, 0)],
            ("zip2" | "uzp2" | "trn2", 2) => vec![(0, 1), (1, 1)],
            ("zip1", 4) => vec![(0, 0), (1, 0), (0, 1), (1, 1)],
            ("zip2", 4) => vec![(0, 2), (1, 2), (0, 3), (1, 3)],
            ("uzp1", 4) => vec![(0, 0), (0, 2), (1, 0), (1, 2)],
            ("uzp2", 4) => vec![(0, 1), (0, 3), (1, 1), (1, 3)],
            ("trn1", 4) => vec![(0, 0), (1, 0), (0, 2), (1, 2)],
            ("trn2", 4) => vec![(0, 1), (1, 1), (0, 3), (1, 3)],
            _ => return None,
        };
        let evidence = operation.evidence.clone();
        let inputs: Vec<Arc<SemanticExpression>> = operation
            .inputs
            .iter()
            .map(|input| self.value(*input))
            .collect();
        let mut packed = const_zero_u64(float_ty(lanes * 32, &evidence), &evidence);
        for lane in 0..lanes {
            let (input_index, source_lane) = order[lane as usize];
            let lane_expr = self.input_lane(inputs[input_index].clone(), source_lane, &evidence, 4);
            packed = Self::insert_lane(packed, lane, lane_expr, &evidence, 0);
        }
        Some(packed)
    }

    /// <c>ext v2.16b, v0.16b, v4.16b, #12</c> 按 4 字节对齐错位两颗 q；8 字节排列错位两颗 d。
    fn lane_rotation(&mut self, operation: &SsaOperation) -> Option<Arc<SemanticExpression>> {
        fn rotated(
            session: &mut SemanticLoweringSession<'_>,
            operation: &SsaOperation,
            low: &Arc<SemanticExpression>,
            high: &Arc<SemanticExpression>,
            lanes: i32,
            shift: i32,
        ) -> Arc<SemanticExpression> {
            let evidence = operation.evidence.clone();
            let mut packed = const_zero_u64(float_ty(lanes * 32, &evidence), &evidence);
            for lane in 0..lanes {
                let source = lane + shift;
                let base = if source < lanes { low } else { high };
                let lane_expr = session.input_lane(base.clone(), source % lanes, &evidence, 4);
                packed =
                    SemanticLoweringSession::insert_lane(packed, lane, lane_expr, &evidence, 0);
            }
            packed
        }

        let text = attr(operation, "operand-text").unwrap_or("");
        if text.contains(".8b") {
            return (operation.inputs.len() >= 3
                && self.constant_of(operation.inputs[2]) == Some(4))
            .then(|| {
                let low = self.value(operation.inputs[0]);
                let high = self.value(operation.inputs[1]);
                rotated(self, operation, &low, &high, 2, 1)
            });
        }
        let hash = text.rfind('#')?;
        if !text.contains(".16b") || operation.inputs.len() < 2 {
            return None;
        }
        let imm_text = text[hash + 1..].trim();
        let parsed_bytes = if let Some(hex) = imm_text
            .strip_prefix("0x")
            .or_else(|| imm_text.strip_prefix("0X"))
        {
            i32::from_str_radix(hex, 16).unwrap_or(-1)
        } else {
            imm_text.parse::<i32>().unwrap_or(-1)
        };
        if !matches!(parsed_bytes, 4 | 12) {
            return None;
        }
        let low = self.value(operation.inputs[0]);
        let high = self.value(operation.inputs[1]);
        Some(rotated(self, operation, &low, &high, 4, parsed_bytes / 4))
    }

    fn lane_wise_simd(
        &mut self,
        operation: &SsaOperation,
        mnemonic: &str,
    ) -> Option<Arc<SemanticExpression>> {
        let family = attr_string(operation, "family");
        let (lanes, element_bytes) = self.lane_wise_simd_shape(operation);
        if lanes == 0 || operation.inputs.is_empty() {
            return None;
        }
        let bits = element_bytes * 8;
        let evidence = operation.evidence.clone();
        let inputs: Vec<Arc<SemanticExpression>> = operation
            .inputs
            .iter()
            .map(|input| self.value(*input))
            .collect();
        let mut packed = const_zero_u64(float_ty(lanes * bits, &evidence), &evidence);
        for lane in 0..lanes {
            // 比较的结果是掩码（整数）；位选择选出来的是被选的那两路之一，跟着它们走。
            let integer_min_max = matches!(mnemonic, "smax" | "smin" | "umax" | "umin");
            let integer_compare =
                family.as_deref() == Some("simd-compare") && mnemonic.starts_with("cm");
            let any_integer_input = operation
                .inputs
                .iter()
                .take(2)
                .any(|input| self.is_integer_lane_vector(*input));
            let lane_type = if integer_min_max {
                int_ty(
                    bits,
                    if mnemonic.starts_with('u') {
                        Signedness::Unsigned
                    } else {
                        Signedness::Signed
                    },
                    &evidence,
                )
            } else if family.as_deref() == Some("simd-compare") || any_integer_input {
                int_ty(bits, Signedness::Unknown, &evidence)
            } else {
                float_ty(bits, &evidence)
            };
            let mut arguments: Vec<Arc<SemanticExpression>> = Vec::new();
            for input in &inputs {
                let argument = if integer_compare {
                    self.integer_lane(input.clone(), lane, &evidence, element_bytes)
                } else {
                    self.input_lane(input.clone(), lane, &evidence, element_bytes)
                };
                let argument = if integer_min_max
                    && matches!(&argument.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
                {
                    Arc::new(SemanticExpression {
                        kind: argument.kind.clone(),
                        ty: lane_type.clone(),
                        evidence: argument.evidence.clone(),
                    })
                } else {
                    argument
                };
                arguments.push(argument);
            }
            packed = Self::insert_lane(
                packed,
                lane,
                intrinsic_expr(
                    &format!("arm64.{mnemonic}"),
                    arguments,
                    lane_type,
                    &evidence,
                    0,
                ),
                &evidence,
                if element_bytes == 8 { 8 } else { 0 },
            );
        }
        Some(packed)
    }

    /// 这颗向量的各条 lane 是整数：逐元素转成整数、整数向量算术，或掩码（比较结果）。
    fn is_integer_lane_vector(&mut self, value: SsaValueId) -> bool {
        let Some(definition) = self.definition(value).cloned() else {
            return false;
        };
        let mnemonic = attr_string(&definition, "mnemonic");
        let text = attr(&definition, "operand-text").unwrap_or("");
        let word_lanes = text.contains(".2s") || text.contains(".4s");
        let wide_integer_lanes = word_lanes || text.contains(".2d");
        (matches!(mnemonic.as_deref(), Some("fcvtzs" | "fcvtzu")) && wide_integer_lanes)
            || (matches!(
                mnemonic.as_deref(),
                Some("smax" | "smin" | "umax" | "umin" | "mla" | "mls")
            ) && word_lanes)
            || (matches!(mnemonic.as_deref(), Some("ushl" | "sshl" | "sshr" | "ushr"))
                && self.shifted_lanes(&definition).is_some())
            || (matches!(
                definition.opcode,
                MachineOpcode::Add | MachineOpcode::Subtract | MachineOpcode::Multiply
            ) && wide_integer_lanes
                && Self::try_simd_lane_count(&definition).is_some())
            || attr(&definition, "family") == Some("simd-compare")
    }

    /// 按 32/64 位 lane 拆的 SIMD 运算的形状（通道数，单通道字节宽）；不拆的指令为 (0, 0)。
    fn lane_wise_simd_shape(&mut self, operation: &SsaOperation) -> (i32, i32) {
        let mnemonic = attr_string(operation, "mnemonic");
        let text = attr(operation, "operand-text").unwrap_or("");
        match attr(operation, "family") {
            Some("simd-compare")
                if matches!(
                    mnemonic.as_deref(),
                    Some(
                        "fcmgt"
                            | "fcmge"
                            | "fcmeq"
                            | "fcmlt"
                            | "fcmle"
                            | "cmeq"
                            | "cmgt"
                            | "cmge"
                            | "cmlt"
                            | "cmle"
                            | "cmhi"
                            | "cmhs"
                            | "cmtst"
                    )
                ) =>
            {
                Self::word_or_double_lanes(text)
            }
            Some("simd-select") if matches!(mnemonic.as_deref(), Some("bit" | "bif" | "bsl")) => {
                if text.contains(".16b") {
                    if operation
                        .inputs
                        .iter()
                        .any(|input| self.is_double_lane_vector(*input))
                    {
                        (2, 8)
                    } else {
                        (4, 4)
                    }
                } else if text.contains(".8b") {
                    (2, 4)
                } else {
                    (0, 0)
                }
            }
            _ if matches!(
                mnemonic.as_deref(),
                Some(
                    "frintp"
                        | "frintm"
                        | "frintn"
                        | "frinta"
                        | "frintz"
                        | "frintx"
                        | "frinti"
                        | "fmax"
                        | "fmin"
                        | "fmaxnm"
                        | "fminnm"
                        | "fabs"
                        | "fneg"
                        | "fabd"
                )
            ) =>
            {
                Self::word_or_double_lanes(text)
            }
            _ if matches!(mnemonic.as_deref(), Some("smax" | "smin" | "umax" | "umin")) => {
                (Self::word_lanes(text), 4)
            }
            _ => (0, 0),
        }
    }

    fn is_double_lane_vector(&mut self, value: SsaValueId) -> bool {
        let Some(definition) = self.definition(value).cloned() else {
            return false;
        };
        let text = attr(&definition, "operand-text").unwrap_or("");
        text.contains(".2d") || (definition.opcode == MachineOpcode::Piece && text.contains(".d["))
    }

    fn word_or_double_lanes(operands: &str) -> (i32, i32) {
        if operands.contains(".4s") {
            (4, 4)
        } else if operands.contains(".2s") {
            (2, 4)
        } else if operands.contains(".2d") {
            (2, 8)
        } else {
            (0, 0)
        }
    }

    fn word_lanes(operands: &str) -> i32 {
        if operands.contains(".4s") {
            4
        } else if operands.contains(".2s") {
            2
        } else {
            0
        }
    }

    /// 一个 SIMD 输入的第 lane 条 32/64 位 lane；立即数 0 每条 lane 都是 0。
    fn input_lane(
        &mut self,
        input: Arc<SemanticExpression>,
        lane: i32,
        evidence: &EvidenceSet,
        element_bytes: i32,
    ) -> Arc<SemanticExpression> {
        if matches!(&input.kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(&input) == Some(0)
        {
            if element_bytes == 8 {
                return expr(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F64(0.0),
                        written_to_register: false,
                    },
                    float_ty(64, evidence),
                    evidence,
                );
            }
            return expr(
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(0.0),
                    written_to_register: false,
                },
                float_ty(32, evidence),
                evidence,
            );
        }
        Self::typed_lane(
            self.compound_lane(input, lane, evidence, element_bytes),
            element_bytes,
        )
    }

    /// ARM64 里三条指令都置同一组标志，比较的却不是同一件事：cmp 看 a - b，cmn 看 a + b（a 和 -b 比），
    /// tst 看 a &amp; b 是否为零。不区分就会把 <c>cmn w0, #1</c> 写成 <c>== 1</c>。
    fn compare_operands(
        &mut self,
        operation: &SsaOperation,
        mut left: Arc<SemanticExpression>,
        mut right: Arc<SemanticExpression>,
    ) -> (Arc<SemanticExpression>, Arc<SemanticExpression>) {
        // `cmp wN, wM` 只比低 32 位。
        let operand_text = attr(operation, "operand-text");
        if Self::is_thirty_two_bit_compare(operand_text) {
            left = Self::narrow_compare_operand(left.clone(), operation);
            right = Self::narrow_compare_operand(right.clone(), operation);
            // 两颗在 x 寄存器里的结构体比 w：比的是开头那 4 个字节（第一个成员，不是整颗）。
            if matches!(left.ty, TypeConstraint::ManagedValue { .. })
                && matches!(right.ty, TypeConstraint::ManagedValue { .. })
            {
                let word = int_ty(32, Signedness::Unknown, &operation.evidence);
                left = unary_expr("truncate", left.clone(), word.clone(), &operation.evidence);
                right = unary_expr("truncate", right, word, &operation.evidence);
            }
        } else if self.implicit_zero_extend_32_to_64()
            && operation.inputs.len() >= 2
            && Self::has_64bit_register(operand_text)
        {
            // 明确 64 位寄存器比较中，32 位 W 写的一侧显式零扩展，避免符号扩展污染高 32 位。
            let is_conditional =
                attr_contains_key(operation, "nzcv-immediate") && operation.inputs.len() >= 3;
            let left_idx = if is_conditional { 1 } else { 0 };
            let right_idx = if is_conditional { 2 } else { 1 };
            let right_is_64 =
                self.is_genuine_64bit_compare_partner(&right, operation.inputs[right_idx]);
            let left_is_64 =
                self.is_genuine_64bit_compare_partner(&left, operation.inputs[left_idx]);
            if right_is_64 {
                left = self.zero_extend_32bit_register_write(
                    operation.inputs[left_idx],
                    left,
                    &operation.evidence,
                );
            }
            if left_is_64 {
                right = self.zero_extend_32bit_register_write(
                    operation.inputs[right_idx],
                    right,
                    &operation.evidence,
                );
            }
        }

        match attr(operation, "comparison-operation") {
            Some("add") => {
                let negated = Self::negate(right, operation);
                (left, negated)
            }
            Some("and") => {
                let left_ty = left.ty.clone();
                let anded = binary_expr(
                    "&",
                    left.clone(),
                    right.clone(),
                    left_ty.clone(),
                    &operation.evidence,
                );
                (anded, const_i64(0, left_ty, &operation.evidence))
            }
            _ => (left, right),
        }
    }

    /// 操作数文本里出现 `w` 寄存器、且没有 `x` 寄存器，就是 32 位比较。
    fn is_thirty_two_bit_compare(text: Option<&str>) -> bool {
        let Some(text) = text.filter(|t| !t.trim().is_empty()) else {
            return false;
        };
        let bytes: Vec<char> = text.chars().collect();
        let mut saw_word = false;
        for index in 0..bytes.len() {
            let kind = bytes[index];
            if !matches!(kind, 'w' | 'x') {
                continue;
            }
            if index > 0 && bytes[index - 1].is_alphanumeric() {
                continue;
            }
            let next = index + 1;
            let zero = next + 1 < bytes.len()
                && bytes[next] == 'z'
                && bytes[next + 1] == 'r'
                && (next + 2 >= bytes.len() || !bytes[next + 2].is_alphanumeric());
            let numbered = next < bytes.len() && bytes[next].is_ascii_digit();
            if !zero && !numbered {
                continue;
            }
            saw_word = true;
            if kind == 'x' {
                return false;
            }
        }
        saw_word
    }

    fn has_64bit_register(text: Option<&str>) -> bool {
        let Some(text) = text.filter(|t| !t.trim().is_empty()) else {
            return false;
        };
        let bytes: Vec<char> = text.chars().collect();
        for index in 0..bytes.len() {
            if bytes[index] != 'x' {
                continue;
            }
            if index > 0 && bytes[index - 1].is_alphanumeric() {
                continue;
            }
            let next = index + 1;
            let zero = next + 1 < bytes.len()
                && bytes[next] == 'z'
                && bytes[next + 1] == 'r'
                && (next + 2 >= bytes.len() || !bytes[next + 2].is_alphanumeric());
            let numbered = next < bytes.len() && bytes[next].is_ascii_digit();
            if zero || numbered {
                return true;
            }
        }
        false
    }

    fn is_genuine_64bit_compare_partner(
        &mut self,
        partner: &Arc<SemanticExpression>,
        partner_ssa: SsaValueId,
    ) -> bool {
        if matches!(partner.kind, SemanticExpressionKind::Constant { .. }) {
            return SemanticConstants::try_int64(partner)
                .is_some_and(|value| value < 0 || value > i64::from(i32::MAX));
        }
        if matches!(&partner.ty, TypeConstraint::Integer { width, .. } if *width <= 32) {
            return false;
        }
        if self.is_known_zero_upper32(partner_ssa) {
            return false;
        }
        matches!(
            partner.ty,
            TypeConstraint::Integer { width: 64, .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
        )
    }

    /// 硬件级高 32 位恒零判定：32 位 W 寄存器写、右移 ≥32 位、≤32 位零扩展，或与 ≤0xFFFFFFFF 掩码按位与。
    fn is_known_zero_upper32(&mut self, value: SsaValueId) -> bool {
        let Some(def) = self.definition(value).cloned() else {
            return false;
        };
        if self.operation_bits(&def) == 32 {
            return true;
        }
        let mnemonic = attr(&def, "mnemonic").unwrap_or("");
        if (def.opcode == MachineOpcode::LogicalShiftRight || mnemonic == "lsr")
            && def.inputs.len() >= 2
            && self
                .constant_of(def.inputs[1])
                .is_some_and(|amount| amount >= 32)
        {
            return true;
        }
        if matches!(mnemonic, "ubfx" | "uxtw" | "uxth" | "uxtb") {
            if mnemonic != "ubfx" {
                return true;
            }
            if def.inputs.len() >= 3
                && self
                    .constant_of(def.inputs[2])
                    .is_some_and(|width| width <= 32)
            {
                return true;
            }
        }
        if def.opcode == MachineOpcode::ZeroExtend
            && !def.inputs.is_empty()
            && self
                .source
                .values
                .get(&def.inputs[0])
                .is_some_and(|src| (1..=32).contains(&src.width))
        {
            return true;
        }
        if (def.opcode == MachineOpcode::And || mnemonic == "and")
            && def.inputs.len() >= 2
            && ((self
                .constant_of(def.inputs[1])
                .is_some_and(|mask| mask & !0xFFFF_FFFFu64 == 0))
                || (self
                    .constant_of(def.inputs[0])
                    .is_some_and(|mask| mask & !0xFFFF_FFFFu64 == 0)))
        {
            return true;
        }
        false
    }

    fn narrow_compare_operand(
        value: Arc<SemanticExpression>,
        operation: &SsaOperation,
    ) -> Arc<SemanticExpression> {
        let TypeConstraint::Integer {
            width, signedness, ..
        } = &value.ty
        else {
            return value;
        };
        if *width <= 32 {
            return value;
        }
        let wide_signedness = *signedness;
        // 32 位比较只取低 32 位：`truncate_32(zero_extend_64(cast_u32(inner)))` 与原 32 位值位级恒等，直接还原 inner。
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
            && operator.as_ref() == "zero_extend"
            && let SemanticExpressionKind::Unary {
                operator: inner_op,
                operand: inner,
            } = &operand.kind
            && inner_op.as_ref() == "cast"
            && matches!(&inner.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
        {
            return inner.clone();
        }
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && let Some(number) = SemanticConstants::try_int64(&value)
        {
            if (i32::MIN as i64..=i32::MAX as i64).contains(&number) {
                let signed32 = int_ty(32, wide_signedness, &value.evidence);
                return expr(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::I32(number as i32),
                        written_to_register: false,
                    },
                    signed32,
                    &value.evidence,
                );
            }
            if number > i32::MAX as i64 && number <= u32::MAX as i64 {
                let unsigned32 = int_ty(32, Signedness::Unsigned, &value.evidence);
                return expr(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::U32(number as u32),
                        written_to_register: false,
                    },
                    unsigned32,
                    &value.evidence,
                );
            }
        }
        let narrowed = int_ty(32, wide_signedness, &value.evidence);
        unary_expr("truncate", value, narrowed, &operation.evidence)
    }

    fn negate(value: Arc<SemanticExpression>, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Constant {
            value: constant, ..
        } = &value.kind
            && let Some(negated) = Self::try_negate(constant)
        {
            return expr(
                SemanticExpressionKind::Constant {
                    value: negated,
                    written_to_register: false,
                },
                value.ty.clone(),
                &value.evidence,
            );
        }
        let ty = value.ty.clone();
        unary_expr("-", value, ty, &operation.evidence)
    }

    /// 尽量留在原来的宽度里：`cmn w0, #1` 写成 `== -1` 就够了，不必是 `== (long)-1L`。
    fn try_negate(value: &ConstValue) -> Option<ConstValue> {
        Some(match value {
            ConstValue::I8(v) => ConstValue::I8(v.wrapping_neg()),
            ConstValue::I16(v) => ConstValue::I16(v.wrapping_neg()),
            ConstValue::I32(v) => ConstValue::I32(v.wrapping_neg()),
            ConstValue::I64(v) => ConstValue::I64(v.wrapping_neg()),
            ConstValue::U8(v) => ConstValue::I32(-i32::from(*v)),
            ConstValue::U16(v) => ConstValue::I32(-i32::from(*v)),
            ConstValue::U32(v) => ConstValue::I64(-i64::from(*v)),
            ConstValue::U64(v) if *v <= i64::MAX as u64 => ConstValue::I64(-(*v as i64)),
            _ => return None,
        })
    }

    pub(crate) fn is_address_operand(&self, ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
        )
    }

    /// C# `TryAttributeInt(operation, name, out value)` 的实例门面（Arrays
    /// 侧已有静态版；调用点多为 `self.try_attribute_int(op, name)`）。
    pub(crate) fn try_attribute_int(&self, operation: &SsaOperation, name: &str) -> Option<i32> {
        operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get(name))
            .and_then(|text| text.trim().parse::<i32>().ok())
    }

    /// C# `OperationBits`：优先从目标操作数寄存器宽判定，其次从 SSA 输出宽度与 ABI 指针宽判定。
    pub(crate) fn operation_bits(&self, operation: &SsaOperation) -> i32 {
        let operand_text = attr(operation, "operand-text");
        if let Some(reg_width) = self.try_get_operand_register_width(operand_text) {
            return reg_width;
        }
        if let Some(text) = operand_text
            .map(str::trim_start)
            .filter(|text| !text.is_empty())
            && matches!(text.chars().next(), Some('w' | 'W'))
        {
            return 32;
        }
        if operation.outputs.len() == 1
            && let Some(out_value) = self.source.values.get(&operation.outputs[0])
            && matches!(out_value.width, 32 | 64)
        {
            return out_value.width;
        }
        self.pointer_bits()
    }

    /// 基址加位移的结果还是那块内存的地址。两侧都是地址时（指针相减）结果是整数距离，保持机器类型。
    pub(crate) fn pointer_arithmetic_type(
        &self,
        name: &str,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        machine: TypeConstraint,
    ) -> TypeConstraint {
        let left_address = self.is_address_operand(&left.ty).then(|| left.ty.clone());
        let right_address = self.is_address_operand(&right.ty).then(|| right.ty.clone());
        if name == "+" && left_address.is_some() && right_address.is_none() {
            return left_address.unwrap();
        }
        if name == "+" && right_address.is_some() && left_address.is_none() {
            return right_address.unwrap();
        }
        if name == "-" && left_address.is_some() && right_address.is_none() {
            return left_address.unwrap();
        }
        machine
    }

    /// <c>mov sd, vn.s[i]</c> 升成 Subpiece 之后，按 ARM64 的 lane 下标写成 load.compound_part。
    /// 没有 lane 属性的 Subpiece 仍是按字节切的 <c>ssa.subpiece</c>。
    fn lower_subpiece(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if !operation.inputs.is_empty()
            && let Some(lane) = parse_attr_int(operation, "vector-lane").filter(|lane| *lane >= 0)
        {
            let evidence = operation.evidence.clone();
            let splat = attr(operation, "vector-splat") == Some("true");
            // 广播（dup vd.2s, vn.s[i]）：按输出寄存器定成 f128 会让按 lane 拆的那趟误判为非标量读；
            // 按 element-width 定 32/64 位，同时把元素宽记在 arm64.lane_splat 上。
            let element_bytes = parse_attr_int(operation, "element-width")
                .filter(|bits| matches!(bits, 8 | 16 | 32 | 64))
                .map(|bits| bits / 8)
                .unwrap_or(0);
            let splat_bits = if matches!(element_bytes, 1 | 2 | 4 | 8) {
                element_bytes * 8
            } else {
                32
            };
            let is_signed_extract = attr(operation, "sign-extend") == Some("true");
            // `umov w10, v4.h[i]` / `smov w10, v4.h[i]`：从向量取 1/2/4 字节 lane 零扩展或符号扩展。
            let output_ty = self.output_type(operation);
            let part_type = if splat {
                match &output_ty {
                    TypeConstraint::Float { .. } => float_ty(splat_bits, &evidence),
                    TypeConstraint::Integer { .. } => {
                        int_ty(splat_bits, Signedness::Unknown, &evidence)
                    }
                    other => other.clone(),
                }
            } else if is_signed_extract && matches!(element_bytes, 1 | 2 | 4) {
                int_ty(element_bytes * 8, Signedness::Signed, &evidence)
            } else if matches!(element_bytes, 1 | 2)
                && matches!(output_ty, TypeConstraint::Integer { .. })
            {
                int_ty(element_bytes * 8, Signedness::Unsigned, &evidence)
            } else {
                output_ty.clone()
            };
            let source = self.value(operation.inputs[0]);
            let part = intrinsic_expr(
                &LoadUnknownTrace::name_with_site("LowFloatLane", "load.compound_part"),
                vec![
                    source,
                    const_i64(
                        lane as i64,
                        int_ty(32, Signedness::Signed, &evidence),
                        &evidence,
                    ),
                ],
                part_type.clone(),
                &evidence,
                element_bytes,
            );
            if is_signed_extract && !splat {
                return unary_expr("sign_extend", part, output_ty, &evidence);
            }
            // `dup vd.4s, vn.s[i]`：所有 lane 都是这一分量。
            if splat {
                let splat_arg = if matches!(&part_type, TypeConstraint::Float { width: 32, .. })
                    && matches!(element_bytes, 0 | 4)
                {
                    Self::word_lane(part)
                } else {
                    part
                };
                return intrinsic_expr(
                    "arm64.lane_splat",
                    vec![splat_arg],
                    output_ty,
                    &evidence,
                    element_bytes,
                );
            }
            return part;
        }
        if let Some(sliced) = self.try_lower_byte_offset_subpiece(operation) {
            return sliced;
        }
        self.intrinsic(operation, "ssa.subpiece")
    }

    /// C# `TryLowerByteOffsetSubpiece`：通用字节偏移 Subpiece（ARM32 vfp.subpiece / vmov / umull、
    /// x64 高字节寄存器等）：浮点域映射为对应宽度的 load.compound_part，整数域映射为无符号右移与截断。
    fn try_lower_byte_offset_subpiece(
        &mut self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        if operation.inputs.is_empty() || operation.outputs.len() != 1 {
            return None;
        }
        let out_val = self.source.values.get(&operation.outputs[0])?;
        let out_bits = out_val.width;
        if out_bits <= 0 {
            return None;
        }
        let out_variable = out_val.variable.clone();
        let byte_offset = if operation.inputs.len() >= 2
            && let Some(const_offset) = self.constant_of(operation.inputs[1])
            && const_offset <= i32::MAX as u64
        {
            Some(const_offset as i32)
        } else {
            Self::try_parse_subpiece_offset_attribute(operation)
        };
        let offset = byte_offset.filter(|offset| *offset >= 0)?;
        let evidence = operation.evidence.clone();
        let source_id = operation.inputs[0];
        let source = self.value(source_id);
        let in_bits = self
            .source
            .values
            .get(&source_id)
            .map(|value| value.width)
            .unwrap_or(0);
        let writes_gpr = self.is_general_purpose_register(&out_variable)
            || self.writes_general_purpose_register(operation);
        if !writes_gpr && matches!(out_bits, 32 | 64) && (offset * 8) % out_bits == 0 {
            let elem_bytes = out_bits / 8;
            let lane_index = offset / elem_bytes;
            let lane = self.compound_lane(source, lane_index, &evidence, elem_bytes);
            return Some(Self::typed_lane(lane, elem_bytes));
        }
        if !matches!(out_bits, 8 | 16 | 32 | 64) {
            return None;
        }
        let bit_offset = i64::from(offset) * 8;
        let mut carrier_bits = if i64::from(in_bits).max(bit_offset + i64::from(out_bits)) <= 32 {
            32
        } else {
            64
        };
        let mut expr = source;
        let float_width = match &expr.ty {
            TypeConstraint::Float { width, .. } => Some(*width),
            _ => None,
        };
        if let Some(fp_bits) = float_width {
            let raw_bits = if matches!(fp_bits, 32 | 64) {
                fp_bits
            } else {
                carrier_bits
            };
            expr = unary_expr(
                "bit_cast",
                expr,
                int_ty(raw_bits, Signedness::Unsigned, &evidence),
                &evidence,
            );
            carrier_bits = carrier_bits.max(raw_bits);
        }
        if bit_offset > 0 {
            expr = binary_expr(
                ">>u",
                expr,
                const_i64(
                    bit_offset,
                    int_ty(32, Signedness::Signed, &evidence),
                    &evidence,
                ),
                int_ty(carrier_bits, Signedness::Unsigned, &evidence),
                &evidence,
            );
        }
        let output_type = self.output_type(operation);
        let target_int_type = match &output_type {
            TypeConstraint::Integer { width, .. } if *width == out_bits => output_type.clone(),
            _ => int_ty(out_bits, Signedness::Unsigned, &evidence),
        };
        let current_bits = match &expr.ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => *width,
            _ => carrier_bits,
        };
        Some(if current_bits == out_bits {
            expr
        } else {
            unary_expr("truncate", expr, target_int_type, &evidence)
        })
    }

    fn try_parse_subpiece_offset_attribute(operation: &SsaOperation) -> Option<i32> {
        let attributes = operation.attributes.as_ref()?;
        for (key, value) in attributes.iter() {
            let key_text: &str = key.as_ref();
            if (key_text.eq_ignore_ascii_case("offset")
                || key_text.eq_ignore_ascii_case("subpiece.offset"))
                && let Ok(parsed) = value.trim().parse::<i32>()
            {
                return Some(parsed);
            }
        }
        None
    }

    pub(crate) fn arm32_double_low_word(
        source: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let u64_ty = int_ty(64, Signedness::Unsigned, evidence);
        let u32_ty = int_ty(32, Signedness::Unsigned, evidence);
        let bits = unary_expr("bit_cast", source.clone(), u64_ty, evidence);
        unary_expr("truncate", bits, u32_ty, evidence)
    }

    pub(crate) fn arm32_double_high_word(
        source: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let u64_ty = int_ty(64, Signedness::Unsigned, evidence);
        let u32_ty = int_ty(32, Signedness::Unsigned, evidence);
        let bits = unary_expr("bit_cast", source.clone(), u64_ty.clone(), evidence);
        let shifted = binary_expr(
            ">>",
            bits,
            const_i64(32, u64_ty.clone(), evidence),
            u64_ty,
            evidence,
        );
        unary_expr("truncate", shifted, u32_ty, evidence)
    }

    fn arm32_unwrap_bit_cast_source(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "truncate" | "cast" | "zero_extend") =>
            {
                Self::arm32_unwrap_bit_cast_source(operand)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "bit_cast" =>
            {
                if matches!(operand.ty, TypeConstraint::Float { width: 64, .. }) {
                    Some(operand.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn arm32_double_words_source(
        low: &Arc<SemanticExpression>,
        high: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let low_source = Self::arm32_unwrap_bit_cast_source(low)?;
        let mut current = high.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "truncate" | "cast" | "zero_extend") =>
                {
                    current = operand.clone();
                }
                _ => break,
            }
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">>" | ">>>")
            || SemanticConstants::try_int64(right) != Some(32)
        {
            return None;
        }
        let high_source = Self::arm32_unwrap_bit_cast_source(left)?;
        (*high_source == *low_source).then_some(low_source)
    }

    pub(crate) fn arm32_combine_double_words(
        low: Arc<SemanticExpression>,
        high: Arc<SemanticExpression>,
        high_uninformative: bool,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let float64 = float_ty(64, evidence);
        if let Some(source) = Self::arm32_double_words_source(&low, &high) {
            let mut result = (*source).clone();
            result.ty = float64;
            return Arc::new(result);
        }
        if high_uninformative
            || matches!(&high.kind, SemanticExpressionKind::Unknown { .. })
            || matches!(
                &high.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "Default" | "Uninitialized")
            )
        {
            let mut result = (*low).clone();
            result.ty = float64;
            return Arc::new(result);
        }
        let u64_ty = int_ty(64, Signedness::Unsigned, evidence);
        let u32_ty = int_ty(32, Signedness::Unsigned, evidence);
        let low_word = unary_expr("cast", low, u32_ty.clone(), evidence);
        let low64 = unary_expr("zero_extend", low_word, u64_ty.clone(), evidence);
        let high_word = unary_expr("cast", high, u32_ty, evidence);
        let high64 = unary_expr("zero_extend", high_word, u64_ty.clone(), evidence);
        let shifted = binary_expr(
            "<<",
            high64,
            const_i64(32, u64_ty.clone(), evidence),
            u64_ty.clone(),
            evidence,
        );
        let bits = binary_expr("|", low64, shifted, u64_ty, evidence);
        unary_expr("bit_cast", bits, float64, evidence)
    }

    pub(crate) fn lower_arm32_vmov_unpack(&mut self, operation: &SsaOperation) {
        let Some(input) = operation.inputs.first().copied() else {
            return;
        };
        let evidence = operation.evidence.clone();
        let source = self.value(input);
        let low = Self::arm32_double_low_word(&source, &evidence);
        let high = Self::arm32_double_high_word(&source, &evidence);
        if let Some(output) = operation.outputs.first().copied() {
            self.cache_value(output, low);
        }
        if let Some(output) = operation.outputs.get(1).copied() {
            self.cache_value(output, high);
        }
    }

    /// SIMD `mov vd.s[i], vn` 是按 lane 插入；`movk` 是按 16 位槽插入，写成 `(old & ~mask) | imm`。
    fn lower_piece(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if attr(operation, "arm32-vmov-pack") == Some("true") && operation.inputs.len() >= 2 {
            let evidence = operation.evidence.clone();
            let low = self.value(operation.inputs[0]);
            let high = self.value(operation.inputs[1]);
            let high_uninformative = self.is_uninformative_clobber(operation.inputs[1])
                || matches!(&high.kind, SemanticExpressionKind::Unknown { .. });
            let output_type = match self.output_type(operation) {
                ty @ TypeConstraint::Float { .. } => ty,
                ty @ TypeConstraint::Integer { width: 64, .. } => ty,
                _ => float_ty(64, &evidence),
            };
            if let Some(source) = Self::arm32_double_words_source(&low, &high) {
                let mut result = (*source).clone();
                result.ty = output_type;
                return Arc::new(result);
            }
            if high_uninformative
                || matches!(&high.kind, SemanticExpressionKind::Unknown { .. })
                || matches!(
                    &high.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "Default" | "Uninitialized")
                )
            {
                let mut result = (*low).clone();
                result.ty = output_type;
                return Arc::new(result);
            }
            if matches!(output_type, TypeConstraint::Float { .. }) {
                return Self::arm32_combine_double_words(low, high, false, &evidence);
            }
            let u64_ty = int_ty(64, Signedness::Unsigned, &evidence);
            let u32_ty = int_ty(32, Signedness::Unsigned, &evidence);
            let low_word = unary_expr("cast", low, u32_ty.clone(), &evidence);
            let low64 = unary_expr("zero_extend", low_word, u64_ty.clone(), &evidence);
            let high_word = unary_expr("cast", high, u32_ty, &evidence);
            let high64 = unary_expr("zero_extend", high_word, u64_ty.clone(), &evidence);
            let shifted = binary_expr(
                "<<",
                high64,
                const_i64(32, u64_ty.clone(), &evidence),
                u64_ty.clone(),
                &evidence,
            );
            return binary_expr("|", low64, shifted, output_type, &evidence);
        }
        if operation.inputs.len() >= 2
            && attr(operation, "vector-insert") == Some("true")
            && let Some(lane) = parse_attr_int(operation, "vector-lane").filter(|lane| *lane >= 0)
        {
            let lane_evidence = operation.evidence.clone();
            let aggregate = self.value(operation.inputs[0]);
            let mut inserted = self.value(operation.inputs[1]);
            if attr(operation, "memory-element") == Some("true") {
                let element_width = parse_attr_int(operation, "element-width")
                    .filter(|width| *width > 0)
                    .unwrap_or(32);
                let mut address = inserted.clone();
                if let Some(displacement) =
                    parse_attr_int(operation, "displacement").filter(|d| *d != 0)
                {
                    let address_ty = address.ty.clone();
                    address = binary_expr(
                        "+",
                        address,
                        const_i64(
                            i64::from(displacement),
                            int_ty(64, Signedness::Signed, &lane_evidence),
                            &lane_evidence,
                        ),
                        address_ty,
                        &lane_evidence,
                    );
                }
                // 读了多宽记在这次读上（`ld1 {v19.s}[1], [x8]` 是 4 字节）。
                inserted = intrinsic_expr(
                    "load.unknown",
                    vec![address],
                    float_ty(element_width, &lane_evidence),
                    &lane_evidence,
                    element_width / 8,
                );
            }
            if let Some(source_lane) = parse_attr_int(operation, "source-lane")
                && (source_lane > 0 || Self::wider_than_element(&inserted.ty, operation))
            {
                let extracted_bits = parse_attr_int(operation, "element-width").unwrap_or(0);
                let part_type = if matches!(extracted_bits, 32 | 64) {
                    float_ty(extracted_bits, &lane_evidence)
                } else if matches!(extracted_bits, 8 | 16) {
                    int_ty(extracted_bits, Signedness::Unknown, &lane_evidence)
                } else if matches!(inserted.ty, TypeConstraint::Float { .. }) {
                    inserted.ty.clone()
                } else {
                    float_ty(32, &lane_evidence)
                };
                // 下标的单位是元素宽：没记宽度的读后面一律按 4 字节一格数表示。
                let access_width = if matches!(extracted_bits, 8 | 16 | 32 | 64) {
                    extracted_bits / 8
                } else {
                    0
                };
                inserted = intrinsic_expr(
                    &LoadUnknownTrace::name_with_site("LaneExtract", "load.compound_part"),
                    vec![
                        inserted,
                        const_i64(
                            i64::from(source_lane),
                            int_ty(32, Signedness::Signed, &lane_evidence),
                            &lane_evidence,
                        ),
                    ],
                    part_type,
                    &lane_evidence,
                    access_width,
                );
            }
            let result_type = if matches!(aggregate.ty, TypeConstraint::ManagedValue { .. }) {
                aggregate.ty.clone()
            } else {
                self.output_type(operation)
            };
            // lane 的字节宽记在插入上：下标的单位就是它。
            let lane_bytes = parse_attr_int(operation, "element-width")
                .filter(|bits| matches!(bits, 8 | 16 | 32 | 64))
                .map(|bits| bits / 8)
                .unwrap_or(0);
            return intrinsic_expr(
                "insert.compound_part",
                vec![
                    aggregate,
                    const_i64(
                        lane as i64,
                        int_ty(32, Signedness::Signed, &lane_evidence),
                        &lane_evidence,
                    ),
                    inserted,
                ],
                result_type,
                &lane_evidence,
                lane_bytes,
            );
        }

        if operation.inputs.len() < 2
            || attr(operation, "preserve-other-bits") != Some("true")
            || parse_attr_int(operation, "insert-offset").is_none_or(|offset| offset < 0)
        {
            return self.intrinsic(operation, "ssa.piece");
        }
        let offset = parse_attr_int(operation, "insert-offset").unwrap();
        let insert_width = parse_attr_int(operation, "insert-width").unwrap_or(16);
        if insert_width <= 0 || insert_width > 64 || offset + insert_width > 64 {
            return self.intrinsic(operation, "ssa.piece");
        }
        let mask: u64 = if insert_width >= 64 {
            u64::MAX
        } else {
            ((1u64 << insert_width) - 1) << offset
        };
        let evidence = operation.evidence.clone();
        let type_ = self.output_type(operation);
        let cleared = binary_expr(
            "&",
            self.value(operation.inputs[0]),
            const_i64((!mask) as i64, type_.clone(), &evidence),
            type_.clone(),
            &evidence,
        );
        binary_expr(
            "|",
            cleared,
            self.value(operation.inputs[1]),
            type_,
            &evidence,
        )
    }

    fn logical(&mut self, operation: &SsaOperation, name: &str) -> Arc<SemanticExpression> {
        if operation.inputs.len() != 2 {
            let lowered = format!("{:?}", operation.opcode).to_ascii_lowercase();
            return self.intrinsic(operation, &format!("ssa.{lowered}"));
        }
        let mut right = self.value(operation.inputs[1]);
        let invert = attr(operation, "invert-rhs") == Some("true");
        if name == "&"
            && !invert
            && let Some(narrow) = self.redundant_narrow_mask(operation)
        {
            return narrow;
        }

        if attr(operation, "vector-mask-replicated") == Some("true")
            && matches!(attr(operation, "element-width"), Some("32" | "16"))
            && let Some(mask_hex) = attr(operation, "vector-mask-lane")
                .filter(|text| text.len() > 2 && text[..2].eq_ignore_ascii_case("0x"))
            && let Ok(raw_lane_mask) = u64::from_str_radix(&mask_hex[2..], 16)
        {
            // 128 位/64 位向量立即数位运算：按每条 32 位段独立作用到全部分量，绝不按 64 位截断清零 [127:64]。
            let elem_width_text = attr(operation, "element-width").unwrap_or("");
            let vector_bits = parse_attr_int(operation, "vector-width")
                .filter(|vw| matches!(vw, 64 | 128))
                .or_else(|| {
                    Self::try_simd_lane_count(operation)
                        .filter(|count| *count > 0)
                        .map(|count| count * if elem_width_text == "16" { 16 } else { 32 })
                })
                .unwrap_or(0);
            let word_lanes = vector_bits / 32;
            if matches!(word_lanes, 2 | 4) {
                let lane_mask32: u64 = if elem_width_text == "16" {
                    ((raw_lane_mask & 0xFFFF) << 16) | (raw_lane_mask & 0xFFFF)
                } else {
                    raw_lane_mask & 0xFFFF_FFFF
                };
                let replicated_mask64 = (lane_mask32 << 32) | lane_mask32;
                let evidence = operation.evidence.clone();
                let left_candidate = self.value(operation.inputs[0]);
                // 防御性保护：若操作数意外被交换（Inputs[0] 是复制掩码常量而 Inputs[1] 是实际向量），改取 Inputs[1]。
                let left = if matches!(left_candidate.kind, SemanticExpressionKind::Constant { .. })
                    && SemanticConstants::try_int64(&left_candidate)
                        .is_some_and(|bits| bits as u64 == replicated_mask64)
                    && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
                {
                    right.clone()
                } else {
                    left_candidate
                };
                let mask_type = int_ty(32, Signedness::Unsigned, &evidence);
                let lane_mask_expr = const_i64(lane_mask32 as u32 as i64, mask_type, &evidence);
                let mut packed = const_zero_u64(float_ty(word_lanes * 32, &evidence), &evidence);
                for lane in 0..word_lanes {
                    let left_lane =
                        Self::narrow_splat_word(&left, &evidence).unwrap_or_else(|| {
                            Self::word_lane(self.compound_lane(left.clone(), lane, &evidence, 4))
                        });
                    let left_lane_ty = left_lane.ty.clone();
                    packed = Self::insert_lane(
                        packed,
                        lane,
                        binary_expr(
                            name,
                            left_lane,
                            lane_mask_expr.clone(),
                            left_lane_ty,
                            &evidence,
                        ),
                        &evidence,
                        0,
                    );
                }
                return packed;
            }
        }

        if let Some(lanes) = self.vector_logical_lanes(operation) {
            // 向量按位运算逐位作用，按 32 位一段切开一字不差。
            let evidence = operation.evidence.clone();
            let left = self.value(operation.inputs[0]);
            let mut packed = const_zero_u64(float_ty(lanes * 32, &evidence), &evidence);
            for lane in 0..lanes {
                // 另一边是整数 lane 的向量时，常量那一边的这条 lane 就是那 32 位的整数。
                let left_lane = self
                    .integer_mask_lane(operation.inputs[0], operation.inputs[1], lane, &evidence)
                    .or_else(|| Self::narrow_splat_word(&left, &evidence))
                    .unwrap_or_else(|| {
                        Self::word_lane(self.compound_lane(left.clone(), lane, &evidence, 4))
                    });
                let mut right_lane = self
                    .integer_mask_lane(operation.inputs[1], operation.inputs[0], lane, &evidence)
                    .or_else(|| Self::narrow_splat_word(&right, &evidence))
                    .unwrap_or_else(|| {
                        Self::word_lane(self.compound_lane(right.clone(), lane, &evidence, 4))
                    });
                if invert {
                    let right_ty = right_lane.ty.clone();
                    right_lane = unary_expr("~", right_lane, right_ty, &evidence);
                }
                let left_ty = left_lane.ty.clone();
                packed = Self::insert_lane(
                    packed,
                    lane,
                    binary_expr(name, left_lane, right_lane, left_ty, &evidence),
                    &evidence,
                    0,
                );
            }
            return packed;
        }

        let mut lhs = self.value(operation.inputs[0]);
        if self.implicit_zero_extend_32_to_64() && self.operation_bits(operation) == 64 {
            // `and x8, x20, #0xff` 的掩码高 32 位全 0 时，按位与本身就已清零高 32 位，无需多写一层 `(ulong)(uint)`。
            let mask_clears_high32 = name == "&"
                && !invert
                && ((SemanticConstants::try_int64(&right)
                    .is_some_and(|mask| (mask as u64) & !0xFFFF_FFFFu64 == 0))
                    || (SemanticConstants::try_int64(&lhs)
                        .is_some_and(|mask| (mask as u64) & !0xFFFF_FFFFu64 == 0)));
            if !mask_clears_high32 {
                lhs = self.zero_extend_32bit_register_write(
                    operation.inputs[0],
                    lhs,
                    &operation.evidence,
                );
                right = self.zero_extend_32bit_register_write(
                    operation.inputs[1],
                    right,
                    &operation.evidence,
                );
            }
        }

        if invert {
            let right_ty = right.ty.clone();
            right = unary_expr("~", right, right_ty, &operation.evidence);
        }
        binary_expr(
            name,
            lhs,
            right,
            self.output_type(operation),
            &operation.evidence,
        )
    }

    /// ARM64（ARM ARM C1.2.4）：任意写 32 位 W 寄存器的指令都会把对应 64 位 X 寄存器的高 32 位清零。
    pub(crate) fn zero_extend_32bit_register_write(
        &mut self,
        input: SsaValueId,
        operand: Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        if matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            || !matches!(&operand.ty, TypeConstraint::Integer { width, signedness, .. }
                if *width <= 32 && *signedness != Signedness::Unsigned)
            || self
                .definition(input)
                .is_none_or(|def| self.operation_bits(def) != 32)
        {
            return operand;
        }
        let u32_ty = int_ty(32, Signedness::Unsigned, evidence);
        let u64_ty = int_ty(64, Signedness::Unsigned, evidence);
        unary_expr(
            "zero_extend",
            unary_expr("cast", operand, u32_ty, evidence),
            u64_ty,
            evidence,
        )
    }

    /// 常量操作数与一颗整数 lane 的向量做按位运算时，它的第 lane 条是那 32 位的整数常量。
    fn integer_mask_lane(
        &mut self,
        constant: SsaValueId,
        other: SsaValueId,
        lane: i32,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        self.is_integer_lane_vector(other)
            .then(|| self.stored_simd_element(constant, 32, lane))
            .flatten()
            .map(|bits| {
                const_i64(
                    bits as u32 as i64,
                    int_ty(32, Signedness::Unknown, evidence),
                    evidence,
                )
            })
    }

    /// 两个寄存器操作数的向量按位运算（.8b / .16b 排列）按 32 位切成几段。
    fn vector_logical_lanes(&mut self, operation: &SsaOperation) -> Option<i32> {
        let text = attr(operation, "operand-text").unwrap_or("");
        let lanes = if text.contains(".16b") {
            4
        } else if text.contains(".8b") {
            2
        } else {
            0
        };
        (lanes > 0
            && operation.inputs.iter().any(|input| {
                self.definition(*input).is_some_and(|definition| {
                    self.is_lane_tuple(definition) && !Self::is_narrow_splat(definition)
                })
            }))
        .then_some(lanes)
    }

    /// 8 / 16 位元素的 splat：按 32 位一段切开时每段是元素重复几次拼成的数。
    fn is_narrow_splat(definition: &SsaOperation) -> bool {
        attr(definition, "vector-splat") == Some("true")
            && VectorFormatEvidence::parse(attr(definition, "operand-text").unwrap_or(""))
                .is_some_and(|(element, _)| matches!(element, 1 | 2))
    }

    /// 窄元素常数 splat 的一段 32 位：元素按宽度重复铺满 4 字节。不是这种值为 null。
    fn narrow_splat_word(
        value: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.lane_splat"
            || arguments.len() != 1
            || !matches!(access_width, 1 | 2)
        {
            return None;
        }
        let element = &arguments[0];
        if matches!(
            &element.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_) | ConstValue::F64(_),
                ..
            }
        ) {
            return None;
        }
        let bits = SemanticConstants::try_int64(element)?;
        let unit: u64 = if *access_width == 1 {
            (bits as u8) as u64
        } else {
            (bits as u16) as u64
        };
        let mut word: u64 = 0;
        let mut offset = 0;
        while offset < 4 {
            word |= unit << (offset * 8);
            offset += access_width;
        }
        Some(const_i64(
            word as u32 as i64,
            int_ty(32, Signedness::Unknown, evidence),
            evidence,
        ))
    }

    /// C# `WritesGeneralPurposeRegister` (Expressions.cs:3649) — approximated
    /// from the destination register text: first operand register is w/x.
    /// NOTE(port): verify against the lead core's definition at integration.
    fn writes_general_purpose_register(&mut self, operation: &SsaOperation) -> bool {
        let Some(text) = attr(operation, "operand-text") else {
            return false;
        };
        let first = text.trim_start();
        matches!(first.chars().next(), Some('w' | 'W' | 'x' | 'X'))
            && first.chars().nth(1).is_some_and(|c| c.is_ascii_digit())
    }

    /// 取反源操作数没能建模的修饰符写进 intrinsic 名字（`arm64.bic.ror7`）。
    fn modifier_suffix(mnemonic: &str, operation: &SsaOperation) -> String {
        if !matches!(mnemonic, "bic" | "bics" | "orn" | "eon" | "mvn") {
            return String::new();
        }
        let Some(text) = attr(operation, "operand-text") else {
            return String::new();
        };
        let closing = text.rfind(']').map(|index| index as i32).unwrap_or(-1);
        let modifiers = [
            (", lsl ", "lsl"),
            (", lsr ", "lsr"),
            (", asr ", "asr"),
            (", ror ", "ror"),
            (", sxtw", "sxtw"),
            (", uxtw", "uxtw"),
            (", sxth", "sxth"),
            (", uxth", "uxth"),
        ];
        let text_lower = text.to_ascii_lowercase();
        let mut best: i32 = -1;
        let mut found_name = "";
        for (marker, modifier_name) in modifiers {
            if let Some(index) = text_lower.rfind(marker) {
                let index = index as i32;
                if index >= 0 && index >= best && index >= closing {
                    best = index;
                    found_name = modifier_name;
                }
            }
        }
        if best < 0 {
            return String::new();
        }
        let rest_start = (best as usize) + 2 + found_name.len();
        let mut rest = text[rest_start..].trim_start();
        if let Some(stripped) = rest.strip_prefix('#') {
            rest = stripped;
        }
        let digits: usize = rest
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .map(char::len_utf8)
            .sum();
        if digits == 0 {
            format!(".{found_name}")
        } else {
            format!(".{}{}", found_name, &rest[..digits])
        }
    }

    fn has_unmodeled_modifier(operation: &SsaOperation) -> bool {
        let Some(text) = attr(operation, "operand-text") else {
            return false;
        };
        if attr(operation, "family") == Some("move-wide") {
            return false;
        }
        // `add x8, sp, #1, lsl #12`：移位修饰的是立即数，lifting 已把 4096 折进常数输入并打上 immediate-shift。
        if attr(operation, "immediate-shift") == Some("true") {
            return false;
        }
        // `movi v.2s, #0x3f, lsl #24`：移位已经展开进通道位型。
        if attr(operation, "family") == Some("vector-immediate")
            || attr(operation, "vector-splat") == Some("true")
        {
            return false;
        }
        let lower = text.to_ascii_lowercase();
        lower.contains(", lsl ")
            || lower.contains(", lsr ")
            || lower.contains(", asr ")
            || lower.contains(", ror ")
            || lower.contains(", uxt")
            || lower.contains(", sxt")
    }

    // -----------------------------------------------------------------------
    // 尾部（C# Expressions.cs:3499-5357）：Value/ValueCore 家族、ArityUnknown
    // 参数剪裁、EntryUse 读取集、HFA/双寄存器返回、EmitResult、移位/扩展/
    // 索引加载/修正比较。lead 于集成期补齐（F6 首轮到 3500；F4b 的 Resolution
    // 尾部与之互引，故此处一次给齐）。
    // -----------------------------------------------------------------------

    pub(crate) fn value(&self, id: SsaValueId) -> Arc<SemanticExpression> {
        self.value_core(id, None)
    }

    pub(crate) fn value_with_type(
        &self,
        id: SsaValueId,
        ty: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        self.value_core(id, Some(ty.clone()))
    }

    pub(crate) fn value_core(
        &self,
        id: SsaValueId,
        refined: Option<TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        C_LOWER_VALUE.time(|| self.value_core_inner(id, refined))
    }

    fn value_core_inner(
        &self,
        id: SsaValueId,
        refined: Option<TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        let id = self.representative(id);
        let known = { self.known_values_cell.borrow().get(&id).cloned() };
        if let Some(known) = known {
            return known;
        }

        let inferred = self.inferred.get(&id).cloned();
        let refined_type: Option<TypeConstraint> = match (inferred, refined) {
            (Some(inferred), Some(refined)) => {
                let def_is_phi_object = self.definition(id).is_some_and(|def| {
                    def.opcode == MachineOpcode::Phi
                        && matches!(&inferred, TypeConstraint::ManagedReference { ty: Some(owner), .. }
                            if owner.namespace.as_ref() == "System" && owner.name.as_ref() == "Object")
                });
                if !matches!(
                    refined,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                ) && SharedGenericUseFolding::is_erased_result(&inferred)
                    && !SharedGenericUseFolding::is_erased_result(&refined)
                    && !def_is_phi_object
                {
                    Some(refined)
                } else {
                    Some(inferred)
                }
            }
            (Some(inferred), None) => Some(inferred),
            (None, refined) => refined,
        };

        let Some(value) = self.source.values.get(&id) else {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unknown {
                    reason: Arc::from(format!("SSA 值 {id} 不存在")),
                    address: None,
                },
                ty: TypeConstraint::Unknown {
                    evidence: EvidenceSet::empty(),
                },
                evidence: EvidenceSet::empty(),
            });
        };
        let value = value.clone();

        if let Some(constant) = self
            .type_model
            .resolve_constant(self.source, &value)
            .filter(|fact| fact.can_rewrite())
        {
            let expression = Arc::new(SemanticExpression::constant(
                const_value_of(&constant.value.value),
                constant.value.ty.clone(),
                value.evidence.union(&constant.evidence),
            ));
            return self.refine_or_cache(id, expression, &refined_type);
        }

        if let Some(bits) = value.constant {
            let expression = Arc::new(SemanticExpression::constant(
                ConstValue::U64(bits),
                value.ty.clone(),
                value.evidence.clone(),
            ));
            return self.refine_or_cache(id, expression, &refined_type);
        }

        let variable: &str = &value.variable;
        if !self.defined_values.contains(&id)
            && (variable == "x1" || variable == "w1")
            && let Some(producer) = self.killed_by(id).map(|d| d)
            && self.returns_in_two_general_registers(Some(&producer))
        {
            let lane = self.second_return_lane(&producer, &value.evidence);
            return self.cache_value(id, lane);
        }

        if !self.defined_values.contains(&id)
            && let Some(element) = Self::vector_register_number(variable)
            && (1..=3).contains(&element)
            && let Some(call) = self.killed_by(id).map(|d| d)
            && call.opcode == MachineOpcode::Call
            && let Some(returned) = self.hfa_return_element(&call, element, &value.evidence)
        {
            return self.cache_value(id, returned);
        }

        if !self.defined_values.contains(&id) {
            if crate::cached_env!("IL2CPP_DEBUG_BIND").is_some() {
                eprintln!(
                    "[lower-unbound] method={} id={:?} rep={:?} known={} var={}#{}",
                    self.source.method,
                    id,
                    self.representative(id),
                    self.known_values_cell.borrow().contains_key(&self.representative(id)),
                    value.variable,
                    value.version
                );
            }
            let mut reason = format!("未绑定的 SSA live-in {}#{}", value.variable, value.version);
            let pending = self.killed_by(id).map(|d| d);
            if (variable == "x1" || variable == "w1")
                && let Some(pending) = &pending
                && pending.opcode == MachineOpcode::Call
                && !pending.outputs.is_empty()
                && self.defined_values.contains(&pending.outputs[0])
                && self.resolved_call(pending)
                    .is_none()
                && let SemanticExpressionKind::Local { id: result_id, .. } =
                    &self.value(pending.outputs[0]).kind
            {
                reason += &LateSecondReturnLaneFolding::marker(*result_id);
            } else if let Some(lane) = Self::vector_register_number(variable)
                && (1..=3).contains(&lane)
                && let Some(killer) = &pending
                && killer.opcode == MachineOpcode::Call
                && let Some(carrier) = self.hfa_whole(killer)
                && let SemanticExpressionKind::Local { id: carrier_id, .. } = carrier.kind
            {
                reason += &LateHfaReturnElementFolding::marker(carrier_id, lane);
            }

            let expression = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unknown {
                    reason: Arc::from(reason),
                    address: Self::evidence_address(&value.evidence),
                },
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            });
            self.known_values_cell
                .borrow_mut()
                .insert(id, expression.clone());
            return expression;
        }

        let mut refined_type = refined_type;
        if matches!(refined_type, Some(TypeConstraint::Float { .. }))
            && variable.len() >= 2
            && matches!(variable.as_bytes()[0], b'x' | b'w')
            && variable[1..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit())
        {
            refined_type = None;
        }

        // Scoped borrow first: the scrutinee temporary would live through the
        // branch and panic the `borrow_mut` below (RefCell already borrowed).
        let existing_local = { self.locals_cell.borrow().get(&id).cloned() };
        if let Some(local) = existing_local {
            if let Some(refined) = &refined_type
                && Self::is_more_specific(refined, &local.ty)
            {
                let refined_local = Arc::new(SemanticExpression {
                    kind: local.kind.clone(),
                    ty: refined.clone(),
                    evidence: local.evidence.clone(),
                });
                self.locals_cell
                    .borrow_mut()
                    .insert(id, refined_local.clone());
                return refined_local;
            }
            return local;
        }

        let ty = refined_type.unwrap_or_else(|| value.ty.clone());
        let preferred_name = if value.variable.trim().is_empty() {
            None
        } else {
            Some(Arc::from(value.variable.as_ref()))
        };
        let expression = Arc::new(SemanticExpression::local(
            id.0,
            preferred_name,
            ty,
            value.evidence.clone(),
        ));
        let expression = Arc::new({
            let mut rebuilt = (*expression).clone();
            if let SemanticExpressionKind::Local {
                ssa_identity: slot, ..
            } = &mut rebuilt.kind
            {
                *slot = OriginScope::identity_of(self.source, id);
            }
            rebuilt
        });
        self.locals_cell.borrow_mut().insert(id, expression.clone());
        expression
    }

    fn cache_value(
        &self,
        id: SsaValueId,
        expression: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        self.known_values_cell
            .borrow_mut()
            .insert(id, expression.clone());
        expression
    }

    fn refine_or_cache(
        &self,
        id: SsaValueId,
        expression: Arc<SemanticExpression>,
        refined: &Option<TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        if let Some(refined_expr) = Self::refine(&expression, refined.as_ref()) {
            return refined_expr;
        }
        self.cache_value(id, expression)
    }

    /// C# `Refine(Constant, refined)`：立即数按目标类型重定型（仅当目标能装下
    /// 且与常数自身类型名不同）。返回 `None` 时调用方走 `Cache`。
    pub(crate) fn refine(
        constant: &Arc<SemanticExpression>,
        refined: Option<&TypeConstraint>,
    ) -> Option<Arc<SemanticExpression>> {
        let Some(refined) = refined else { return None };
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return None;
        };
        if matches!(value, ConstValue::Null | ConstValue::Str(_)) {
            return None;
        }
        // C# Refine: `constant.Value is 0UL or 0L or 0` — 只有整型零能写成引用类型。
        let zero = matches!(
            value,
            ConstValue::I32(0) | ConstValue::I64(0) | ConstValue::U64(0)
        );
        let fits = match refined {
            TypeConstraint::Integer { .. }
            | TypeConstraint::Enum { .. }
            | TypeConstraint::Float { .. } => true,
            TypeConstraint::ManagedValue { ty, .. } => ty.namespace.as_ref() == "System",
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. } => zero,
            _ => false,
        };
        if !fits || Self::csharp_type_name(refined) == Self::csharp_type_name(&constant.ty) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: constant.kind.clone(),
            ty: refined.clone(),
            evidence: constant.evidence.union(&refined.evidence()),
        }))
    }

    fn csharp_type_name(ty: &TypeConstraint) -> String {
        match ty {
            TypeConstraint::Integer {
                width, signedness, ..
            } => {
                if *signedness == Signedness::Unsigned {
                    format!("i{width}u")
                } else {
                    format!("i{width}")
                }
            }
            TypeConstraint::Float { width, .. } => format!("f{width}"),
            TypeConstraint::Enum { ty, .. } => ty.full_name(),
            TypeConstraint::ManagedValue { ty, .. } => ty.full_name(),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => reference.full_name(),
            _ => Self::type_short_name(ty).to_string(),
        }
    }

    fn type_short_name(ty: &TypeConstraint) -> &'static str {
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

    fn is_more_specific(candidate: &TypeConstraint, current: &TypeConstraint) -> bool {
        if matches!(candidate, TypeConstraint::Unknown { .. }) {
            return false;
        }
        match current {
            TypeConstraint::Unknown { .. } => true,
            TypeConstraint::NativePointer { .. } => {
                !matches!(candidate, TypeConstraint::NativePointer { .. })
            }
            TypeConstraint::Integer { width: 64, .. } => matches!(
                candidate,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
            ),
            _ => false,
        }
    }

    pub(crate) fn output_type(&self, operation: &SsaOperation) -> TypeConstraint {
        let Some(&first) = operation.outputs.first() else {
            return TypeConstraint::Unknown {
                evidence: operation.evidence.clone(),
            };
        };
        let Some(output) = self.source.values.get(&first) else {
            return TypeConstraint::Unknown {
                evidence: operation.evidence.clone(),
            };
        };
        let ty = output.ty.clone();
        let evidence = output.evidence.clone();
        if matches!(ty, TypeConstraint::Float { width: 128, .. })
            && let Some(scalar) = Self::scalar_float_destination_width(operation)
        {
            return TypeConstraint::Float {
                width: scalar,
                evidence,
            };
        }
        if matches!(
            ty,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) && let Some(arithmetic) = Self::scalar_float_arithmetic_width(operation)
        {
            return TypeConstraint::Float {
                width: arithmetic,
                evidence,
            };
        }
        ty
    }

    pub(crate) fn access_size(&self, operation: &SsaOperation) -> i32 {
        parse_attr_int(operation, "size")
            .filter(|size| *size > 0)
            .unwrap_or(0)
    }

    pub(crate) fn inputs(&self, operation: &SsaOperation) -> Arc<[SemanticExpression]> {
        operation
            .inputs
            .iter()
            .map(|input| (*self.value(*input)).clone())
            .collect::<Vec<_>>()
            .into()
    }

    pub(crate) fn unknown(
        &self,
        operation: &SsaOperation,
        reason: &str,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unknown {
                reason: Arc::from(reason),
                address: Self::evidence_address(&operation.evidence),
            },
            ty: self.output_type(operation),
            evidence: operation.evidence.clone(),
        })
    }

    pub(crate) fn evidence_address(evidence: &EvidenceSet) -> Option<u64> {
        evidence.items().iter().find_map(|item| item.address_start)
    }

    pub(crate) fn consumers_of(&self, id: SsaValueId) -> Option<Vec<SsaOperation>> {
        let cache_empty = { self.consumers.borrow().is_none() };
        if cache_empty {
            let mut map: indexmap::IndexMap<SsaValueId, Vec<SsaOperation>> =
                indexmap::IndexMap::new();
            for block in self.source.blocks.values() {
                for operation in block.operations.iter() {
                    for input in operation
                        .inputs
                        .iter()
                        .chain(operation.phi_inputs.iter().map(|phi| &phi.value))
                    {
                        map.entry(*input).or_default().push(operation.clone());
                    }
                }
            }
            *self.consumers.borrow_mut() = Some(map);
        }
        self.consumers
            .borrow()
            .as_ref()
            .and_then(|map| map.get(&id))
            .cloned()
    }

    pub(crate) fn try_input(
        &self,
        operation: &SsaOperation,
        index: i32,
        refined: Option<&TypeConstraint>,
    ) -> Option<Arc<SemanticExpression>> {
        if index < 0 || index as usize >= operation.inputs.len() {
            return None;
        }
        let expression = self.value(operation.inputs[index as usize]);
        if let Some(refined) = refined
            && matches!(expression.kind, SemanticExpressionKind::Constant { .. })
            && let Some(refined_constant) = Self::refine(&expression, Some(refined))
        {
            return Some(refined_constant);
        }
        Some(expression)
    }

    fn scalar_float_destination_width(operation: &SsaOperation) -> Option<i32> {
        let text = attr(operation, "operand-text")?;
        if text.len() <= 1 {
            return None;
        }
        let destination = text.split(',').next()?.trim();
        if destination.len() < 2 || !destination[1..].chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        match destination.chars().next() {
            Some('s') => Some(32),
            Some('h') => Some(16),
            _ => None,
        }
    }

    fn scalar_float_arithmetic_width(operation: &SsaOperation) -> Option<i32> {
        let mnemonic = attr(operation, "mnemonic")?;
        if mnemonic.len() <= 1 {
            return None;
        }
        let rejected = !mnemonic.starts_with('f') && mnemonic != "scvtf" && mnemonic != "ucvtf"
            || mnemonic.starts_with("fcm")
            || mnemonic.starts_with("fac")
            || mnemonic.starts_with("fjcvt")
            || mnemonic.len() > 5
                && mnemonic.starts_with("fcvt")
                && matches!(mnemonic.as_bytes()[4], b'z' | b'a' | b'm' | b'n' | b'p')
                && matches!(mnemonic.as_bytes()[5], b's' | b'u')
            || matches!(
                mnemonic,
                "fmov" | "fcmp" | "fcmpe" | "fccmp" | "fccmpe" | "fcsel"
            );
        if rejected {
            return None;
        }
        let text = attr(operation, "operand-text")?;
        if text.len() <= 1 {
            return None;
        }
        let destination = text.split(',').next()?.trim();
        if destination.len() < 2 || !destination[1..].chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        match destination.chars().next() {
            Some('s') => Some(32),
            Some('h') => Some(16),
            Some('d') => Some(64),
            _ => None,
        }
    }

    fn vector_register_number(register: &str) -> Option<i32> {
        if register.len() < 2 {
            return None;
        }
        if !matches!(
            register.as_bytes()[0],
            b'v' | b'q' | b'd' | b's' | b'h' | b'b'
        ) {
            return None;
        }
        let number: i32 = register[1..].parse().ok()?;
        (number >= 0 && number < 8).then_some(number)
    }

    pub(crate) fn killed_by(&self, id: SsaValueId) -> Option<SsaOperation> {
        C_LOWER_KILLED.time(|| self.killed_by_inner(id))
    }

    fn killed_by_inner(&self, id: SsaValueId) -> Option<SsaOperation> {
        if self.killers.borrow().is_none() {
            let mut killers: indexmap::IndexMap<SsaValueId, SsaOperation> =
                indexmap::IndexMap::new();
            for block in self.source.blocks.values() {
                for operation in block.operations.iter() {
                    for killed in operation.kills.iter() {
                        killers
                            .entry(*killed)
                            .or_insert_with(|| operation.clone());
                    }
                }
            }
            *self.killers.borrow_mut() = Some(killers);
        }
        self.killers
            .borrow()
            .as_ref()
            .and_then(|map| map.get(&id).cloned())
    }

    pub(crate) fn returns_in_two_general_registers(&self, call: Option<&SsaOperation>) -> bool {
        let Some(call) = call else { return false };
        if call.opcode != MachineOpcode::Call || call.outputs.is_empty() {
            return false;
        }
        let Some(abi) = &self.resolvers.abi else {
            return false;
        };
        let returned = self.returned_value_type(call);
        matches!(returned, TypeConstraint::ManagedValue { .. })
            && is_two_register_aggregate(abi.try_classify_value_type_return(&returned).as_ref())
    }

    pub(crate) fn returned_value_type(&self, call: &SsaOperation) -> TypeConstraint {
        let first = call.outputs[0];
        let ty = self.value(first).ty.clone();
        if matches!(ty, TypeConstraint::ManagedValue { .. }) {
            return ty;
        }
        // C# L3800-3806：`(Fields ?? MetadataUsages) is IMethodReturnTypeLookup` 不成立、
        // 或没有 MetadataUsages、或调用目标解不出时原样返回 `ty`——L3822 的调用回退不可达。
        // Rust 对应查找面是 `method_returns` 槽；装配未填时退回 `instance_fields` 上同源的
        // 合并方法（同一具体适配器的两个 trait 实现），不静默当「查不到」。
        let returns_adapter = self.resolvers.method_return_adapter();
        let fields_face = self.resolvers.fields_adapter();
        if returns_adapter.is_none() && fields_face.is_none() {
            return ty;
        }
        let Some(usages) = &self.resolvers.metadata_usages else {
            return ty;
        };
        let Some(target) = self.resolved_call(call)
            .and_then(|fact| fact.value.method.clone())
        else {
            return ty;
        };
        for input in call.inputs.iter() {
            let Some(definition) = self.definition(*input).cloned() else {
                continue;
            };
            let Some(fact) = usages.resolve_usage(self.source, &definition) else {
                continue;
            };
            if !fact.can_rewrite() {
                continue;
            }
            let binding = &fact.value;
            if binding.kind != MetadataUsageKind::Method {
                continue;
            }
            let Some(method) = &binding.method else {
                continue;
            };
            if SharedGenericUseFolding::method_definition_name(&method.name)
                != SharedGenericUseFolding::method_definition_name(&target.name)
            {
                continue;
            }
            if !(method.declaring_type.is_constructed() || method.is_constructed()) {
                continue;
            }
            let declared = match &returns_adapter {
                Some(returns) => returns.method_return_type(method),
                None => fields_face
                    .as_ref()
                    .and_then(|returns| returns.method_return_type(method)),
            };
            if let Some(declared) = declared {
                return declared;
            }
        }
        // 结果寄存器没人读（只用高半）时输出还没定型，按解析出的调用目标的返回类型算（C# L3821-3824）。
        if matches!(ty, TypeConstraint::Unknown { .. })
            && let Some(resolved) = self.resolved_call(call)
                .and_then(|fact| fact.value.return_type.clone())
            && matches!(resolved, TypeConstraint::ManagedValue { .. })
        {
            return resolved;
        }
        ty
    }

    fn second_return_lane(
        &self,
        producer: &SsaOperation,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let whole = self.value(producer.outputs[0]);
        let returned = self.returned_value_type(producer);
        if let TypeConstraint::ManagedValue { ty: owner, .. } = &returned
            && let Some(fields) = self.resolvers.fields_adapter()
            && let Some(field) = fields.find_instance_field(owner, 8, None)
            && matches!(
                &field.ty,
                TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
                    | TypeConstraint::Integer { width: 64, .. }
                    | TypeConstraint::Float { width: 64, .. }
            )
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(whole),
                    is_static: false,
                },
                ty: field.ty.clone(),
                evidence: evidence.clone(),
            });
        }
        RegisterLanes::load_lane(&whole, 1, evidence)
    }

    fn hfa_return_element(
        &self,
        call: &SsaOperation,
        element: i32,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let abi = self.resolvers.abi.as_ref()?;
        let whole = self.hfa_whole(call)?;
        let managed = match &whole.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => return None,
        };
        let managed_ty = whole.ty.clone();
        let layout = abi.try_classify_value_type_return(&managed_ty)?;
        if !layout.is_homogeneous_floating_aggregate() {
            return None;
        }
        let count = layout.homogeneous_element_count;
        if element >= count {
            return None;
        }
        let width = if layout.homogeneous_element_kind == Some(Aapcs64TypeKind::Float64) {
            64
        } else {
            32
        };
        if let Some(fields) = self.resolvers.fields_adapter()
            && let Some(field) = InstanceOffsetFields::resolve(
                &managed,
                i64::from(element) * i64::from(width / 8),
                &whole,
                &*fields,
                None,
                evidence,
                None,
            )
            && matches!(&field.ty, TypeConstraint::Float { width: found, .. } if *found == width)
        {
            return Some(Arc::new(field));
        }
        Some(intrinsic_expr(
            "load.compound_part",
            vec![
                whole.clone(),
                Arc::new(SemanticExpression::constant(
                    ConstValue::I64(i64::from(element)),
                    int_ty(32, Signedness::Signed, evidence),
                    evidence.clone(),
                )),
            ],
            TypeConstraint::Float {
                width,
                evidence: evidence.clone(),
            },
            evidence,
            0,
        ))
    }

    fn hfa_whole(&self, call: &SsaOperation) -> Option<Arc<SemanticExpression>> {
        let key = call.source_operation.0.abs() as usize;
        let carrier = { self.hfa_carriers.borrow().get(&key).cloned() };
        if let Some(carrier) = carrier {
            return Some(carrier);
        }
        let primary = call.outputs.iter().copied().find(|output| {
            self.source
                .values
                .get(output)
                .is_some_and(|carried| carried.variable.as_ref() == "v0")
        })?;
        if !self.defined_values.contains(&primary) {
            return None;
        }
        Some(self.value(primary))
    }

    pub(crate) fn hfa_carrier(
        &mut self,
        call: &SsaOperation,
        expression: &Arc<SemanticExpression>,
        target: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let (scalar_bits, owner) = match (&target.ty, &expression.ty) {
            (
                TypeConstraint::Float { width, .. },
                TypeConstraint::ManagedValue { ty: owner, .. },
            ) => (*width, owner.clone()),
            _ => return None,
        };
        let abi = self.resolvers.abi.as_ref()?;
        let managed_ty = expression.ty.clone();
        let layout = abi.try_classify_value_type_return(&managed_ty)?;
        if !layout.is_homogeneous_floating_aggregate() {
            return None;
        }
        let width = if layout.homogeneous_element_kind == Some(Aapcs64TypeKind::Float64) {
            64
        } else {
            32
        };
        if width != scalar_bits {
            return None;
        }
        let fields = self.resolvers.fields_adapter()?;
        let whole = Arc::new(SemanticExpression::local(
            self.next_synthetic_local,
            None,
            managed_ty.clone(),
            call.evidence.clone(),
        ));
        let Some(field) =
            InstanceOffsetFields::resolve(&owner, 0, &whole, &*fields, None, &call.evidence, None)
        else {
            return None;
        };
        if !matches!(&field.ty, TypeConstraint::Float { width: first, .. } if *first == scalar_bits)
        {
            return None;
        }
        self.next_synthetic_local += 1;
        let key = call.source_operation.0.abs() as usize;
        self.hfa_carriers.borrow_mut().insert(key, whole.clone());
        Some((whole, Arc::new(field)))
    }

    pub(crate) fn frame_address_expression(
        &self,
        value: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Local {
            id: local_id,
            preferred_name,
            ..
        } = &value.kind
        else {
            return value.clone();
        };
        let is_sp = preferred_name
            .as_deref()
            .is_some_and(|name| self.is_stack_pointer_register(name));
        let arithmetic = if is_sp {
            None
        } else {
            self.definition(SsaValueId(*local_id))
                .and_then(|definition| {
                    if definition.inputs.len() == 2
                        && matches!(
                            definition.opcode,
                            MachineOpcode::Add | MachineOpcode::Subtract
                        )
                    {
                        Some(definition.clone())
                    } else {
                        None
                    }
                })
        };
        let Some(arithmetic) = arithmetic else {
            return binary_expr(
                "+",
                value.clone(),
                const_i64(
                    0,
                    int_ty(self.pointer_bits(), Signedness::Signed, &value.evidence),
                    &value.evidence,
                ),
                int_ty(self.pointer_bits(), Signedness::Unknown, &value.evidence),
                &value.evidence,
            );
        };
        let left = self.value(arithmetic.inputs[0]);
        let right = self.value(arithmetic.inputs[1]);
        let operator = if arithmetic.opcode == MachineOpcode::Add {
            "+"
        } else {
            "-"
        };
        let swapped = arithmetic.opcode == MachineOpcode::Add
            && matches!(left.kind, SemanticExpressionKind::Constant { .. });
        let (l, r) = if swapped {
            (right, left)
        } else {
            (left, right)
        };
        binary_expr(
            operator,
            l,
            r,
            int_ty(self.pointer_bits(), Signedness::Unknown, &value.evidence),
            &value.evidence,
        )
    }

    /// C# `Unknown(operation, reason, type)`（核心三参版）：位移地址取自证据。
    pub(crate) fn unknown_at(
        &self,
        operation: &SsaOperation,
        reason: &str,
        ty: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unknown {
                reason: Arc::from(reason),
                address: Self::evidence_address(&operation.evidence),
            },
            ty: ty.clone(),
            evidence: operation.evidence.clone(),
        })
    }

    /// C# `ExtendedRegister`（Expressions.cs:5141）：按操作数宽截断/扩展，
    /// 再按 scale 左移。
    pub(crate) fn extended_register(
        &self,
        value: Arc<SemanticExpression>,
        signed: bool,
        bits: i32,
        scale: i32,
        operation: &SsaOperation,
    ) -> Arc<SemanticExpression> {
        let evidence = &operation.evidence;
        let wide = self.operation_bits(operation);
        let extended = if bits >= wide {
            value.clone()
        } else if signed {
            let truncated = unary_expr(
                "truncate",
                value.clone(),
                int_ty(bits, Signedness::Signed, evidence),
                evidence,
            );
            unary_expr(
                "sign_extend",
                truncated,
                int_ty(wide, Signedness::Signed, evidence),
                evidence,
            )
        } else {
            let mask: i64 = if bits >= 64 { -1 } else { (1i64 << bits) - 1 };
            binary_expr(
                "&",
                value.clone(),
                Arc::new(SemanticExpression::constant(
                    ConstValue::I64(mask),
                    int_ty(wide, Signedness::Unsigned, evidence),
                    evidence.clone(),
                )),
                int_ty(wide, Signedness::Unsigned, evidence),
                evidence,
            )
        };
        if scale == 0 {
            return extended;
        }
        let ty = extended.ty.clone();
        binary_expr(
            "<<",
            extended,
            Arc::new(SemanticExpression::constant(
                ConstValue::I64(i64::from(scale)),
                int_ty(32, Signedness::Signed, evidence),
                evidence.clone(),
            )),
            ty,
            evidence,
        )
    }

    pub(crate) fn argument_slot_registers(
        operation: &SsaOperation,
        target_index: Option<i32>,
    ) -> Option<Vec<String>> {
        let layout = attr(operation, "argument-registers")?;
        if layout.is_empty() {
            return None;
        }
        let mut names: Vec<String> = Vec::new();
        for raw in layout.split(',') {
            let part = raw.trim();
            if part.is_empty() {
                continue;
            }
            let Some(dash) = part.find('-') else {
                names.push(part.to_string());
                continue;
            };
            let prefix = part.chars().next()?;
            let from: i32 = part[1..dash].trim().parse().ok()?;
            let to: i32 = part[dash + 2..].trim().parse().ok()?;
            for register in from..=to {
                names.push(format!("{prefix}{register}"));
            }
        }
        let expected = target_index.unwrap_or(operation.inputs.len() as i32);
        (expected as usize == names.len()).then_some(names)
    }

    pub(crate) fn indirect_target_input_index(operation: &SsaOperation) -> Option<i32> {
        if attr(operation, "indirect") != Some("true") {
            return None;
        }
        let index: i32 = attr(operation, "target-input-index")?.trim().parse().ok()?;
        if index < 0 || index as usize >= operation.inputs.len() {
            return None;
        }
        Some(index)
    }

    fn is_argument_register(register: Option<&str>) -> bool {
        let Some(register) = register else {
            return false;
        };
        if register.len() != 2 {
            return false;
        }
        let bytes = register.as_bytes();
        let index = bytes[1] as i32 - b'0' as i32;
        match bytes[0] {
            b'x' | b'w' => (1..=7).contains(&index),
            b'v' | b'd' | b's' | b'q' | b'h' | b'b' => (0..=7).contains(&index),
            _ => false,
        }
    }

    fn is_own_method_info(value: &SemanticExpression) -> bool {
        matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref().starts_with("runtime.methodinfo"))
    }

    fn is_proven_hidden_method_info(
        &mut self,
        input: SsaValueId,
        value: &SemanticExpression,
    ) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
            && (name.as_ref().starts_with("metadata.method:")
                || name.as_ref().starts_with("runtime.methodinfo")
                || name.as_ref().starts_with("rgctx.methodinfo"))
        {
            return true;
        }
        let Some(definition) = self.definition(input).cloned() else {
            return false;
        };
        self.resolvers
            .metadata_usages
            .as_ref()
            .and_then(|usages| usages.resolve_usage(self.source, &definition))
            .is_some_and(|fact| {
                fact.can_rewrite()
                    && matches!(
                        fact.value.kind,
                        MetadataUsageKind::Method | MetadataUsageKind::RuntimeGenericContext
                    )
            })
    }

    pub(crate) fn callee_entry_use(
        &self,
        operation: &SsaOperation,
    ) -> Option<super::semantic_resolvers::EntryRegisterUse> {
        let uses = self.resolvers.entry_uses.as_ref()?;
        let target = Self::try_instruction_target(operation)?;
        uses.entry_use(target)
    }

    pub(crate) fn callee_ignores_indirect_result(&self, operation: &SsaOperation) -> bool {
        self.callee_entry_use(operation).is_some_and(|use_| {
            (use_.general & (1u32 << super::semantic_resolvers::EntryRegisterUse::INDIRECT_RESULT))
                == 0
        })
    }

    pub(crate) fn with_elision_note(&self, evidence: &EvidenceSet, elided: i32) -> EvidenceSet {
        let mut noted = if elided == 0 {
            evidence.clone()
        } else {
            evidence.add(EvidenceRef::new(
                EvidenceSourceKind::Derived,
                EvidenceConfidence::Fact,
                "abi.unset-argument-register",
                format!("{} 个实参寄存器未设置保持省略;详细信息见上文", elided),
            ))
        };
        let into_frame = self.dropped_frame_structure_return.get();
        self.dropped_frame_structure_return.set(false);
        if into_frame {
            noted = noted.add(EvidenceRef::new(
                EvidenceSourceKind::Derived,
                EvidenceConfidence::Fact,
                "abi.sret-frame",
                "x8 指向当前帧(sret 目的地):按帧内结构返回处理",
            ));
        }
        noted
    }

    fn current_method_returns_register(&self, register: &str) -> bool {
        if is_void_type(&self.method_model.return_type)
            || self.method_model.returns_through_shared_buffer()
        {
            return false;
        }
        if matches!(
            self.method_model.return_type,
            TypeConstraint::Unknown { .. }
        ) {
            return true;
        }
        if let TypeConstraint::ManagedValue { .. } = &self.method_model.return_type
            && let Some(abi) = &self.resolvers.abi
        {
            let layout = abi.try_classify_value_type_return(&self.method_model.return_type);
            if !layout
                .as_ref()
                .is_some_and(|l| l.is_homogeneous_floating_aggregate())
                && layout.as_ref().is_some_and(|l| l.size > 16)
            {
                return false;
            }
        }
        let ty = self.method_model.return_type.clone();
        // C# `ReturnInputIndices` 在 Abi 为空时 accepted=null 照样给出首个返回寄存器。
        let accepted = if matches!(ty, TypeConstraint::ManagedValue { .. }) && !is_void_type(&ty) {
            self.resolvers
                .abi
                .as_ref()
                .and_then(|abi| abi.try_classify_value_type_return(&ty))
        } else {
            None
        };
        for index in super::semantic_lowering_session::return_input_indices_with_lanes(
            &ty,
            accepted.as_ref(),
            self.resolvers.abi.as_deref(),
            self.native_return_float_lanes_value(),
        ) {
            let reg = match index {
                0 => "x0",
                1 => "v0",
                2 => "x1",
                3 => "v1",
                4 => "v2",
                5 => "v3",
                _ => continue,
            };
            if reg == register {
                return true;
            }
        }
        false
    }

    fn used_inputs(&self, operation: &SsaOperation) -> Vec<SsaValueId> {
        if operation.opcode == MachineOpcode::Return {
            if is_void_type(&self.method_model.return_type)
                || self.method_model.returns_through_shared_buffer()
            {
                return Vec::new();
            }
            let ty = self.method_model.return_type.clone();
            // C# `ReturnInputIndices` 在 Abi 为空时照样给出首个返回寄存器。
            let accepted =
                if matches!(ty, TypeConstraint::ManagedValue { .. }) && !is_void_type(&ty) {
                    self.resolvers
                        .abi
                        .as_ref()
                        .and_then(|abi| abi.try_classify_value_type_return(&ty))
                } else {
                    None
                };
            return super::semantic_lowering_session::return_input_indices_with_lanes(
                &ty,
                accepted.as_ref(),
                self.resolvers.abi.as_deref(),
                self.native_return_float_lanes_value(),
            )
            .into_iter()
            .filter(|index| *index >= 0 && (*index as usize) < operation.inputs.len())
            .map(|index| operation.inputs[index as usize])
            .collect();
        }
        operation
            .inputs
            .iter()
            .copied()
            .chain(operation.phi_inputs.iter().map(|phi| phi.value))
            .collect()
    }

    fn collect_read_values(&self) -> IndexSet<SsaValueId> {
        let mut read: IndexSet<SsaValueId> = IndexSet::new();
        let mut passed_through: Vec<(SsaValueId, SsaOperation, String)> = Vec::new();
        let source = self.source;
        for operation in source
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if matches!(
                operation.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall
            ) && let Some(use_) = self.callee_entry_use(operation)
                && let Some(slots) = Self::argument_slot_registers(
                    operation,
                    Self::indirect_target_input_index(operation),
                )
            {
                for (index, input) in operation.inputs.iter().enumerate() {
                    if index >= slots.len()
                        || use_.reads(&slots[index])
                        || operation.opcode == MachineOpcode::TailCall
                            && use_.returns(&slots[index])
                    {
                        read.insert(*input);
                    } else if use_.returns(&slots[index]) && !use_.only_preserves(&slots[index]) {
                        passed_through.push((*input, operation.clone(), slots[index].clone()));
                    }
                }
                continue;
            }
            for input in self.used_inputs(operation) {
                read.insert(input);
            }
        }
        loop {
            let mut changed = false;
            for (input, call, register) in &passed_through {
                if !read.contains(input) && self.result_read(call, register, &read) {
                    read.insert(*input);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        read
    }

    fn ensure_read_values(&self) {
        if self.read_values_cache.borrow().is_none() {
            let values = self.collect_read_values();
            *self.read_values_cache.borrow_mut() = Some(values);
        }
    }

    fn result_read(
        &self,
        call: &SsaOperation,
        register: &str,
        read: &IndexSet<SsaValueId>,
    ) -> bool {
        if register.len() != 2 {
            return false;
        }
        let suffix = &register[1..];
        let want_general = register.as_bytes()[0] == b'x';
        call.outputs.iter().chain(call.kills.iter()).any(|value| {
            read.contains(value)
                && self.source.values.get(value).is_some_and(|after| {
                    after.variable.len() > 1
                        && &after.variable[1..] == suffix
                        && matches!(after.variable.as_bytes()[0], b'x' | b'w') == want_general
                })
        })
    }

    fn reads_after_call(&self, call: &SsaOperation, register: &str) -> bool {
        if call.opcode == MachineOpcode::TailCall && self.current_method_returns_register(register) {
            return true;
        }
        self.ensure_read_values();
        let read = self.read_values_cache.borrow();
        match read.as_ref() {
            Some(read) => self.result_read(call, register, read),
            None => false,
        }
    }

    pub(crate) fn arity_unknown_arguments(
        &mut self,
        operation: &SsaOperation,
    ) -> (Arc<[SemanticExpression]>, i32) {
        let target_index = Self::indirect_target_input_index(operation);
        let slots = Self::argument_slot_registers(operation, target_index);
        let mut arguments: Vec<SemanticExpression> = Vec::new();
        let mut registers: Vec<Arc<str>> = Vec::new();
        let register_of = |index: usize| -> Arc<str> {
            if Some(index as i32) == target_index {
                Arc::from("target")
            } else if let Some(slots) = &slots
                && index < slots.len()
            {
                Arc::from(slots[index].as_str())
            } else {
                Arc::from("?")
            }
        };
        let mut dropped = 0;
        self.dropped_frame_structure_return.set(false);
        self.dropped_structure_return = None;
        let mut float_registers: [Option<Arc<SemanticExpression>>; 8] = Default::default();
        let entry_use = self.callee_entry_use(operation);
        for (index, input) in operation.inputs.iter().enumerate() {
            let input = *input;
            let value = self.value(input);
            let ssa = self.source.values.get(&input);
            let slot_register: Option<String> = match (&slots, ssa) {
                (Some(slots), _) if index < slots.len() => Some(slots[index].clone()),
                (_, Some(ssa)) => Some(ssa.variable.to_string()),
                _ => None,
            };
            if Some(index as i32) != target_index
                && let Some(target) = target_index
                && operation.inputs[target as usize] == input
                && slot_register.as_deref() == ssa.map(|s| s.variable.as_ref())
            {
                dropped += 1;
                continue;
            }
            if let Some(use_) = &entry_use
                && let Some(slots) = &slots
                && index < slots.len()
                && !use_.reads(&slots[index])
                && !(use_.returns(&slots[index])
                    && !use_.only_preserves(&slots[index])
                    && self.reads_after_call(operation, &slots[index]))
                && !(!Self::is_own_method_info(&value)
                    && self.is_proven_hidden_method_info(input, &value))
            {
                dropped += 1;
                continue;
            }
            if Some(index as i32) != target_index && slot_register.as_deref() == Some("x8") {
                if slots.is_none() && self.is_proven_hidden_method_info(input, &value) {
                    arguments.push((*value).clone());
                    registers.push(register_of(index));
                    continue;
                }
                if FramePointerAddressFolding::is_frame_address(&value)
                    && !self.callee_ignores_indirect_result(operation)
                {
                    self.dropped_frame_structure_return.set(true);
                    self.dropped_structure_return = Some(self.frame_address_expression(&value));
                }
                dropped += 1;
                continue;
            }
            let uninformative = self.is_clobbered(input)
                || (matches!(value.kind, SemanticExpressionKind::Unknown { .. })
                    && !self.defined_values.contains(&input));
            if uninformative
                && Self::is_argument_register(slot_register.as_deref())
                && Some(index as i32) != target_index
            {
                if matches!(ssa.map(|s| s.variable.as_ref()), Some("x1" | "w1"))
                    && let Some(producer) = if self.is_clobbered(input) {
                        self.definition(input).cloned()
                    } else {
                        self.killed_by(input)
                    }
                    && self.returns_in_two_general_registers(Some(&producer))
                {
                    arguments
                        .push((*self.second_return_lane(&producer, &operation.evidence)).clone());
                    registers.push(register_of(index));
                    continue;
                }
                if target_index.is_some()
                    && slot_register.as_deref().is_some_and(|slot| {
                        slot.len() == 2
                            && matches!(slot.as_bytes()[0], b'x' | b'w')
                            && (b'0'..=b'7').contains(&slot.as_bytes()[1])
                    })
                    && matches!(ssa.map(|s| s.variable.as_ref()), Some("x1" | "w1"))
                    && slot_register.as_deref() != ssa.map(|s| s.variable.as_ref())
                    && let SemanticExpressionKind::Unknown { reason, .. } = &value.kind
                    && reason.contains(super::late_second_return_lane_folding::MARKER_START)
                {
                    arguments.push((*value).clone());
                    registers.push(register_of(index));
                    continue;
                }
                if target_index.is_some()
                    && let Some(vector) = slot_register
                        .as_deref()
                        .and_then(Self::vector_register_number)
                    && ((self.is_clobbered(input)
                        && self
                            .definition(input)
                            .is_some_and(|def| def.opcode == MachineOpcode::Call))
                        || (matches!(&value.kind, SemanticExpressionKind::Unknown { reason, .. }
                            if LateHfaReturnElementFolding::producer(reason).is_some())))
                {
                    float_registers[vector as usize] = Some(value.clone());
                }
                dropped += 1;
                continue;
            }
            arguments.push((*value).clone());
            registers.push(register_of(index));
        }
        self.argument_registers = if slots.is_none() {
            Arc::from(Vec::<Arc<str>>::new())
        } else {
            registers.into()
        };
        let last_float = float_registers
            .iter()
            .rposition(|slot| slot.is_some())
            .map(|i| i as i32)
            .unwrap_or(-1);
        let mut dropped_floats: Vec<SemanticExpression> = Vec::new();
        for slot in float_registers
            .iter()
            .take((last_float + 1).max(0) as usize)
        {
            match slot {
                Some(expression) => dropped_floats.push((**expression).clone()),
                None => {
                    dropped_floats.push(SemanticExpression::float_register_hole().as_ref().clone())
                }
            }
        }
        self.dropped_float_registers = dropped_floats.into();
        (arguments.into(), dropped)
    }

    pub(crate) fn must_evaluate(opcode: MachineOpcode) -> bool {
        matches!(
            opcode,
            MachineOpcode::Load
                | MachineOpcode::SignedDivide
                | MachineOpcode::UnsignedDivide
                | MachineOpcode::Opaque
        )
    }

    fn try_build_flag_intrinsic(
        &self,
        operation: &SsaOperation,
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let (flag_name, flag_args) = self.extract_flag_producer(operation, expression);
        if !matches!(
            flag_name.as_ref(),
            "arm64.nzcv.and" | "arm64.nzcv.add" | "arm64.nzcv.subtract"
        ) {
            return None;
        }
        let flags_type = operation
            .outputs
            .first()
            .and_then(|first| self.source.values.get(first))
            .map(|value| value.ty.clone())
            .unwrap_or_else(|| TypeConstraint::Integer {
                width: 4,
                signedness: Signedness::Unsigned,
                evidence: operation.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            });
        Some(intrinsic_expr(
            &flag_name,
            flag_args.iter().cloned().collect(),
            flags_type,
            &operation.evidence,
            0,
        ))
    }

    fn extract_flag_producer(
        &self,
        operation: &SsaOperation,
        expression: &Arc<SemanticExpression>,
    ) -> (String, Vec<Arc<SemanticExpression>>) {
        let narrow32 = self.operation_bits(operation) == 32;
        let fit = |arg: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if narrow32 {
                Self::narrow_compare_operand(arg, operation)
            } else {
                arg
            }
        };
        if operation.opcode == MachineOpcode::And
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
            && operator.as_ref() == "&"
        {
            return (
                "arm64.nzcv.and".to_string(),
                vec![fit(left.clone()), fit(right.clone())],
            );
        }
        if operation.opcode == MachineOpcode::Add {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
                && operator.as_ref() == "+"
            {
                return (
                    "arm64.nzcv.add".to_string(),
                    vec![fit(left.clone()), fit(right.clone())],
                );
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "ptr.add"
                && arguments.len() == 2
            {
                return (
                    "arm64.nzcv.add".to_string(),
                    vec![
                        fit(Arc::new(arguments[0].clone())),
                        fit(Arc::new(arguments[1].clone())),
                    ],
                );
            }
        }
        if operation.opcode == MachineOpcode::Subtract {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
                && operator.as_ref() == "-"
            {
                return (
                    "arm64.nzcv.subtract".to_string(),
                    vec![fit(left.clone()), fit(right.clone())],
                );
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "ptr.subtract"
                && arguments.len() == 2
            {
                return (
                    "arm64.nzcv.subtract".to_string(),
                    vec![
                        fit(Arc::new(arguments[0].clone())),
                        fit(Arc::new(arguments[1].clone())),
                    ],
                );
            }
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "-"
            && (operation.opcode == MachineOpcode::Subtract
                || matches!(attr(operation, "mnemonic"), Some("negs" | "ngcs")))
        {
            let width = if narrow32 { 32 } else { 64 };
            return (
                "arm64.nzcv.subtract".to_string(),
                vec![
                    Arc::new(SemanticExpression::constant(
                        ConstValue::I64(0),
                        int_ty(width, Signedness::Signed, &operation.evidence),
                        operation.evidence.clone(),
                    )),
                    fit(operand.clone()),
                ],
            );
        }
        let flag_op_name = if operation.opcode == MachineOpcode::Opaque {
            attr(operation, "mnemonic").unwrap_or("opaque").to_string()
        } else {
            format!("{:?}", operation.opcode).to_lowercase()
        };
        let raw_inputs = self.inputs(operation);
        let args = if narrow32 {
            raw_inputs
                .iter()
                .map(|arg| fit(Arc::new(arg.clone())))
                .collect()
        } else {
            raw_inputs.iter().map(|arg| Arc::new(arg.clone())).collect()
        };
        (format!("arm64.nzcv.{flag_op_name}"), args)
    }

    fn flag_args_reference_local(args: &[Arc<SemanticExpression>], local_id: i32) -> bool {
        args.iter().any(|arg| {
            SemanticExpressionWalk::all(Some(arg))
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
        })
    }

    pub(crate) fn emit_result(
        &mut self,
        operation: &SsaOperation,
        expression: &Arc<SemanticExpression>,
        statements: &mut Vec<SemanticStatement>,
        preserve_when_unused: bool,
    ) {
        if operation.outputs.is_empty() {
            if preserve_when_unused {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: expression.clone(),
                    },
                    evidence: operation.evidence.clone(),
                });
            }
            return;
        }

        if operation.outputs.len() == 1
            && attr(operation, "writes-flags") == Some("true")
            && let Some(flags_only) = self.try_build_flag_intrinsic(operation, expression)
        {
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: self.value(operation.outputs[0]),
                    value: flags_only,
                },
                evidence: operation.evidence.clone(),
            });
            return;
        }

        let mut expression = expression.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && Self::is_lane_wise_operation(name)
            && !self.writes_general_purpose_register(operation)
            && let Some(scalar_lane_op) = self.try_broadcast_value(&expression, 0)
        {
            expression = scalar_lane_op;
        }

        self.record_broadcast(operation.outputs[0], &expression);
        let broadcast_target = self.value_with_type(operation.outputs[0], &expression.ty);
        if let SemanticExpressionKind::Local { id: local_id, .. } = &broadcast_target.kind {
            self.record_local_broadcast(*local_id, &expression);
        }

        if let SemanticExpressionKind::Field { .. } = &expression.kind
            && let Some((width, _)) = WideAccessEvidence::read(&expression.evidence)
            && width > 4
        {
            let representative = self.representative(operation.outputs[0]);
            self.wide_field_reads
                .borrow_mut()
                .insert(representative.0, (*expression).clone());
            if let SemanticExpressionKind::Local { id: local_id, .. } = &broadcast_target.kind {
                self.wide_field_reads
                    .borrow_mut()
                    .insert(*local_id, (*expression).clone());
            }
        }

        self.note_slot_reload(operation, &broadcast_target);

        let writes_trailing_flags =
            operation.outputs.len() > 1 && attr(operation, "writes-flags") == Some("true");
        let mut pre_mutation_snapshot: Option<Arc<SemanticExpression>> = None;
        let mut trailing_flags_intrinsic: Option<Arc<SemanticExpression>> = None;
        if writes_trailing_flags {
            let flags_out = *operation.outputs.last().unwrap();
            let flags_type = self
                .source
                .values
                .get(&flags_out)
                .map(|value| value.ty.clone())
                .unwrap_or_else(|| int_ty(4, Signedness::Unsigned, &operation.evidence));
            let (mut flag_name, mut flag_args) = self.extract_flag_producer(operation, &expression);
            if let SemanticExpressionKind::Local { id: dst_id, .. } = &broadcast_target.kind
                && Self::flag_args_reference_local(&flag_args, *dst_id)
            {
                if flag_name == "arm64.nzcv.and" {
                    flag_name = "arm64.nzcv.result".to_string();
                    flag_args = vec![broadcast_target.clone()];
                } else if !(flag_name == "arm64.nzcv.subtract"
                    && flag_args.len() == 2
                    && matches!(&flag_args[0].kind, SemanticExpressionKind::Local { id: left_id, .. } if *left_id == *dst_id)
                    && !Self::flag_args_reference_local(&flag_args[1..], *dst_id)
                    && SemanticConstants::try_int64(&flag_args[1]).is_some_and(|step| step != 0))
                {
                    let snapshot = Arc::new(SemanticExpression::local(
                        self.next_synthetic_local,
                        Some(Arc::from("pre")),
                        broadcast_target.ty.clone(),
                        operation.evidence.clone(),
                    ));
                    self.next_synthetic_local += 1;
                    flag_args = flag_args
                        .iter()
                        .map(|arg| {
                            SemanticExpressionMap::map(arg.clone(), &|node: Arc<SemanticExpression>| {
                                if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == *dst_id) {
                                    Arc::new(SemanticExpression {
                                        kind: snapshot.kind.clone(),
                                        ty: node.ty.clone(),
                                        evidence: node.evidence.clone(),
                                    })
                                } else {
                                    node
                                }
                            })
                        })
                        .collect();
                    pre_mutation_snapshot = Some(snapshot);
                }
            }
            trailing_flags_intrinsic = Some(intrinsic_expr(
                &flag_name,
                flag_args.iter().cloned().collect(),
                flags_type,
                &operation.evidence,
                0,
            ));
        }

        if let Some(snapshot) = &pre_mutation_snapshot {
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: snapshot.clone(),
                    value: broadcast_target.clone(),
                },
                evidence: operation.evidence.clone(),
            });
        }
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: broadcast_target.clone(),
                value: expression.clone(),
            },
            evidence: operation.evidence.clone(),
        });
        let last_index = operation.outputs.len() - 1;
        for index in 1..operation.outputs.len() {
            if index == last_index
                && let Some(flags) = &trailing_flags_intrinsic
            {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: self.value(operation.outputs[index]),
                        value: flags.clone(),
                    },
                    evidence: operation.evidence.clone(),
                });
                continue;
            }
            if index == 1
                && operation.opcode == MachineOpcode::Piece
                && attr(operation, "writeback") == Some("true")
                && attr(operation, "memory-element") == Some("true")
                && operation.inputs.len() >= 2
            {
                let base_expr = self.value(operation.inputs[1]);
                let mut step_expr: Option<Arc<SemanticExpression>> = None;
                if let Some(reg_input) = parse_attr_int(operation, "post-index-reg-input")
                    && reg_input >= 0
                    && (reg_input as usize) < operation.inputs.len()
                {
                    step_expr = Some(self.value(operation.inputs[reg_input as usize]));
                } else if let Some(imm_step) = parse_attr_int(operation, "post-index-step") {
                    step_expr = Some(Arc::new(SemanticExpression::constant(
                        ConstValue::I64(i64::from(imm_step)),
                        int_ty(64, Signedness::Signed, &operation.evidence),
                        operation.evidence.clone(),
                    )));
                } else if let Some(elem_bits) = parse_attr_int(operation, "element-width")
                    && elem_bits > 0
                {
                    step_expr = Some(Arc::new(SemanticExpression::constant(
                        ConstValue::I64(i64::from(elem_bits / 8)),
                        int_ty(64, Signedness::Signed, &operation.evidence),
                        operation.evidence.clone(),
                    )));
                }
                if let Some(step) = step_expr {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: self.value(operation.outputs[index]),
                            value: intrinsic_expr(
                                ADDRESS_WRITEBACK,
                                vec![base_expr.clone(), step],
                                base_expr.ty.clone(),
                                &operation.evidence,
                                0,
                            ),
                        },
                        evidence: operation.evidence.clone(),
                    });
                    continue;
                }
            }
            let ty = self
                .source
                .values
                .get(&operation.outputs[index])
                .map(|value| value.ty.clone())
                .unwrap_or_else(|| TypeConstraint::Unknown {
                    evidence: operation.evidence.clone(),
                });
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: self.value(operation.outputs[index]),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unknown {
                            reason: Arc::from("多结果操作仅执行一次，其余结果未建模"),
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

    pub(crate) fn try_lower_shifted_register(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        let inverted = attr(operation, "invert-rhs") == Some("true");
        if operation.inputs.len() == 2
            && !inverted
            && let Some(extended_name) = Self::try_data_operator(operation.opcode)
            && let Some((signed, bits, scale)) = Self::try_parse_register_extend(operation)
            && ((bits == 8 || bits == 16)
                || (bits == 32
                    && scale == 0
                    && self.is_wider_packed_struct(
                        &self
                            .value(operation.inputs[self.shifted_register_input(operation)])
                            .ty,
                    ))
                || (bits == 32
                    && self.operation_bits(operation) == self.pointer_bits()
                    && self.pointer_bits() == 64
                    && ((!signed && scale > 0)
                        || (scale == 0
                            && matches!(&self.value(operation.inputs[if self.shifted_register_input(operation) == 0 { 1 } else { 0 }]).ty,
                                TypeConstraint::Integer { width, .. } if *width <= 32))
                        || (!signed
                            && scale == 0
                            && matches!(&self.value(operation.inputs[if self.shifted_register_input(operation) == 0 { 1 } else { 0 }]).ty,
                                TypeConstraint::Integer { .. })))))
        {
            let extended_index = self.shifted_register_input(operation);
            let plain = self.value(operation.inputs[if extended_index == 0 { 1 } else { 0 }]);
            let extended_value = self.value(operation.inputs[extended_index]);
            let extended = self.extended_register(extended_value, signed, bits, scale, operation);
            let ty = self.output_type(operation);
            if matches!(extended_name, "+" | "-")
                && self.is_address_operand(&plain.ty)
                && self.operation_bits(operation) == self.pointer_bits()
            {
                return Some(intrinsic_expr(
                    if extended_name == "+" {
                        "ptr.add"
                    } else {
                        "ptr.subtract"
                    },
                    vec![plain.clone(), extended.clone()],
                    self.pointer_arithmetic_type(extended_name, &plain, &extended, ty),
                    &operation.evidence,
                    0,
                ));
            }
            return Some(binary_expr(
                extended_name,
                plain,
                extended,
                ty,
                &operation.evidence,
            ));
        }

        if operation.inputs.len() != 2 {
            return None;
        }
        let name = Self::try_data_operator(operation.opcode)?;
        let (shift_operator, amount) = Self::try_parse_register_shift(operation)?;
        let shifted_index = self.shifted_register_input(operation);
        let mut unshifted = self.value(operation.inputs[if shifted_index == 0 { 1 } else { 0 }]);
        let mut shifted = self.value(operation.inputs[shifted_index]);
        if amount > 0 {
            if !inverted
                && amount <= 4
                && self.is_address_operand(&shifted.ty)
                && !self.is_address_operand(&unshifted.ty)
            {
                std::mem::swap(&mut unshifted, &mut shifted);
            }
            let op_bits = self.operation_bits(operation);
            let shift_type = match &shifted.ty {
                TypeConstraint::Integer {
                    width, signedness, ..
                } if *width != op_bits => int_ty(op_bits, *signedness, &operation.evidence),
                other => other.clone(),
            };
            let amount_expr = Arc::new(SemanticExpression::constant(
                ConstValue::I64(i64::from(amount)),
                int_ty(32, Signedness::Signed, &operation.evidence),
                operation.evidence.clone(),
            ));
            shifted = binary_expr(
                shift_operator,
                shifted,
                amount_expr,
                shift_type,
                &operation.evidence,
            );
        }
        if inverted {
            let inverted_shifted = unary_expr(
                "~",
                shifted.clone(),
                shifted.ty.clone(),
                &operation.evidence,
            );
            let result = binary_expr(
                name,
                unshifted,
                inverted_shifted,
                self.output_type(operation),
                &operation.evidence,
            );
            return Some(result);
        }
        let ty = self.output_type(operation);
        if matches!(name, "+" | "-")
            && self.operation_bits(operation) == self.pointer_bits()
            && (self.is_address_operand(&unshifted.ty) || self.is_address_operand(&shifted.ty))
        {
            return Some(intrinsic_expr(
                if name == "+" {
                    "ptr.add"
                } else {
                    "ptr.subtract"
                },
                vec![unshifted.clone(), shifted.clone()],
                self.pointer_arithmetic_type(name, &unshifted, &shifted, ty),
                &operation.evidence,
                0,
            ));
        }
        Some(binary_expr(
            name,
            unshifted,
            shifted,
            ty,
            &operation.evidence,
        ))
    }

    fn shifted_register_input(&self, operation: &SsaOperation) -> usize {
        if operation.inputs.len() != 2 {
            return 1;
        }
        let Some(text) = attr(operation, "operand-text") else {
            return 1;
        };
        const NEEDLES: [&str; 11] = [
            ", lsl #", ", lsr #", ", asr #", ", sxtw", ", uxtw", ", sxth", ", uxth", ", sxtb",
            ", uxtb", ", sxtx", ", uxtx",
        ];
        let text_lower = text.to_ascii_lowercase();
        let mut marker = -1i32;
        for needle in NEEDLES {
            if let Some(index) = text_lower.rfind(needle) {
                marker = marker.max(index as i32);
            }
        }
        if marker <= 0 {
            return 1;
        }
        let head = &text[..marker as usize];
        let parts: Vec<&str> = head
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .collect();
        let Some(last_part) = parts.last() else {
            return 1;
        };
        let Some(shifted_name) = last_part.split_whitespace().next() else {
            return 1;
        };
        for index in (0..operation.inputs.len()).rev() {
            if self
                .source
                .values
                .get(&operation.inputs[index])
                .is_some_and(|value| {
                    Self::same_general_register(Some(&value.variable), shifted_name)
                })
            {
                return index;
            }
        }
        1
    }

    fn same_general_register(variable: Option<&str>, token: &str) -> bool {
        if variable.is_none_or(|v| v.is_empty()) {
            return false;
        }
        let variable = variable.unwrap().to_ascii_lowercase();
        let token = token.to_ascii_lowercase();
        if variable == token {
            return true;
        }
        variable.len() >= 2
            && token.len() >= 2
            && variable[1..] == token[1..]
            && matches!(variable.as_bytes()[0], b'x' | b'w')
            && matches!(token.as_bytes()[0], b'x' | b'w')
    }

    fn try_lower_indexed_load(&self, operation: &SsaOperation) -> Option<Arc<SemanticExpression>> {
        if operation.opcode != MachineOpcode::Load || operation.inputs.len() != 2 {
            return None;
        }
        let amount = Self::try_indexed_load_shift(operation)?;
        let index = self.apply_index_extend(operation, self.value(operation.inputs[1]));
        let index = if amount > 0 {
            let ty = index.ty.clone();
            let shifted = binary_expr(
                "<<",
                index.clone(),
                Arc::new(SemanticExpression::constant(
                    ConstValue::I64(i64::from(amount)),
                    int_ty(32, Signedness::Signed, &operation.evidence),
                    operation.evidence.clone(),
                )),
                ty,
                &operation.evidence,
            );
            shifted
        } else {
            index
        };
        let ty = if self.is_float_table_read(operation) {
            TypeConstraint::Float {
                width: self.access_size(operation) * 8,
                evidence: operation.evidence.clone(),
            }
        } else {
            self.output_type(operation)
        };
        Some(intrinsic_expr(
            "load.unknown",
            vec![self.value(operation.inputs[0]), index],
            ty,
            &operation.evidence,
            self.access_size(operation),
        ))
    }

    fn is_float_table_read(&self, operation: &SsaOperation) -> bool {
        if operation.outputs.len() != 1
            || !matches!(self.output_type(operation), TypeConstraint::Unknown { .. })
            || !matches!(self.access_size(operation), 4 | 8)
            || !matches!(
                self.value(operation.inputs[0]).kind,
                SemanticExpressionKind::Constant { .. }
            )
            || !self
                .source
                .values
                .get(&operation.outputs[0])
                .is_some_and(|output| output.variable.starts_with('v'))
        {
            return false;
        }
        let output = operation.outputs[0];
        !self.source.blocks.values().any(|block| {
            block.operations.iter().any(|use_op| {
                use_op.inputs.contains(&output)
                    && matches!(attr(use_op, "mnemonic"), Some("scvtf" | "ucvtf"))
            })
        })
    }

    fn apply_index_extend(
        &self,
        operation: &SsaOperation,
        index: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let mut extend = attr(operation, "index-extend")
            .map(|value| value.to_ascii_lowercase())
            .unwrap_or_default();
        if extend.is_empty()
            && let Some(op_text) = attr(operation, "operand-text")
        {
            if op_text.to_ascii_lowercase().contains(", uxtw") {
                extend = "uxtw".to_string();
            } else if op_text.to_ascii_lowercase().contains(", sxtw") {
                extend = "sxtw".to_string();
            }
        }
        if extend != "sxtw" && extend != "uxtw" {
            return index;
        }
        let signed = extend == "sxtw";
        if let TypeConstraint::Integer {
            width, signedness, ..
        } = &index.ty
            && *width <= 32
            && *signedness
                == if signed {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                }
        {
            return index;
        }
        let word_ty = int_ty(
            32,
            if signed {
                Signedness::Signed
            } else {
                Signedness::Unsigned
            },
            &operation.evidence,
        );
        let pointer_bits = self.pointer_bits();
        let wide_ty = int_ty(
            pointer_bits,
            if signed {
                Signedness::Signed
            } else {
                Signedness::Unsigned
            },
            &operation.evidence,
        );
        let mut narrowed = if matches!(&index.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
        {
            index.clone()
        } else {
            unary_expr("truncate", index.clone(), word_ty, &operation.evidence)
        };
        if !signed
            && !matches!(&narrowed.kind, SemanticExpressionKind::Constant { .. })
            && let TypeConstraint::Integer {
                width, signedness, ..
            } = &narrowed.ty
            && *width <= 32
            && *signedness != Signedness::Unsigned
        {
            let width = *width;
            narrowed = unary_expr(
                "cast",
                narrowed,
                int_ty(width, Signedness::Unsigned, &operation.evidence),
                &operation.evidence,
            );
        }
        if pointer_bits <= 32 {
            narrowed
        } else {
            unary_expr(
                if signed { "sign_extend" } else { "zero_extend" },
                narrowed,
                wide_ty,
                &operation.evidence,
            )
        }
    }

    fn try_indexed_load_shift(operation: &SsaOperation) -> Option<i32> {
        if let Some(amount) = parse_attr_int(operation, "index-shift")
            && (0..=4).contains(&amount)
        {
            return Some(amount);
        }
        Self::try_parse_index_extend_shift(operation)
    }

    fn try_parse_index_extend_shift(operation: &SsaOperation) -> Option<i32> {
        let text = attr(operation, "operand-text")?;
        let markers = [", lsl #", ", sxtw #", ", uxtw #", ", sxth #", ", uxth #"];
        let text_lower = text.to_ascii_lowercase();
        let mut best: i32 = -1;
        let mut shift = 0;
        for marker in markers {
            if let Some(index) = text_lower.rfind(marker) {
                let index = index as i32;
                if index < best {
                    continue;
                }
                let digits = &text[index as usize + marker.len()..];
                let token: String = digits
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect();
                let parsed: Option<i32> = Self::parse_immediate_amount(&token);
                if let Some(parsed) = parsed.filter(|p| (0..=4).contains(p)) {
                    best = index;
                    shift = parsed;
                }
            }
        }
        if best >= 0 {
            return Some(shift);
        }
        if text_lower.contains(", sxtw")
            || text_lower.contains(", uxtw")
            || text_lower.contains(", sxth")
            || text_lower.contains(", uxth")
        {
            return Some(0);
        }
        None
    }

    fn try_lower_modified_compare(
        &self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        if operation.opcode != MachineOpcode::Compare || operation.inputs.len() != 2 {
            return None;
        }
        let modified_index = self.shifted_register_input(operation);
        let plain = self.value(operation.inputs[if modified_index == 0 { 1 } else { 0 }]);
        let mut modified = self.value(operation.inputs[modified_index]);
        if let Some((signed, bits, scale)) = Self::try_parse_register_extend(operation) {
            modified = self.extended_register(modified, signed, bits, scale, operation);
        } else if let Some((shift_operator, amount)) = Self::try_parse_register_shift(operation)
            && matches!(shift_operator, "<<" | ">>u" | ">>")
        {
            if amount != 0 {
                let signedness = match shift_operator {
                    ">>u" => Signedness::Unsigned,
                    ">>" => Signedness::Signed,
                    _ => Signedness::Unknown,
                };
                modified = binary_expr(
                    shift_operator,
                    modified,
                    Arc::new(SemanticExpression::constant(
                        ConstValue::I64(i64::from(amount)),
                        int_ty(32, Signedness::Signed, &operation.evidence),
                        operation.evidence.clone(),
                    )),
                    int_ty(self.operation_bits(operation), signedness, &operation.evidence),
                    &operation.evidence,
                );
            }
        } else {
            return None;
        }
        let (left, right) = if modified_index == 0 {
            (modified, plain)
        } else {
            (plain, modified)
        };
        Some(binary_expr(
            "compare",
            left,
            right,
            self.output_type(operation),
            &operation.evidence,
        ))
    }

    fn parse_immediate_amount(text: &str) -> Option<i32> {
        let trimmed = text.trim().trim_start_matches('#').trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(hex) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            i32::from_str_radix(hex, 16).ok()
        } else {
            trimmed.parse::<i32>().ok()
        }
    }

    fn try_parse_register_extend(operation: &SsaOperation) -> Option<(bool, i32, i32)> {
        let text = attr(operation, "operand-text")?;
        if text.contains('[') {
            return None;
        }
        let last = text.rsplit(',').next()?.trim();
        let space = last.find(' ').unwrap_or(last.len());
        let kind = last[..space].to_ascii_lowercase();
        if kind.len() != 4 || &kind[1..3] != "xt" || !matches!(kind.as_bytes()[0], b's' | b'u') {
            return None;
        }
        let signed = kind.as_bytes()[0] == b's';
        let bits = match kind.as_bytes()[3] {
            b'b' => 8,
            b'h' => 16,
            b'w' => 32,
            b'x' => 64,
            _ => return None,
        };
        let mut scale = 0;
        if space < last.len() {
            let amount = last[space + 1..].trim();
            scale = Self::parse_immediate_amount(amount)?;
            if !(0..=4).contains(&scale) {
                return None;
            }
        }
        if space < last.len() && last[space + 1..].trim().is_empty() {
            scale = 0;
        }
        return Some((signed, bits, scale));
    }

    fn try_parse_register_shift(operation: &SsaOperation) -> Option<(&'static str, i32)> {
        let text = attr(operation, "operand-text")?;
        let text_lower = text.to_ascii_lowercase();
        const SHIFTS: [(&str, &str, i32, i32); 7] = [
            (", lsl #", "<<", 0, 63),
            (", lsr #", ">>u", 0, 63),
            (", asr #", ">>", 0, 63),
            (", sxtw #", "<<", 1, 4),
            (", uxtw #", "<<", 1, 4),
            (", sxth #", "<<", 1, 4),
            (", uxth #", "<<", 1, 4),
        ];
        let mut best: i32 = -1;
        let mut best_op: &'static str = "<<";
        let mut best_amount = 0;
        for (marker, op, min, max) in SHIFTS {
            if let Some(index) = text_lower.rfind(marker) {
                let index = index as i32;
                if index < best {
                    continue;
                }
                let digits = &text[index as usize + marker.len()..];
                let token: String = digits
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect();
                let parsed: Option<i32> = Self::parse_immediate_amount(&token);
                let Some(parsed) = parsed else { continue };
                if parsed < min || parsed > max {
                    continue;
                }
                // ...
                best = index;
                best_op = op;
                best_amount = parsed;
            }
        }
        if best < 0 {
            return None;
        }
        Some((best_op, best_amount))
    }

    pub(crate) fn is_wider_packed_struct(&self, ty: &TypeConstraint) -> bool {
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return false;
        };
        let Some(fields) = self.resolvers.fields_adapter() else {
            return false;
        };
        let Some(size) = fields.unboxed_instance_size(key, None) else {
            return false;
        };
        if size <= 4 {
            return false;
        }
        match fields.find_instance_field(key, 0, None) {
            Some(field) => field.key.name.as_ref() != "value__",
            // C# `is not { Key.Name: "value__" }` 对无字段（null）同样为真。
            None => true,
        }
    }

    fn try_data_operator(opcode: MachineOpcode) -> Option<&'static str> {
        match opcode {
            MachineOpcode::Add => Some("+"),
            MachineOpcode::Subtract => Some("-"),
            MachineOpcode::And => Some("&"),
            MachineOpcode::Or => Some("|"),
            MachineOpcode::Xor => Some("^"),
            _ => None,
        }
    }
}
