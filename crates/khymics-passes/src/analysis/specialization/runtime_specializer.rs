//! Port of `Khymics.Decompiler/Analysis/Specialization/RuntimeSpecializer.cs`.
//!
//! 按运行时事实特化一个方法体（部分求值）：读运行时类成员的已知位、已知位向前传、
//! 定长的块拷贝、FieldInfo* 小原生 helper 内联、隐藏返回缓冲、invoker 调用。
//! NOTE(port): C# 按对象引用建字典的地方（`loads` 等，键有跨克隆边界的）
//! 用 [`operation_match_key`] 的值身份对齐（地址 + 源运算 + 操作码 + 操作数）。

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use khymics_core::{FxIndexMap as IndexMap, FxIndexSet as IndexSet};
use khymics_core::ir::{
    BlockId, ControlFlowEdgeKind, MachineOpcode, SsaMethod, SsaOperation, SsaValueId,
};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::disasm::instruction_model::DecodedInstruction;
use khymics_frontend::disasm::instruction_substitution::{
    BlockClear, BlockCopy, CalledMethod, InlinedBody, InstructionSubstitution,
    InstructionSubstitutions, InvokedCallLayout, KnownCondition, LoadedConstant, LoadedValue,
    PrivateReturnBuffer, RegisterPiece, ResultIsArgument, ReturnFromBuffer,
};
use khymics_frontend::disasm::native_body_resolver::NativeFlow;

use super::super::origins::call_slots::CallSlots;
use super::super::origins::linear_form::{OriginRoot, OriginRootKind};
use super::super::origins::origin_analysis::{AddressKind, OriginFacts};
use super::super::origins::origin_types::{OriginTypes, RuntimeKind};
use super::super::origins::ssa_dominance::SsaDominance;
use super::super::register_operand_modifier::RegisterOperandModifier;
use super::frame_cell_promotion::FrameCellPromotion;
use super::runtime_class_image::{ClassShape, KnownBits, RuntimeClassImage};

/// 跨克隆边界认同一条运算的值身份：地址、源运算、操作码与全部操作数。
pub type OperationMatchKey = (u64, i32, MachineOpcode, Vec<i32>, Vec<i32>, Vec<(i32, i32)>);

pub fn operation_match_key(operation: &SsaOperation) -> OperationMatchKey {
    (
        operation.address,
        operation.source_operation.0,
        operation.opcode,
        operation.inputs.iter().map(|input| input.0).collect(),
        operation.outputs.iter().map(|output| output.0).collect(),
        operation
            .phi_inputs
            .iter()
            .map(|input| (input.predecessor.0, input.value.0))
            .collect(),
    )
}

/// 特化要问的、不在机器 SSA 里的事实。
#[derive(Default)]
pub struct SpecializationModel {
    pub field_offset: Option<Arc<dyn Fn(&TypeKey, i32) -> Option<i64>>>,
    pub native_body: Option<Arc<dyn Fn(u64) -> Option<Vec<DecodedInstruction>>>>,
    pub returns: Option<ReturnBufferPlan>,
    pub invoked_call: Option<Arc<dyn Fn(&MethodKey, bool) -> Option<InvokedCallLayout>>>,
    pub native_flow: Option<Arc<dyn Fn(u64) -> Option<NativeFlow>>>,
}

/// 方法经隐藏缓冲返回、而返回类型按标准约定经寄存器返回：值的各段装进哪些寄存器。
#[derive(Clone, Debug)]
pub struct ReturnBufferPlan {
    pub entry: u64,
    pub register: i32,
    pub pieces: Vec<RegisterPiece>,
}

fn promote_everywhere() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_PROMOTE_ALL") == Some("1"))
}

fn promote_disabled() -> bool {
    static VALUE: OnceLock<bool> = OnceLock::new();
    *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_NO_PROMOTE") == Some("1"))
}

fn trace_msg(trace: Option<&dyn Fn(&str)>, message: impl FnOnce() -> String) {
    if let Some(trace) = trace {
        trace(&message());
    }
}

pub struct RuntimeSpecializer;

impl RuntimeSpecializer {
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        facts: &OriginFacts,
        types: &OriginTypes,
        image: &RuntimeClassImage,
        shape_of: &dyn Fn(&TypeKey) -> Option<ClassShape>,
        address_of: &dyn Fn(&SsaOperation) -> Option<u64>,
        specialized: bool,
        trace: Option<&dyn Fn(&str)>,
        model: Option<&SpecializationModel>,
        cell_register: i32,
        unsettled: Option<&mut IndexSet<u64>>,
        kept_in_memory: Option<&IndexSet<u64>>,
    ) -> IndexMap<u64, InstructionSubstitution> {
        let method = facts.method();
        let empty: IndexMap<u64, InstructionSubstitution> = IndexMap::default();
        let spec_prof = crate::cached_env!("IL2CPP_SPEC_TIME") == Some("1");
        // Cell so the last mark's timestamp is stored without an
        // "assigned but never read" write (the chain only reads it between marks).
        let spec_last = std::cell::Cell::new(std::time::Instant::now());
        macro_rules! spec_mark {
            ($label:expr) => {
                if spec_prof {
                    let now = std::time::Instant::now();
                    eprintln!(
                        "[spec-plan] {}::{} {} {}ms",
                        method.method.declaring_type.name,
                        method.method.name,
                        $label,
                        now.duration_since(spec_last.replace(now)).as_millis()
                    );
                }
            };
        }
        spec_mark!("begin");

        // ① 读运行时类成员的访存点：每颗读出来的值的已知位。
        let mut seeds: IndexMap<SsaValueId, KnownBits> = IndexMap::default();
        let mut loads: IndexMap<OperationMatchKey, InstructionSubstitution> = IndexMap::default();
        let mut interesting = false;
        let mut seed_classify_ns: u128 = 0;
        let mut seed_shape_ns: u128 = 0;
        for site in facts.sites() {
            if site.is_store
                || site.values.is_empty()
                || site.size <= 0
                || site.size % site.values.len() as i32 != 0
            {
                continue;
            }
            let classify_started = std::time::Instant::now();
            let address = types.classify(&site.address);
            seed_classify_ns += classify_started.elapsed().as_nanos();
            if address.kind != AddressKind::Rooted {
                continue;
            }

            let owner = types.type_of(address.base);
            if owner.runtime == Some(RuntimeKind::FieldTable)
                && let Some(declaring) = &owner.subject
            {
                // FieldInfo.offset：第 i 个字段在这次实例化里的位移。
                if site.values.len() == 1
                    && let Some((field_size, offset_member)) = image.field_info()
                    && address.offset >= 0
                    && address.offset % field_size == offset_member.offset
                    && site.size == offset_member.size
                    && let Some(field_at) = model.and_then(|model| {
                        model.field_offset.as_ref().and_then(|offset_of| {
                            offset_of(declaring, (address.offset / field_size) as i32)
                        })
                    })
                    && let Some(offset_value) = method.values.get(&site.values[0])
                {
                    let bits = site.size * 8;
                    let raw =
                        KnownBits::new((field_at as u64) & width_mask(bits), width_mask(bits));
                    let extends = attribute_ref(&site.operation, "mnemonic")
                        .is_some_and(|load| load.contains("rs"));
                    seeds.insert(
                        site.values[0],
                        extended(raw, bits, extends, width_mask(offset_value.width)),
                    );
                    loads.insert(
                        operation_match_key(&site.operation),
                        InstructionSubstitution::LoadedConstant(LoadedConstant::new(vec![
                            LoadedValue::new(0, raw.value),
                        ])),
                    );
                    trace_msg(trace, || format!(
                            "读 {} 第 {} 个字段的 FieldInfo.offset = {}",
                            declaring.name,
                            address.offset / field_size,
                            field_at
                        ),
                    );
                }
                continue;
            }

            if !matches!(
                owner.runtime,
                Some(RuntimeKind::Klass | RuntimeKind::ObjectKlass)
            ) || owner.subject.is_none()
            {
                continue;
            }
            let subject = owner.subject.as_ref().unwrap();

            // 读 klass->fields：后面可能有吃 FieldInfo* 的 helper。
            interesting |= owner.runtime == Some(RuntimeKind::Klass)
                && image.class_fields() == Some(address.offset);
            let shape_started = std::time::Instant::now();
            let shape = shape_of(subject);
            seed_shape_ns += shape_started.elapsed().as_nanos();
            let Some(shape) = shape else {
                continue;
            };

            let element = site.size / site.values.len() as i32;
            let signed = attribute_ref(&site.operation, "signedness")
                .is_some_and(|value| value.eq_ignore_ascii_case("signed"))
                || attribute_ref(&site.operation, "mnemonic")
                    .is_some_and(|mnemonic| mnemonic == "ldpsw" || mnemonic.contains("rs"));
            let mut constants: Vec<LoadedValue> = Vec::new();
            for index in 0..site.values.len() {
                let Some(raw) = image.member(
                    &shape,
                    owner.runtime == Some(RuntimeKind::Klass),
                    address.offset + index as i64 * element as i64,
                    element,
                ) else {
                    continue;
                };
                let Some(loaded) = method.values.get(&site.values[index]) else {
                    continue;
                };
                seeds.insert(
                    site.values[index],
                    extended(raw, element * 8, signed, width_mask(loaded.width)),
                );
                if raw.covers(width_mask(element * 8)) {
                    constants.push(LoadedValue::new(index as i32, raw.value));
                }
                trace_msg(trace, || format!(
                        "读 {}{} +{}/{} = 0x{:X} 已知位 0x{:X}",
                        subject.name,
                        if owner.runtime == Some(RuntimeKind::Klass) {
                            ""
                        } else {
                            "（对象的类）"
                        },
                        address.offset + index as i64 * element as i64,
                        element,
                        raw.value,
                        raw.mask
                    ),
                );
            }
            if !constants.is_empty() {
                loads.insert(
                    operation_match_key(&site.operation),
                    InstructionSubstitution::LoadedConstant(LoadedConstant::new(constants)),
                );
            }
        }

        if spec_prof {
            eprintln!(
                "[spec-seeds] {}::{} classify={:.1}ms shape={:.1}ms sites={}",
                method.method.declaring_type.name,
                method.method.name,
                seed_classify_ns as f64 / 1e6,
                seed_shape_ns as f64 / 1e6,
                facts.sites().len()
            );
        }
        spec_mark!("seeds");
        // 运行时自己的结构指针填好之后不为空。
        let mut established: IndexMap<SsaValueId, KnownBits> = IndexMap::default();
        for site in facts.sites() {
            if !site.is_store
                && !site.values.is_empty()
                && site.values.len() == 1
                && site.size == if khymics_frontend::disasm::call_abi::is_arm32() { 4 } else { 8 }
                && !seeds.contains_key(&site.values[0])
                && types.is_established_pointer(site.values[0])
            {
                established.insert(
                    site.values[0],
                    KnownBits {
                        value: 0,
                        mask: 0,
                        non_zero: true,
                    },
                );
            }
        }
        if !established.is_empty()
            && (!seeds.is_empty()
                || specialized
                || interesting
                || Self::decides(method, &established))
        {
            for (value, bits) in &established {
                seeds.insert(*value, *bits);
            }
            trace_msg(trace, || format!("填好之后不为空的运行时指针：{} 次读", established.len()),
            );
        }

        let mut returns = model.and_then(|model| model.returns.clone());
        if returns.is_some()
            && method.blocks.values().any(|block| {
                block
                    .operations
                    .iter()
                    .any(|operation| operation.opcode == MachineOpcode::TailCall)
            })
        {
            // 尾调用把缓冲原样转交给别的函数去写：那条路上没有「返回前」可以装寄存器，不换。
            returns = None;
        }

        let mut invoked: IndexMap<OperationMatchKey, InstructionSubstitution> = IndexMap::default();
        let mut routed: IndexMap<OperationMatchKey, InstructionSubstitution> = IndexMap::default();
        let mut dominance: Option<SsaDominance> = None;
        if let Some(layout_of) = model.and_then(|model| model.invoked_call.as_ref()) {
            for call in method
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
            {
                if call.opcode != MachineOpcode::Call
                    || !is_indirect_call(call)
                    || attribute_ref(call, "managed-call").is_some()
                {
                    continue;
                }

                if let Some((target, dispatched)) = types.invoked_method(call) {
                    if let Some(layout) = layout_of(&target, dispatched) {
                        // 被调方法是从汇合出来的虚表格里取的：查找那一段只留查询 helper 那一路。
                        if let Some(joined) = types.invoked_through_join(call) {
                            let dominance =
                                dominance.get_or_insert_with(|| SsaDominance::new(method));
                            let Some(route) =
                                Self::lookup_route(method, facts, types, dominance, joined, trace)
                            else {
                                continue;
                            };
                            for (branch, holds) in route {
                                routed.insert(
                                    operation_match_key(&branch),
                                    InstructionSubstitution::KnownCondition(KnownCondition::new(
                                        holds,
                                    )),
                                );
                            }
                        }
                        invoked.insert(
                            operation_match_key(call),
                            InstructionSubstitution::InvokedCall(layout),
                        );
                    }
                } else if let Some((direct, register)) = types.called_method_pointer(call)
                    && let Some(standard) = layout_of(&direct, false)
                    && let Some(expected) = standard.method_register
                    && register == Some(expected)
                {
                    // 直接调 methodPointer：调用方已经按某套约定摆好了实参。
                    invoked.insert(
                        operation_match_key(call),
                        InstructionSubstitution::CalledMethod(CalledMethod::new(
                            standard.token.clone(),
                            standard.passed_registers(),
                        )),
                    );
                }
            }
        }

        if seeds.is_empty()
            && !specialized
            && !interesting
            && returns.is_none()
            && invoked.is_empty()
        {
            // 没有按运行时事实可定的东西。帧格提升目前只跟着特化过的方法做。
            if promote_everywhere() && !promote_disabled() {
                return FrameCellPromotion::plan(
                    facts,
                    &types.frame(),
                    address_of,
                    cell_register,
                    trace,
                    kept_in_memory,
                )
                .into_iter()
                .map(|(at, promoted)| (at, InstructionSubstitution::PromotedAccess(promoted)))
                .collect();
            }
            return empty;
        }

        spec_mark!("established");
        // 从帧格整格读回的值就是存进去的那颗值。
        let mut reloads: IndexMap<SsaValueId, (SsaValueId, OriginRootKind)> = IndexMap::default();
        for site in facts.sites() {
            if site.is_store || site.values.is_empty() {
                continue;
            }
            let mnemonic = attribute_ref(&site.operation, "mnemonic");
            let can_substitute = !loads.contains_key(&operation_match_key(&site.operation))
                && can_substitute_load(method, &site.operation, mnemonic, &site.values)
                && mnemonic.is_some_and(|name| {
                    matches!(
                        name,
                        "ldr"
                            | "ldur"
                            | "ldp"
                            | "ldrb"
                            | "ldurb"
                            | "ldrh"
                            | "ldurh"
                            | "ldrsb"
                            | "ldursb"
                            | "ldrsh"
                            | "ldursh"
                            | "ldrsw"
                            | "ldursw"
                    )
                })
                && site.values.len()
                    == if mnemonic.as_deref() == Some("ldp") {
                        2
                    } else {
                        1
                    }
                && site.values.iter().all(|value| {
                    method.values.get(value).is_some_and(|described| {
                        matches!(described.width, 32 | 64)
                            && described.variable.len() >= 2
                            && matches!(described.variable.as_bytes()[0], b'x' | b'w')
                            && described.variable.as_bytes()[1].is_ascii_digit()
                    })
                });
            let mut constants: Vec<LoadedValue> = Vec::new();
            for (index, value) in site.values.iter().enumerate() {
                let value = *value;
                if seeds.contains_key(&value) {
                    continue;
                }
                let form = facts.form_of(value);
                let stored = types.through(&form);
                if stored == form {
                    continue;
                }
                if stored.is_constant() {
                    let element = if site.size > 0 && !site.values.is_empty() {
                        site.size / site.values.len() as i32
                    } else {
                        0
                    };
                    let load_bits = if matches!(element, 1 | 2 | 4 | 8) {
                        element * 8
                    } else if stored.width() > 0 && stored.width() <= 64 {
                        stored.width()
                    } else {
                        64
                    };
                    let load_mask = width_mask(load_bits);
                    let raw_bits = (stored.constant() as u64) & load_mask;
                    let signed = attribute_ref(&site.operation, "signedness")
                        .is_some_and(|value| value.eq_ignore_ascii_case("signed"))
                        || mnemonic
                            .as_deref()
                            .is_some_and(|name| name == "ldpsw" || name.contains("rs"));
                    let pointer_bits = if khymics_frontend::disasm::call_abi::is_arm32() {
                        32
                    } else {
                        64
                    };
                    let dest_bits = operand_width(&site.operation).unwrap_or_else(|| {
                        method
                            .values
                            .get(&value)
                            .filter(|loaded| loaded.width > 0 && loaded.width <= 64)
                            .map(|loaded| loaded.width)
                            .unwrap_or(pointer_bits)
                    });
                    // 若目标 ABI 写 32 位寄存器隐式零扩展到 64 位（ARM64/X64），必须把高 32 位已知置 0；否则保持 32 位掩码。
                    let mut seeded = extended(
                        KnownBits::new(raw_bits, load_mask),
                        load_bits,
                        signed,
                        width_mask(dest_bits),
                    );
                    if dest_bits == 32 && !khymics_frontend::disasm::call_abi::is_arm32() {
                        seeded.value &= 0xFFFF_FFFF;
                        seeded.mask |= !0xFFFF_FFFFu64;
                    }
                    seeds.insert(value, seeded);
                    if can_substitute {
                        constants.push(LoadedValue::new(index as i32, seeded.value));
                    }
                } else if let Some((root, offset)) = stored.try_single_root()
                    && offset == 0
                    && root.value != value
                    && !matches!(
                        root.kind,
                        OriginRootKind::EntryStack | OriginRootKind::Undefined
                    )
                {
                    reloads.insert(value, (root.value, root.kind));
                }
            }
            if !constants.is_empty() {
                loads.insert(
                    operation_match_key(&site.operation),
                    InstructionSubstitution::LoadedConstant(LoadedConstant::new(constants)),
                );
            }
        }

        spec_mark!("reloads");
        // ② 已知位向前传到不动点。
        let Some(known) = KnownBitsAnalysis::run(method, &seeds, Some(&reloads)) else {
            return empty;
        };
        spec_mark!("knownbits");

        // ③ 逐条定案；同一个地址上的运算必须得出同一个结论，否则这个地址不动。
        let mut unsettled = unsettled;
        let mut proposals: IndexMap<u64, Option<InstructionSubstitution>> = IndexMap::default();
        for block_id in &known.order {
            let Some(block) = method.blocks.get(block_id) else {
                continue;
            };
            for operation in block.operations.iter() {
                if !matches!(
                    operation.opcode,
                    MachineOpcode::Load
                        | MachineOpcode::ConditionalBranch
                        | MachineOpcode::Select
                        | MachineOpcode::Call
                        | MachineOpcode::TailCall
                        | MachineOpcode::Return
                ) {
                    continue;
                }
                let Some(at) = address_of(operation) else {
                    continue;
                };
                let key = operation_match_key(operation);
                let proposal = match operation.opcode {
                    MachineOpcode::Load => loads.get(&key).cloned(),
                    MachineOpcode::ConditionalBranch => Self::branch(method, &known, operation)
                        .or_else(|| routed.get(&key).cloned()),
                    MachineOpcode::Select => Self::selection(&known, operation),
                    MachineOpcode::Return => returns.as_ref().map(|returns| {
                        InstructionSubstitution::ReturnFromBuffer(ReturnFromBuffer::new(
                            returns.pieces.clone(),
                        ))
                    }),
                    MachineOpcode::TailCall => {
                        Self::memory_call(facts, types, &known, operation, None)
                    }
                    _ => invoked
                        .get(&key)
                        .cloned()
                        .or_else(|| Self::memory_call(facts, types, &known, operation, None))
                        .or_else(|| Self::inlined(facts, types, image, model, operation))
                        .or_else(|| Self::inlined_flow(facts, types, model, operation, trace)),
                };
                // 并进来的体里这一轮定不下来的运行时元数据分支等：报给管线。
                if proposal.is_none()
                    && unsettled.is_some()
                    && attribute_ref(operation, "site").is_some()
                    && ((operation.opcode == MachineOpcode::ConditionalBranch
                        && Self::branch_tests_static_metadata(method, facts, types, operation))
                        || (operation.opcode == MachineOpcode::Call
                            && attribute_ref(operation, "managed-call").is_none()
                            && (is_indirect_call(operation)
                                || !types.is_known_callee(operation))))
                {
                    unsettled.as_deref_mut().unwrap().insert(at);
                    trace_msg(trace, || format!(
                            "未定 0x{:X}（第 {}/{}/{} 条）{} {}",
                            at,
                            (at >> 40) & 0xFF,
                            (at >> 48) & 0xFF,
                            (at >> 56) & 0xFF,
                            attribute_ref(operation, "mnemonic").unwrap_or_default(),
                            operation
                                .inputs
                                .iter()
                                .map(|input| facts.form_of(*input).to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    );
                }
                match proposals.get(&at) {
                    None => {
                        proposals.insert(at, proposal);
                    }
                    Some(Some(earlier)) => {
                        let conflict = match &proposal {
                            Some(current) => !substitutions_equal(earlier, current),
                            None => true,
                        };
                        if conflict {
                            proposals.insert(at, None);
                        }
                    }
                    Some(None) => {}
                }
            }
        }
        // ④ 帧格提升：等本轮结构性特化收敛、且没有待收回的未定并入体后才执行，
        // 否则尚未展开的读对帧模型不可见，会把活存储误判为「1 写 0 读」并抹除。
        let has_structural_proposal = proposals.values().any(|proposal| proposal.is_some());
        let has_unsettled = unsettled.as_ref().is_some_and(|items| !items.is_empty());
        let allow_frame_promotion = promote_everywhere()
            || seeds.len() > established.len()
            || interesting
            || returns.is_some()
            || !invoked.is_empty();
        if !promote_disabled() && allow_frame_promotion && !has_structural_proposal && !has_unsettled {
            let cells = FrameCellPromotion::plan(
                facts,
                &types.frame(),
                address_of,
                cell_register,
                trace,
                kept_in_memory,
            );
            if cells.keys().all(|at| {
                !proposals.contains_key(at)
                    || proposals.get(at).is_some_and(|other| other.is_none())
            }) {
                for (at, promoted) in cells {
                    proposals.insert(at, Some(InstructionSubstitution::PromotedAccess(promoted)));
                }
            }
        }

        let mut plan: IndexMap<u64, InstructionSubstitution> = IndexMap::default();
        for (at, proposal) in &proposals {
            if let Some(proposal) = proposal {
                plan.insert(*at, proposal.clone());
                trace_msg(trace, || format!("0x{:X} → {}", at, describe_substitution(proposal)),
                );
            }
        }

        if let Some(returns) = &returns
            && plan
                .values()
                .any(|item| matches!(item, InstructionSubstitution::ReturnFromBuffer(_)))
        {
            plan.insert(
                returns.entry,
                InstructionSubstitution::PrivateReturnBuffer(PrivateReturnBuffer::new(
                    returns.register,
                )),
            );
            trace_msg(trace, || format!(
                    "0x{:X} → 返回缓冲 x{} 换成私有帧槽",
                    returns.entry, returns.register
                ),
            );
        } else {
            let to_remove: Vec<u64> = plan
                .iter()
                .filter(|(_, item)| matches!(item, InstructionSubstitution::ReturnFromBuffer(_)))
                .map(|(at, _)| *at)
                .collect();
            for at in to_remove {
                plan.shift_remove(&at);
            }
        }

        spec_mark!("decide");
        plan
    }

    fn lookup_route(
        method: &SsaMethod,
        facts: &OriginFacts,
        types: &OriginTypes,
        dominance: &SsaDominance,
        joined: SsaValueId,
        trace: Option<&dyn Fn(&str)>,
    ) -> Option<Vec<(SsaOperation, bool)>> {
        const MAXIMUM_REGION: usize = 64;
        let refuse = |reason: &str| -> Option<Vec<(SsaOperation, bool)>> {
            trace_msg(trace, || format!("接口查找（汇合 {}）不改道：{}", joined, reason),
            );
            None
        };

        let (merge, _) = facts.definition_of(joined)?;
        if merge.opcode != MachineOpcode::Phi {
            return None;
        }
        let exit = facts.block_of(merge)?;
        let entry = dominance.immediate_dominator(exit)?;
        let entry_block = method.blocks.get(&entry)?;
        let exit_block = method.blocks.get(&exit)?;

        fn normal(block: &khymics_core::ir::SsaBlock) -> Vec<BlockId> {
            let mut result: Vec<BlockId> = Vec::new();
            for edge in block.edges.iter() {
                if edge.kind != ControlFlowEdgeKind::Exception
                    && let Some(target) = edge.target
                    && !result.contains(&target)
                {
                    result.push(target);
                }
            }
            result
        }

        // 段：从入口的后继出发、不过汇合块能到的块。
        let mut region: IndexSet<BlockId> = IndexSet::default();
        let mut pending: Vec<BlockId> = normal(entry_block);
        while let Some(current) = pending.pop() {
            if current == exit || !region.insert(current) {
                continue;
            }
            if current == entry
                || region.len() > MAXIMUM_REGION
                || !method.blocks.contains_key(&current)
                || normal(&method.blocks[&current]).is_empty()
            {
                return refuse("不是单入单出（绕回入口、太大或有别的出口）");
            }
            for next in normal(&method.blocks[&current]) {
                pending.push(next);
            }
        }

        let mut lookup: Option<SsaOperation> = None;
        let mut lookup_block = BlockId(0);
        let mut defined: IndexSet<SsaValueId> = IndexSet::default();
        for id in region.clone() {
            let body = &method.blocks[&id];
            if !dominance.dominates(entry, id)
                || body
                    .predecessors
                    .iter()
                    .any(|predecessor| *predecessor != entry && !region.contains(predecessor))
            {
                return refuse("有旁路进来");
            }
            for operation in body.operations.iter() {
                match operation.opcode {
                    MachineOpcode::Nop
                    | MachineOpcode::Copy
                    | MachineOpcode::Add
                    | MachineOpcode::Subtract
                    | MachineOpcode::Multiply
                    | MachineOpcode::And
                    | MachineOpcode::Or
                    | MachineOpcode::Xor
                    | MachineOpcode::ShiftLeft
                    | MachineOpcode::LogicalShiftRight
                    | MachineOpcode::ArithmeticShiftRight
                    | MachineOpcode::SignExtend
                    | MachineOpcode::ZeroExtend
                    | MachineOpcode::Truncate
                    | MachineOpcode::BitCast
                    | MachineOpcode::Piece
                    | MachineOpcode::Subpiece
                    | MachineOpcode::Compare
                    | MachineOpcode::Select
                    | MachineOpcode::Address
                    | MachineOpcode::Branch
                    | MachineOpcode::ConditionalBranch
                    | MachineOpcode::Phi => {}
                    MachineOpcode::Load => {
                        let allowed = facts
                            .site_of_operation(operation)
                            .is_some_and(|site| types.reads_runtime_structure(&site));
                        if !allowed {
                            return refuse(&format!(
                                "段里有别的事（{:?}/{}）",
                                operation.opcode,
                                attribute(operation, "mnemonic").unwrap_or_default()
                            ));
                        }
                    }
                    MachineOpcode::Call
                        if lookup.is_none() && types.is_dispatch_lookup(operation) =>
                    {
                        lookup = Some(operation.clone());
                        lookup_block = id;
                    }
                    _ => {
                        return refuse(&format!(
                            "段里有别的事（{:?}/{}）",
                            operation.opcode,
                            attribute(operation, "mnemonic").unwrap_or_default()
                        ));
                    }
                }
                defined.extend(operation.outputs.iter().copied());
                defined.extend(operation.kills.iter().copied());
            }
        }

        let Some(lookup) = lookup else {
            return refuse("段里没有查询 helper");
        };

        for (id, body) in method.blocks.iter() {
            if region.contains(id) {
                continue;
            }
            for operation in body.operations.iter() {
                let uses_defined = if operation.opcode == MachineOpcode::Phi {
                    *id != exit
                        && operation
                            .phi_inputs
                            .iter()
                            .any(|input| defined.contains(&input.value))
                } else {
                    operation.inputs.iter().any(|input| defined.contains(input))
                };
                if uses_defined {
                    return refuse("段里算的值在外面还有人用");
                }
            }
        }

        // 入口 → helper 所在的块 → 汇合块：路上的条件分支按这条路定。
        fn path(
            method: &SsaMethod,
            region: &IndexSet<BlockId>,
            from: BlockId,
            to: BlockId,
        ) -> Option<Vec<BlockId>> {
            let mut previous: IndexMap<BlockId, BlockId> = IndexMap::default();
            let mut queue: VecDeque<BlockId> = VecDeque::new();
            queue.push_back(from);
            while let Some(current) = queue.pop_front() {
                if current == to && current != from {
                    let mut path = vec![to];
                    while *path.last().unwrap() != from {
                        path.push(previous[path.last().unwrap()]);
                    }
                    path.reverse();
                    return Some(path);
                }
                for next in normal(&method.blocks[&current]) {
                    if next != from
                        && (next == to || region.contains(&next))
                        && !previous.contains_key(&next)
                    {
                        previous.insert(next, current);
                        queue.push_back(next);
                    }
                }
            }
            None
        }

        let (Some(inward), Some(outward)) = (
            path(method, &region, entry, lookup_block),
            path(method, &region, lookup_block, exit),
        ) else {
            return refuse("找不到只经过查询 helper 的路");
        };

        let mut forced: Vec<(SsaOperation, bool)> = Vec::new();
        for route in [&inward, &outward] {
            for index in 0..route.len().saturating_sub(1) {
                let body = &method.blocks[&route[index]];
                let successors = normal(body);
                if successors.len() == 1 {
                    continue;
                }
                let branch = body.operations.iter().rev().find(|operation| {
                    !matches!(operation.opcode, MachineOpcode::Nop | MachineOpcode::Phi)
                });
                let taken: Vec<Option<BlockId>> = body
                    .edges
                    .iter()
                    .filter(|edge| edge.kind == ControlFlowEdgeKind::True)
                    .map(|edge| edge.target)
                    .collect();
                let fallthrough: Vec<Option<BlockId>> = body
                    .edges
                    .iter()
                    .filter(|edge| edge.kind == ControlFlowEdgeKind::False)
                    .map(|edge| edge.target)
                    .collect();
                let (Some(branch), [Some(when_true)], [Some(when_false)]) =
                    (branch, taken.as_slice(), fallthrough.as_slice())
                else {
                    return refuse("路上有定不了去向的分叉");
                };
                if branch.opcode != MachineOpcode::ConditionalBranch
                    || when_true == when_false
                    || (route[index + 1] != *when_true && route[index + 1] != *when_false)
                {
                    return refuse("路上有定不了去向的分叉");
                }
                forced.push((branch.clone(), route[index + 1] == *when_true));
            }
        }

        // 汇合块的 φ：helper 那一路交进来的值要能代表各路。
        let arriving = outward[outward.len() - 2];
        for operation in exit_block.operations.iter() {
            if operation.opcode != MachineOpcode::Phi || operation.outputs.len() != 1 {
                continue;
            }
            let arms: Vec<_> = operation
                .phi_inputs
                .iter()
                .filter(|input| region.contains(&input.predecessor))
                .collect();
            if arms.is_empty() || arms.iter().all(|arm| arm.value == arms[0].value) {
                continue;
            }
            if operation.outputs[0] == joined
                || types
                    .type_of(OriginRoot {
                        kind: OriginRootKind::Phi,
                        value: operation.outputs[0],
                    })
                    .runtime
                    == Some(RuntimeKind::InvokeData)
            {
                continue;
            }
            let handed: Vec<SsaValueId> = arms
                .iter()
                .filter(|arm| arm.predecessor == arriving)
                .map(|arm| arm.value)
                .collect();
            let clobbered = handed.len() == 1
                && (lookup.kills.contains(&handed[0])
                    || lookup
                        .outputs
                        .iter()
                        .skip(1)
                        .any(|output| output == &handed[0])
                    || facts
                        .form_of(handed[0])
                        .try_single_root()
                        .is_some_and(|(root, _)| root.kind == OriginRootKind::Undefined));
            if handed.len() != 1 || !clobbered {
                return refuse("汇合处还有别的值随路而变");
            }
        }

        Some(forced)
    }

    fn inlined(
        _facts: &OriginFacts,
        _types: &OriginTypes,
        image: &RuntimeClassImage,
        model: Option<&SpecializationModel>,
        call: &SsaOperation,
    ) -> Option<InstructionSubstitution> {
        let body_of = model.and_then(|model| model.native_body.as_ref())?;
        if attribute_ref(call, "mnemonic") != Some("bl")
            || attribute_ref(call, "managed-call").is_some()
        {
            return None;
        }
        let target = CallSlots::direct_target(call)?;
        if attribute_ref(call, "site").is_none()
            && !Self::passes_known_field(_facts, _types, image, model.unwrap(), call)
        {
            return None;
        }
        let body = body_of(target)?;
        Some(InstructionSubstitution::InlinedBody(InlinedBody::new(
            target,
            Some(body),
        )))
    }

    fn inlined_flow(
        facts: &OriginFacts,
        types: &OriginTypes,
        model: Option<&SpecializationModel>,
        call: &SsaOperation,
        trace: Option<&dyn Fn(&str)>,
    ) -> Option<InstructionSubstitution> {
        let flow_of = model.and_then(|model| model.native_flow.as_ref())?;
        if attribute_ref(call, "mnemonic") != Some("bl")
            || attribute_ref(call, "managed-call").is_some()
        {
            return None;
        }
        let target = CallSlots::direct_target(call)?;
        let registers = CallSlots::registers(call)?;

        if trace.is_some() && attribute_ref(call, "site").is_some() {
            let mut parts: Vec<String> = Vec::new();
            for index in 0..registers.len().min(call.inputs.len()) {
                if register_in(&registers[index], '0', '3') {
                    let through = types.through(&facts.form_of(call.inputs[index]));
                    let rooted = facts.classify(&through);
                    let suffix = if rooted.kind == AddressKind::Rooted {
                        format!(" → {}+{}", types.type_of(rooted.base), rooted.offset)
                    } else {
                        " → 无根".to_string()
                    };
                    parts.push(format!("{}={}{}", registers[index], through, suffix));
                }
            }
            trace_msg(trace, || format!("岛内调用 0x{:X}：{}", target, parts.join("；")),
            );
        }

        for index in 0..registers.len().min(call.inputs.len()) {
            if register_in(&registers[index], '0', '7') {
                let address = facts.classify(&types.through(&facts.form_of(call.inputs[index])));
                if address.kind == AddressKind::Rooted
                    && matches!(
                        types.type_of(address.base).runtime,
                        Some(RuntimeKind::Klass | RuntimeKind::Method | RuntimeKind::FieldTable)
                    )
                {
                    return flow_of(target)
                        .map(|flow| InstructionSubstitution::InlinedFlow(crate::analysis::specialization::runtime_specializer::InlinedFlowSub::new(target, flow)));
                }
            }
        }
        None
    }

    fn passes_known_field(
        facts: &OriginFacts,
        types: &OriginTypes,
        image: &RuntimeClassImage,
        model: &SpecializationModel,
        call: &SsaOperation,
    ) -> bool {
        let Some((field_size, _offset_member)) = image.field_info() else {
            return false;
        };
        let Some(offset_of) = &model.field_offset else {
            return false;
        };
        let Some(registers) = CallSlots::registers(call) else {
            return false;
        };
        for index in 0..registers.len().min(call.inputs.len()) {
            if !register_in(&registers[index], '0', '7') {
                continue;
            }
            let address = facts.classify(&types.through(&facts.form_of(call.inputs[index])));
            if address.kind == AddressKind::Rooted
                && address.offset >= 0
                && address.offset % field_size == 0
            {
                let owner = types.type_of(address.base);
                if owner.runtime == Some(RuntimeKind::FieldTable)
                    && let Some(declaring) = &owner.subject
                    && offset_of(declaring, (address.offset / field_size) as i32).is_some()
                {
                    return true;
                }
            }
        }
        false
    }

    fn decides(method: &SsaMethod, seeds: &IndexMap<SsaValueId, KnownBits>) -> bool {
        let mut reached = false;
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            reached = if operation.opcode == MachineOpcode::Phi {
                operation
                    .phi_inputs
                    .iter()
                    .any(|input| seeds.contains_key(&input.value))
            } else {
                (matches!(
                    operation.opcode,
                    MachineOpcode::ConditionalBranch | MachineOpcode::Select
                ) || operation.outputs.iter().any(|output| {
                    method
                        .values
                        .get(output)
                        .is_some_and(|described| described.variable.as_ref() == "nzcv")
                })) && operation
                    .inputs
                    .iter()
                    .any(|input| seeds.contains_key(input))
            };
            if reached {
                break;
            }
        }
        if !reached {
            return false;
        }
        let Some(known) = KnownBitsAnalysis::run(method, seeds, None) else {
            return false;
        };
        for block_id in &known.order {
            let Some(block) = method.blocks.get(block_id) else {
                continue;
            };
            for operation in block.operations.iter() {
                if (operation.opcode == MachineOpcode::ConditionalBranch
                    && Self::branch(method, &known, operation).is_some())
                    || (operation.opcode == MachineOpcode::Select
                        && Self::selection(&known, operation).is_some())
                {
                    return true;
                }
            }
        }
        false
    }

    fn branch_tests_static_metadata(
        method: &SsaMethod,
        facts: &OriginFacts,
        types: &OriginTypes,
        branch: &SsaOperation,
    ) -> bool {
        if branch.inputs.is_empty() {
            return true;
        }
        let mnemonic = attribute(branch, "mnemonic");
        if mnemonic
            .as_deref()
            .is_some_and(|name| matches!(name, "tbz" | "tbnz" | "cbz" | "cbnz"))
        {
            return Self::derived_from_static_metadata(method, facts, types, branch.inputs[0], 0);
        }
        if let Some((producer, _)) = facts.definition_of(branch.inputs[0])
            && matches!(
                producer.opcode,
                MachineOpcode::Compare | MachineOpcode::Subtract | MachineOpcode::And
            )
            && producer.inputs.len() >= 2
        {
            let mut saw_static = false;
            for input in producer.inputs.iter() {
                if facts.form_of(*input).is_constant() {
                    continue;
                }
                if !Self::derived_from_static_metadata(method, facts, types, *input, 0) {
                    return false;
                }
                saw_static = true;
            }
            return saw_static;
        }
        true
    }

    fn derived_from_static_metadata(
        method: &SsaMethod,
        facts: &OriginFacts,
        types: &OriginTypes,
        value: SsaValueId,
        depth: i32,
    ) -> bool {
        if depth >= 5 {
            return false;
        }
        let form = types.through(&facts.form_of(value));
        if form.is_constant() {
            return false;
        }
        if let Some((root, _)) = form.try_single_root() {
            if is_static_metadata_runtime(types.type_of(root).runtime) {
                return true;
            }
            if root.kind == OriginRootKind::Memory
                && let Some(site) = facts.load_of(root.value)
            {
                let address = types.through(&site.address);
                if facts.classify(&address).kind == AddressKind::Rooted {
                    let rooted = facts.classify(&address);
                    return is_static_metadata_runtime(types.type_of(rooted.base).runtime)
                        || Self::derived_from_static_metadata(
                            method,
                            facts,
                            types,
                            rooted.base.value,
                            depth + 1,
                        );
                }
                for (term, _) in address.terms() {
                    if term.kind != OriginRootKind::EntryStack
                        && (is_static_metadata_runtime(types.type_of(*term).runtime)
                            || Self::derived_from_static_metadata(
                                method,
                                facts,
                                types,
                                term.value,
                                depth + 1,
                            ))
                    {
                        return true;
                    }
                }
                return false;
            }
            if matches!(
                root.kind,
                OriginRootKind::SignExtended | OriginRootKind::ZeroExtended
            ) {
                return Self::derived_from_static_metadata(
                    method,
                    facts,
                    types,
                    root.value,
                    depth + 1,
                );
            }
        }
        if let Some((operation, _)) = facts.definition_of(value) {
            return match operation.opcode {
                MachineOpcode::Copy
                | MachineOpcode::Truncate
                | MachineOpcode::ZeroExtend
                | MachineOpcode::SignExtend
                | MachineOpcode::BitCast
                    if operation.inputs.len() >= 1 =>
                {
                    Self::derived_from_static_metadata(
                        method,
                        facts,
                        types,
                        operation.inputs[0],
                        depth + 1,
                    )
                }
                MachineOpcode::And
                | MachineOpcode::Or
                | MachineOpcode::Xor
                | MachineOpcode::ShiftLeft
                | MachineOpcode::LogicalShiftRight
                | MachineOpcode::ArithmeticShiftRight
                | MachineOpcode::Add
                | MachineOpcode::Subtract => operation.inputs.iter().any(|input| {
                    Self::derived_from_static_metadata(method, facts, types, *input, depth + 1)
                }),
                MachineOpcode::Phi => operation.phi_inputs.iter().any(|input| {
                    input.value != value
                        && Self::derived_from_static_metadata(
                            method,
                            facts,
                            types,
                            input.value,
                            depth + 1,
                        )
                }),
                _ => false,
            };
        }
        false
    }

    fn branch(
        method: &SsaMethod,
        known: &KnownBitsAnalysis,
        operation: &SsaOperation,
    ) -> Option<InstructionSubstitution> {
        let mnemonic = attribute_ref(operation, "mnemonic");
        match mnemonic {
            Some("tbz" | "tbnz")
                if operation.inputs.len() >= 2
                    && method
                        .values
                        .get(&operation.inputs[1])
                        .and_then(|bit_value| bit_value.constant)
                        .is_some_and(|bit| bit < 64) =>
            {
                let bit = method.values[&operation.inputs[1]].constant.unwrap();
                let tested = known.of(operation.inputs[0]);
                if ((tested.mask >> bit) & 1) == 0 {
                    return None;
                }
                let set = ((tested.value >> bit) & 1) != 0;
                Some(InstructionSubstitution::KnownCondition(
                    KnownCondition::new(if mnemonic.as_deref() == Some("tbnz") {
                        set
                    } else {
                        !set
                    }),
                ))
            }
            Some("cbz" | "cbnz") if operation.inputs.len() >= 1 => {
                let width = operand_width(operation)?;
                KnownBitsAnalysis::is_zero(known.of(operation.inputs[0]), width_mask(width)).map(
                    |zero| {
                        InstructionSubstitution::KnownCondition(KnownCondition::new(
                            if mnemonic.as_deref() == Some("cbz") {
                                zero
                            } else {
                                !zero
                            },
                        ))
                    },
                )
            }
            Some(name) if name == "b" || name.starts_with("b.") && operation.inputs.len() >= 1 => {
                let condition = attribute_ref(operation, "condition")?;
                known
                    .flags_of(operation.inputs[0])
                    .evaluate(condition)
                    .map(|holds| {
                        InstructionSubstitution::KnownCondition(KnownCondition::new(holds))
                    })
            }
            _ => None,
        }
    }

    fn selection(
        known: &KnownBitsAnalysis,
        operation: &SsaOperation,
    ) -> Option<InstructionSubstitution> {
        let mnemonic = attribute_ref(operation, "mnemonic")?;
        if !matches!(
            mnemonic,
            "csel" | "csinc" | "csinv" | "csneg" | "cset" | "csetm" | "cinc" | "cinv" | "cneg"
        ) || operation.inputs.is_empty()
        {
            return None;
        }
        let condition = attribute_ref(operation, "condition")?;
        known
            .flags_of(operation.inputs[0])
            .evaluate(condition)
            .map(|holds| InstructionSubstitution::KnownCondition(KnownCondition::new(holds)))
    }

    fn memory_call(
        facts: &OriginFacts,
        types: &OriginTypes,
        known: &KnownBitsAnalysis,
        call: &SsaOperation,
        returns: Option<&ReturnBufferPlan>,
    ) -> Option<InstructionSubstitution> {
        let mnemonic = attribute_ref(call, "mnemonic")?;
        if !matches!(mnemonic, "bl" | "b") {
            return None;
        }
        let memory = types.memory_call(call)?;
        let is_tail = mnemonic == "b";
        let return_pieces: Option<Vec<RegisterPiece>> = if is_tail {
            returns.map(|returns| returns.pieces.clone())
        } else {
            None
        };

        // 字节数：线性形本身是常数，或者已知位分析定出了整颗值。
        let size: i64 = if let Some(constant) = memory.size {
            constant
        } else if let Some(slots) = CallSlots::registers(call)
            && let Some(count) = slots.iter().position(|slot| slot.as_ref() == "x2")
            && count < call.inputs.len()
            && known.of(call.inputs[count]).mask == u64::MAX
            && known.of(call.inputs[count]).value <= i32::MAX as u64
        {
            known.of(call.inputs[count]).value as i64
        } else {
            return None;
        };

        if size == 0 {
            return Some(InstructionSubstitution::ResultIsArgument(
                ResultIsArgument::new(0, 0),
            ));
        }
        if size > i32::MAX as i64
            || !InstructionSubstitutions::can_expand_block(size as i32, memory.fills)
        {
            return None;
        }
        if !memory.fills {
            return Some(InstructionSubstitution::BlockCopy(BlockCopy::new(
                size as i32,
                return_pieces,
            )));
        }
        let source_form = facts.form_of(call.inputs[memory.source as usize]);
        if source_form.is_constant() && source_form.constant() == 0 {
            Some(InstructionSubstitution::BlockClear(BlockClear::new(
                size as i32,
                return_pieces,
            )))
        } else {
            None
        }
    }
}

type InlinedFlowSub = khymics_frontend::disasm::instruction_substitution::InlinedFlow;

fn register_in(register: &str, low: char, high: char) -> bool {
    let bytes = register.as_bytes();
    bytes.len() == 2 && bytes[0] == b'x' && (low as u8..=high as u8).contains(&bytes[1])
}

fn is_static_metadata_runtime(kind: Option<RuntimeKind>) -> bool {
    matches!(
        kind,
        Some(
            RuntimeKind::Klass
                | RuntimeKind::Method
                | RuntimeKind::FieldTable
                | RuntimeKind::Field
                | RuntimeKind::ClassRgctx
                | RuntimeKind::MethodRgctx
        )
    )
}

fn is_indirect_call(operation: &SsaOperation) -> bool {
    attribute_ref(operation, "indirect")
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
        || attribute_ref(operation, "mnemonic")
            .is_some_and(|mnemonic| mnemonic.eq_ignore_ascii_case("blr"))
}

fn can_substitute_load(
    method: &SsaMethod,
    operation: &SsaOperation,
    mnemonic: Option<&str>,
    values: &[SsaValueId],
) -> bool {
    let arch = khymics_frontend::disasm::call_abi::current_architecture();
    match arch {
        khymics_core::model::TargetArchitecture::Arm64 => {
            let Some(mnemonic) = mnemonic else {
                return false;
            };
            (mnemonic == "ldr"
                || mnemonic == "ldur"
                || mnemonic == "ldp"
                || mnemonic == "ldrb"
                || mnemonic == "ldurb"
                || mnemonic == "ldrh"
                || mnemonic == "ldurh"
                || mnemonic == "ldrsb"
                || mnemonic == "ldursb"
                || mnemonic == "ldrsh"
                || mnemonic == "ldursh"
                || mnemonic == "ldrsw"
                || mnemonic == "ldursw")
                && values.len() == if mnemonic == "ldp" { 2 } else { 1 }
                && values.iter().all(|value| {
                    method.values.get(value).is_some_and(|described| {
                        matches!(described.width, 32 | 64)
                            && described.variable.len() >= 2
                            && matches!(described.variable.as_bytes()[0], b'x' | b'w' | b'X' | b'W')
                            && described.variable.as_bytes()[1].is_ascii_digit()
                    })
                })
        }
        khymics_core::model::TargetArchitecture::X64 => {
            let Some(mnemonic) = mnemonic else {
                return false;
            };
            matches!(mnemonic, "mov" | "movzx" | "movsx" | "movsxd")
                && values.len() == 1
                && method.values.get(&values[0]).is_some_and(|described| {
                    matches!(described.width, 32 | 64)
                        && {
                            let lower = described.variable.to_ascii_lowercase();
                            !lower.starts_with("xmm")
                                && !lower.starts_with("ymm")
                                && !lower.starts_with("zmm")
                        }
                })
        }
        khymics_core::model::TargetArchitecture::Arm32 => {
            let Some(mnemonic) = mnemonic else {
                return false;
            };
            matches!(mnemonic, "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh")
                && values.len() == 1
                && method.values.get(&values[0]).is_some_and(|described| {
                    described.width == 32
                        && described.variable.len() >= 2
                        && matches!(described.variable.as_bytes()[0], b'r' | b'R')
                        && described.variable.as_bytes()[1].is_ascii_digit()
                })
        }
        _ => false,
    }
}

/// 访存宽度里的已知位按读指令的扩展方式铺到寄存器宽度。
fn extended(raw: KnownBits, bits: i32, signed: bool, register_mask: u64) -> KnownBits {
    let load_mask = width_mask(bits);
    let mut value = raw.value & load_mask;
    let mut mask = raw.mask & load_mask;
    if bits < 64 {
        if !signed {
            mask |= !load_mask;
        } else if ((mask >> (bits - 1)) & 1) != 0 {
            mask |= !load_mask;
            if ((value >> (bits - 1)) & 1) != 0 {
                value |= !load_mask;
            }
        }
    }
    mask &= register_mask;
    KnownBits {
        value: value & mask,
        mask,
        non_zero: false,
    }
}

pub fn width_mask(width: i32) -> u64 {
    if width <= 0 || width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

pub fn attribute(operation: &SsaOperation, name: &str) -> Option<String> {
    attribute_ref(operation, name).map(str::to_string)
}

/// 借用版属性读取（逐访存点调用时不分配）。
pub(crate) fn attribute_ref<'a>(operation: &'a SsaOperation, name: &str) -> Option<&'a str> {
    operation
        .attributes
        .as_ref()
        .and_then(|attributes| attributes.get(name).map(|value| value.as_ref()))
}

/// 指令第一个操作数的寄存器宽度（w → 32，x / sp → 64）。
pub fn operand_width(operation: &SsaOperation) -> Option<i32> {
    let text = attribute_ref(operation, "operand-text")?;
    let text = text.trim_start();
    if text.is_empty() {
        return None;
    }
    let end = text.find(',').unwrap_or(text.len());
    let first = text[..end].trim();
    if first.eq_ignore_ascii_case("sp") || first.eq_ignore_ascii_case("xzr") {
        return Some(64);
    }
    if first.eq_ignore_ascii_case("wsp") || first.eq_ignore_ascii_case("wzr") {
        return Some(32);
    }
    let bytes = first.as_bytes();
    if bytes.len() < 2 || !bytes[1..].iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    match bytes[0].to_ascii_lowercase() {
        b'w' => Some(32),
        b'x' => Some(64),
        _ => None,
    }
}

fn substitutions_equal(left: &InstructionSubstitution, right: &InstructionSubstitution) -> bool {
    use InstructionSubstitution::*;
    match (left, right) {
        (LoadedConstant(a), LoadedConstant(b)) => {
            a.values.len() == b.values.len()
                && a.values
                    .iter()
                    .zip(&b.values)
                    .all(|(x, y)| x.operand == y.operand && x.value == y.value)
        }
        (KnownCondition(a), KnownCondition(b)) => a.holds == b.holds,
        (BlockCopy(a), BlockCopy(b)) => {
            a.size == b.size
                && register_pieces_equal(a.return_pieces.as_ref(), b.return_pieces.as_ref())
        }
        (BlockClear(a), BlockClear(b)) => {
            a.size == b.size
                && register_pieces_equal(a.return_pieces.as_ref(), b.return_pieces.as_ref())
        }
        (ResultIsArgument(a), ResultIsArgument(b)) => {
            a.register == b.register && a.displacement == b.displacement
        }
        (InlinedBody(a), InlinedBody(b)) => a.target == b.target && a.body == b.body,
        (PrivateReturnBuffer(a), PrivateReturnBuffer(b)) => a.register == b.register,
        (InlinedFlow(a), InlinedFlow(b)) => {
            a.target == b.target && a.flow.entry == b.flow.entry && a.flow.body == b.flow.body
        }
        (Declined(a), Declined(b)) => a.target == b.target,
        (ReturnFromBuffer(a), ReturnFromBuffer(b)) => {
            register_pieces_equal(Some(&a.pieces), Some(&b.pieces))
        }
        (InvokedCall(a), InvokedCall(b)) => {
            a.token == b.token
                && a.has_this == b.has_this
                && a.method_register == b.method_register
                && a.structure_return == b.structure_return
                && a.arguments.len() == b.arguments.len()
                && a.arguments.iter().zip(&b.arguments).all(|(x, y)| {
                    x.cell == y.cell
                        && x.indirect == y.indirect
                        && x.offset == y.offset
                        && x.bytes == y.bytes
                        && x.vector == y.vector
                        && x.register == y.register
                })
                && a.results.len() == b.results.len()
                && a.results.iter().zip(&b.results).all(|(x, y)| {
                    x.vector == y.vector
                        && x.register == y.register
                        && x.offset == y.offset
                        && x.bytes == y.bytes
                })
        }
        (CalledMethod(a), CalledMethod(b)) => {
            a.token == b.token && a.passed_registers == b.passed_registers
        }
        (PromotedAccess(a), PromotedAccess(b)) => a.registers == b.registers,
        _ => false,
    }
}

fn register_pieces_equal(
    left: Option<&Vec<RegisterPiece>>,
    right: Option<&Vec<RegisterPiece>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.len() == b.len()
                && a.iter().zip(b).all(|(x, y)| {
                    x.register == y.register && x.offset == y.offset && x.bytes == y.bytes
                })
        }
        _ => false,
    }
}

fn describe_substitution(substitution: &InstructionSubstitution) -> String {
    use InstructionSubstitution::*;
    match substitution {
        LoadedConstant(value) => format!(
            "LoadedConstant({})",
            value
                .values
                .iter()
                .map(|item| format!("{}:0x{:X}", item.operand, item.value))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        KnownCondition(value) => format!("KnownCondition({})", value.holds),
        BlockCopy(value) => format!("BlockCopy({})", value.size),
        BlockClear(value) => format!("BlockClear({})", value.size),
        ResultIsArgument(value) => {
            format!(
                "ResultIsArgument(x{}+{})",
                value.register, value.displacement
            )
        }
        InlinedBody(value) => format!("InlinedBody(0x{:X})", value.target),
        PrivateReturnBuffer(value) => format!("PrivateReturnBuffer(x{})", value.register),
        InlinedFlow(value) => format!("InlinedFlow(0x{:X})", value.target),
        Declined(value) => format!("Declined(0x{:X})", value.target),
        ReturnFromBuffer(_) => "ReturnFromBuffer".to_string(),
        InvokedCall(value) => format!("InvokedCall({})", value.token),
        CalledMethod(value) => format!("CalledMethod({})", value.token),
        PromotedAccess(value) => format!("PromotedAccess({:?})", value.registers),
    }
}

/// NZCV 四个标志各自已知与否。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownFlags {
    pub n: Option<bool>,
    pub z: Option<bool>,
    pub c: Option<bool>,
    pub v: Option<bool>,
}

impl KnownFlags {
    pub fn none() -> Self {
        Self::default()
    }

    /// 条件码在这组标志下成立与否（ARM ARM C1.2.4）。
    pub fn evaluate(&self, condition: &str) -> Option<bool> {
        fn not(value: Option<bool>) -> Option<bool> {
            value.map(|known| !known)
        }
        fn same(left: Option<bool>, right: Option<bool>) -> Option<bool> {
            match (left, right) {
                (Some(a), Some(b)) => Some(a == b),
                _ => None,
            }
        }
        fn and(left: Option<bool>, right: Option<bool>) -> Option<bool> {
            if left == Some(false) || right == Some(false) {
                Some(false)
            } else if left == Some(true) && right == Some(true) {
                Some(true)
            } else {
                None
            }
        }
        fn or(left: Option<bool>, right: Option<bool>) -> Option<bool> {
            if left == Some(true) || right == Some(true) {
                Some(true)
            } else if left == Some(false) && right == Some(false) {
                Some(false)
            } else {
                None
            }
        }
        match condition {
            "eq" => self.z,
            "ne" => not(self.z),
            "cs" | "hs" => self.c,
            "cc" | "lo" => not(self.c),
            "mi" => self.n,
            "pl" => not(self.n),
            "vs" => self.v,
            "vc" => not(self.v),
            "hi" => and(self.c, not(self.z)),
            "ls" => or(not(self.c), self.z),
            "ge" => same(self.n, self.v),
            "lt" => not(same(self.n, self.v)),
            "gt" => and(not(self.z), same(self.n, self.v)),
            "le" => or(self.z, not(same(self.n, self.v))),
            "al" => Some(true),
            _ => None,
        }
    }
}

/// 已知位的前向数据流：每颗 SSA 值哪些位已知、是多少；NZCV 按指令定义算。
pub struct KnownBitsAnalysis<'a> {
    method: &'a SsaMethod,
    seeds: &'a IndexMap<SsaValueId, KnownBits>,
    reloads: Option<&'a IndexMap<SsaValueId, (SsaValueId, OriginRootKind)>>,
    bits: IndexMap<SsaValueId, KnownBits>,
    flags: IndexMap<SsaValueId, KnownFlags>,
    defined: IndexSet<SsaValueId>,
    changed: bool,
    /// 可达块，逆后序。
    pub order: Vec<BlockId>,
}

impl<'a> KnownBitsAnalysis<'a> {
    const MAXIMUM_PASSES: usize = 16;

    pub fn run(
        method: &'a SsaMethod,
        seeds: &'a IndexMap<SsaValueId, KnownBits>,
        reloads: Option<&'a IndexMap<SsaValueId, (SsaValueId, OriginRootKind)>>,
    ) -> Option<Self> {
        let mut analysis = Self {
            method,
            seeds,
            reloads,
            bits: IndexMap::default(),
            flags: IndexMap::default(),
            defined: IndexSet::default(),
            changed: false,
            order: Self::reverse_post_order(method),
        };
        for block_id in &analysis.order {
            if let Some(block) = method.blocks.get(block_id) {
                for operation in block.operations.iter() {
                    for output in operation.outputs.iter() {
                        analysis.defined.insert(*output);
                    }
                }
            }
        }
        for _pass in 0..Self::MAXIMUM_PASSES {
            analysis.changed = false;
            for index in 0..analysis.order.len() {
                let block_id = analysis.order[index];
                let Some(block) = method.blocks.get(&block_id) else {
                    continue;
                };
                for operation in block.operations.iter() {
                    analysis.visit(operation);
                }
            }
            if !analysis.changed {
                return Some(analysis);
            }
        }
        None
    }

    pub fn of(&self, value: SsaValueId) -> KnownBits {
        let Some(described) = self.method.values.get(&value) else {
            return KnownBits::default();
        };
        let mask = width_mask(described.width);
        if let Some(constant) = described.constant {
            return KnownBits::new(constant & mask, mask);
        }
        self.bits.get(&value).copied().unwrap_or_default()
    }

    pub fn flags_of(&self, value: SsaValueId) -> KnownFlags {
        self.flags.get(&value).copied().unwrap_or_default()
    }

    /// 这颗值（取 `width_mask` 宽）是不是 0。
    pub fn is_zero(value: KnownBits, width_mask: u64) -> Option<bool> {
        if (value.value & value.mask & width_mask) != 0
            || (value.non_zero && width_mask == u64::MAX)
        {
            return Some(false);
        }
        if (value.mask & width_mask) == width_mask {
            Some(true)
        } else {
            None
        }
    }

    fn reverse_post_order(method: &SsaMethod) -> Vec<BlockId> {
        let mut order: Vec<BlockId> = Vec::new();
        let mut seen: IndexSet<BlockId> = IndexSet::default();
        let mut stack: Vec<(BlockId, usize)> = Vec::new();
        if method.blocks.contains_key(&method.entry_block) && seen.insert(method.entry_block) {
            stack.push((method.entry_block, 0));
        }
        while let Some((block, next)) = stack.pop() {
            let successors = &method.blocks[&block].successors;
            if next < successors.len() {
                stack.push((block, next + 1));
                let successor = successors[next];
                if method.blocks.contains_key(&successor) && seen.insert(successor) {
                    stack.push((successor, 0));
                }
            } else {
                order.push(block);
            }
        }
        order.reverse();
        order
    }

    fn visit(&mut self, operation: &SsaOperation) {
        if operation.outputs.is_empty() {
            return;
        }
        if operation.opcode == MachineOpcode::Phi {
            if let Some(met) = self.meet(operation) {
                let output = operation.outputs[0];
                self.set(output, met);
            }
            return;
        }
        let data = if operation.opcode == MachineOpcode::Load {
            None
        } else {
            self.data(operation)
        };
        for (index, output) in operation.outputs.iter().enumerate() {
            let output = *output;
            if operation.opcode == MachineOpcode::Load {
                let bits = match self.seeds.get(&output) {
                    Some(seed) => *seed,
                    None => self.reloaded(output),
                };
                self.set(output, bits);
            } else {
                let bits = if index == 0 {
                    data.unwrap_or_default()
                } else {
                    KnownBits::default()
                };
                self.set(output, bits);
            }
        }
        if let Some(flags_value) = self.flags_output(operation) {
            let flags = self.flags(operation);
            if self.flags.get(&flags_value) != Some(&flags) {
                self.flags.insert(flags_value, flags);
                self.changed = true;
            }
        }
    }

    /// 读回来的值的已知位：等于存进去的那颗值的。
    fn reloaded(&self, output: SsaValueId) -> KnownBits {
        let Some(reloads) = self.reloads else {
            return KnownBits::default();
        };
        let Some((source, kind)) = reloads.get(&output).copied() else {
            return KnownBits::default();
        };
        let width = self.width_of(output);
        let source_bits = self.of(source);
        let narrow = self.width_of(source);
        if narrow == u64::MAX
            || !matches!(
                kind,
                OriginRootKind::ZeroExtended | OriginRootKind::SignExtended
            )
        {
            return Self::resize(source_bits, narrow, width);
        }
        let low = KnownBits::new(
            source_bits.value & source_bits.mask & narrow,
            source_bits.mask & narrow,
        );
        if kind == OriginRootKind::ZeroExtended {
            return Self::resize(
                KnownBits {
                    value: low.value,
                    mask: low.mask | !narrow,
                    non_zero: false,
                },
                u64::MAX,
                width,
            );
        }
        let sign = (narrow >> 1) + 1;
        if (source_bits.mask & sign) == 0 {
            return Self::resize(low, u64::MAX, width);
        }
        let high = if (source_bits.value & sign) != 0 {
            !narrow
        } else {
            0
        };
        Self::resize(
            KnownBits {
                value: low.value | high,
                mask: low.mask | !narrow,
                non_zero: false,
            },
            u64::MAX,
            width,
        )
    }

    fn set(&mut self, value: SsaValueId, mut bits: KnownBits) {
        bits.value &= bits.mask;
        if self.bits.get(&value) != Some(&bits) {
            self.bits.insert(value, bits);
            self.changed = true;
        }
    }

    /// 汇合：各路都已知且相同的位。还没算到的路（回边）先不算。
    fn meet(&self, phi: &SsaOperation) -> Option<KnownBits> {
        let width = self.width_of(phi.outputs[0]);
        let mut met: Option<KnownBits> = None;
        for input in phi.phi_inputs.iter() {
            if !self.bits.contains_key(&input.value)
                && self.defined.contains(&input.value)
                && !self
                    .method
                    .values
                    .get(&input.value)
                    .is_some_and(|pending| pending.constant.is_some())
            {
                continue;
            }
            let bits = Self::resize(self.of(input.value), self.width_of(input.value), width);
            let Some(current) = met else {
                met = Some(bits);
                continue;
            };
            let mask = current.mask & bits.mask & !(current.value ^ bits.value);
            met = Some(KnownBits {
                value: current.value & mask,
                mask,
                non_zero: width == u64::MAX
                    && Self::is_zero(current, width) == Some(false)
                    && Self::is_zero(bits, width) == Some(false),
            });
        }
        met
    }

    fn width_of(&self, value: SsaValueId) -> u64 {
        width_mask(
            self.method
                .values
                .get(&value)
                .map(|described| described.width)
                .unwrap_or(64),
        )
    }

    /// 值换个宽度看：变窄是截断；变宽时高位不知道。
    fn resize(bits: KnownBits, from: u64, to: u64) -> KnownBits {
        let mask = bits.mask & from & to;
        KnownBits {
            value: bits.value & mask,
            mask,
            non_zero: bits.non_zero && from == u64::MAX && to == u64::MAX,
        }
    }

    fn modified(&self, operation: &SsaOperation) -> bool {
        RegisterOperandModifier::has_ssa(operation)
            || attribute(operation, "immediate-shift").as_deref() == Some("true")
    }

    /// 第一个输出的已知位（按指令的定义）。不在表里的指令不表态。
    fn data(&self, operation: &SsaOperation) -> Option<KnownBits> {
        let width = self.width_of(operation.outputs[0]);
        let bit_count = if width == u64::MAX {
            64
        } else {
            width.count_ones() as i32
        };
        let mnemonic = attribute(operation, "mnemonic");
        if matches!(
            operation.opcode,
            MachineOpcode::Copy | MachineOpcode::BitCast
        ) && operation.inputs.len() == 1
            && attribute(operation, "vector-splat").is_none()
            && self.width_of(operation.inputs[0]) == width
        {
            return Some(self.of(operation.inputs[0]));
        }
        match mnemonic.as_deref() {
            Some("and" | "ands" | "bic" | "bics" | "orr" | "orn" | "mvn" | "eor" | "eon")
                if matches!(
                    operation.opcode,
                    MachineOpcode::And | MachineOpcode::Or | MachineOpcode::Xor
                ) && operation.inputs.len() == 2
                    && !self.modified(operation) =>
            {
                let left = Self::resize(self.of(operation.inputs[0]), u64::MAX, width);
                let mut right = Self::resize(self.of(operation.inputs[1]), u64::MAX, width);
                if attribute(operation, "invert-rhs").as_deref() == Some("true") {
                    right = KnownBits::new(!right.value & right.mask, right.mask);
                }
                Some(match operation.opcode {
                    MachineOpcode::And => Self::and(left, right),
                    MachineOpcode::Or => Self::or(left, right),
                    _ => KnownBits::new(
                        (left.value ^ right.value) & left.mask & right.mask,
                        left.mask & right.mask,
                    ),
                })
            }
            Some(name @ ("lsl" | "lsr" | "asr"))
                if operation.inputs.len() == 2
                    && !self.modified(operation)
                    && self.of(operation.inputs[1]).mask == self.width_of(operation.inputs[1]) =>
            {
                let amount = self.of(operation.inputs[1]);
                if bit_count <= 0 {
                    return None;
                }
                let shift = (amount.value % bit_count as u64) as i32;
                let source = Self::resize(self.of(operation.inputs[0]), u64::MAX, width);
                Some(match name {
                    "lsl" => KnownBits::new(
                        (source.value << shift) & width,
                        ((source.mask << shift) | ((1u64 << shift) - 1)) & width,
                    ),
                    "lsr" => KnownBits::new(
                        source.value >> shift,
                        ((source.mask >> shift) | !(width >> shift)) & width,
                    ),
                    _ => {
                        let mut value = source.value >> shift;
                        let mut mask = (source.mask >> shift) & (width >> shift);
                        if ((source.mask >> (bit_count - 1)) & 1) != 0 {
                            mask |= !(width >> shift) & width;
                            if ((source.value >> (bit_count - 1)) & 1) != 0 {
                                value |= !(width >> shift) & width;
                            }
                        }
                        KnownBits::new(value & mask, mask)
                    }
                })
            }
            Some(name @ ("uxtb" | "uxth" | "uxtw" | "sxtb" | "sxth" | "sxtw"))
                if operation.inputs.len() == 1 =>
            {
                let from = match name.as_bytes()[name.len() - 1] {
                    b'b' => 8,
                    b'h' => 16,
                    _ => 32,
                };
                let low = width_mask(from);
                let source = self.of(operation.inputs[0]);
                let mut value = source.value & low;
                let mut mask = source.mask & low;
                if name.starts_with('u') {
                    mask |= !low;
                } else if ((mask >> (from - 1)) & 1) != 0 {
                    mask |= !low;
                    if ((value >> (from - 1)) & 1) != 0 {
                        value |= !low;
                    }
                }
                mask &= width;
                Some(KnownBits::new(value & mask, mask))
            }
            _ => None,
        }
    }

    fn and_bits(left: KnownBits, right: KnownBits) -> KnownBits {
        // 结果位为 0：任一边已知为 0；为 1：两边都已知为 1。
        let zeros = (left.mask & !left.value) | (right.mask & !right.value);
        let ones = left.mask & left.value & right.mask & right.value;
        KnownBits::new(ones, zeros | ones)
    }

    fn or_bits(left: KnownBits, right: KnownBits) -> KnownBits {
        let ones = (left.mask & left.value) | (right.mask & right.value);
        let zeros = left.mask & !left.value & right.mask & !right.value;
        KnownBits::new(ones, zeros | ones)
    }

    // C# 私有静态 `And`/`Or` 的 Rust 名（避开 `and` 关键字风格，内部调用点已改名）。
    fn and(left: KnownBits, right: KnownBits) -> KnownBits {
        Self::and_bits(left, right)
    }

    fn or(left: KnownBits, right: KnownBits) -> KnownBits {
        Self::or_bits(left, right)
    }

    fn flags_output(&self, operation: &SsaOperation) -> Option<SsaValueId> {
        operation.outputs.iter().copied().find(|output| {
            self.method
                .values
                .get(output)
                .is_some_and(|described| described.variable.as_ref() == "nzcv")
        })
    }

    /// 这条指令写出的 NZCV。算不出的标志为空。
    fn flags(&self, operation: &SsaOperation) -> KnownFlags {
        let mnemonic = attribute(operation, "mnemonic");
        let kind = match mnemonic.as_deref() {
            Some("cmp" | "subs" | "negs") => 's',
            Some("cmn" | "adds") => 'a',
            Some("tst" | "ands" | "bics") => 'n',
            _ => '\0',
        };
        if kind == '\0' || operation.inputs.len() != 2 || self.modified(operation) {
            return KnownFlags::none();
        }
        let Some(bit_count) = operand_width(operation) else {
            return KnownFlags::none();
        };
        let width = width_mask(bit_count);
        let left = Self::resize(self.of(operation.inputs[0]), u64::MAX, width);
        let mut right = Self::resize(self.of(operation.inputs[1]), u64::MAX, width);
        if attribute(operation, "invert-rhs").as_deref() == Some("true") {
            right = KnownBits::new(!right.value & right.mask, right.mask);
        }
        let sign = (bit_count - 1) as u32;
        if kind == 'n' {
            // 自己与自己（`tst x, x`）就是它自己。
            let result = if operation.inputs[0] == operation.inputs[1]
                && attribute(operation, "invert-rhs").as_deref() != Some("true")
            {
                left
            } else {
                Self::and(left, right)
            };
            return KnownFlags {
                n: Self::bit(result, sign),
                z: Self::is_zero(result, width),
                c: Some(false),
                v: Some(false),
            };
        }
        if left.mask == width && right.mask == width {
            let a = left.value;
            let b = right.value;
            let result = (if kind == 's' {
                a.wrapping_sub(b)
            } else {
                a.wrapping_add(b)
            }) & width;
            let negative = ((result >> sign) & 1) != 0;
            let a_negative = ((a >> sign) & 1) != 0;
            let b_negative = ((b >> sign) & 1) != 0;
            return if kind == 's' {
                KnownFlags {
                    n: Some(negative),
                    z: Some(result == 0),
                    c: Some(a >= b),
                    v: Some(a_negative != b_negative && negative != a_negative),
                }
            } else {
                KnownFlags {
                    n: Some(negative),
                    z: Some(result == 0),
                    c: Some(result < a),
                    v: Some(a_negative == b_negative && negative != a_negative),
                }
            };
        }
        if right.mask == width && right.value == 0 {
            return KnownFlags {
                n: Self::bit(left, sign),
                z: Self::is_zero(left, width),
                c: Some(kind == 's'),
                v: Some(false),
            };
        }
        KnownFlags::none()
    }

    fn bit(value: KnownBits, bit: u32) -> Option<bool> {
        if ((value.mask >> bit) & 1) != 0 {
            Some(((value.value >> bit) & 1) != 0)
        } else {
            None
        }
    }
}
