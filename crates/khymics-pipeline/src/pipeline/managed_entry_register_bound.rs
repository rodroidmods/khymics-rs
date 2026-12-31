//! Port of `Khymics.Decompiler/Pipeline/ManagedEntryRegisterBound.cs` (585 lines).
//!
//! 托管方法入口在 AAPCS64 下可能读取的传参寄存器上界（`x0–x8`、`v0–v7`）与入栈实参区大小，
//! 以及尾调用内联委托（`ldr xT, [xDel, #invoke_impl]; br xT`）时的精确委托签名寄存器掩码。
//!
//! 当被调托管方法内部含间接虚调用（如 `Debug.Log(object)` 调用 `ILogger.Log` 的 vtable 槽）或指令数
//! 超限时，纯机器码扫描（`ElfEntryRegisterUse`）在 `blr` 处只能把尚未被覆盖的全部入口寄存器保守
//! 记为"已读"（`x=FD v=FF`），导致经由尾调用（`b Debug.Log`）向调用链上游污染——明明不读 `v0` 的
//! 包装方法被误判为读 `v0`，使调用点失去死实参消除证据并残留 `调用破坏了 caller-saved 寄存器 v0`。
//!
//! 按 AAPCS64 与 IL2CPP 调用约定（Unity 2020–6000 一致）：托管方法只能读取其签名分配的传参寄存器
//! （`this`、用户形参、间接返回槽 `x8` 以及末尾隐藏的 `const RuntimeMethod*`）。
//! 为保证 ICF（相同代码折叠）安全，若同一入口地址挂了多条托管记录，取全部记录传参寄存器掩码的并集；
//! 若地址属于原生运行时 helper，或任一记录签名不可解析、含开放/完全共享泛型、或值类型体积未知，
//! 则返回 `null`（保持完全保守）。
//!
//! NOTE(port) — 接线缝（lead 对齐，本文件不虚构）：
//! - `ScriptMethodRecord` 用 canonical
//!   `crate::benchmarking::script_method_catalog::ScriptMethodRecord`，签名模型用 canonical
//!   `crate::benchmarking::script_signature_type_model::ScriptSignatureTypeModel`
//!   （`try_get_call_signature(&record) -> Option<(ScriptParsedSignature, EvidenceSet)>`、
//!   `returns_through_shared_buffer(&record) -> bool` 均为已落盘面）。
//! - trait 对象按 house 口径收 `Arc<dyn AbiLayoutClassifier + Send + Sync>` /
//!   `Arc<dyn IInstanceFieldLookup + Send + Sync>` / `Arc<dyn IDelegateSignatureLookup + Send + Sync>`；
//!   C# 里同一个 `adapters` 对象同时充当 abi 与 fields 两个角色（`NativeDecompilerSession.cs:456`），
//!   接线处把同一具体 `Arc` 分别装进两个槽即可。
//! - `HelperAddressBindingTable::try_get_fact(address) -> Option<(HelperIdentity, EvidenceSet)>`
//!   是已落盘面（`khymics_passes::semantics::runtime_operations`）；
//!   `HelperIdentity.argument_map: Arc<[i32]>` 的空表等价于 C# `ArgumentMap.IsDefaultOrEmpty`。
//! - C# `Arm64RegisterAccess.Classify` 与 file 2 同缝：`pub(crate)`，lead 公开后接线
//!   （`khymics_frontend::disasm::arm64_register_access::{Arm64RegisterAccess, Arm64RegisterFlow}`）。
//! - C# `ImmutableArray<TypeConstraint>` 的 default 态（`invokeParams.IsDefault`）在 Rust 的
//!   `Arc<[TypeConstraint]>` 里没有对应态：按「长度不符即不可信」处理（空表在 arity>0 时长度不符）。
//! - C# `EvidenceSet.Empty` 对应 Rust `EvidenceSet::empty()`（见 `EvidenceSet::new` 的既有口径）。
//!
//! 算术：C# `checked(stackOffset + slotBytes)` 在 Rust 里用 `checked_add(...).expect(...)` 镜像——
//! 溢出即 panic，与同 crate 其他端口一致。`branchAddress - entry` 在先判 `branchAddress > entry` 后不溢出。

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::TypeConstraint;
use khymics_core::model::TypeKey;
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::disasm::call_abi;
use khymics_frontend::disasm::aapcs64_models::{
    Aapcs64CallLayout, Aapcs64HiddenArgumentKind, Aapcs64LocationKind, Aapcs64MethodSignature,
    Aapcs64Parameter, Aapcs64Type,
};
use khymics_frontend::disasm::arm64_register_access::{Arm64RegisterAccess, Arm64RegisterFlow};
use khymics_passes::semantics::fully_shared_generic_abi;
use khymics_passes::semantics::runtime_operations::{
    HelperAddressBindingTable, HelperIdentity, RuntimeOperation,
};
use khymics_passes::semantics::semantic_resolvers::{
    AbiLayoutClassifier, AbiTypeKeys, IDelegateSignatureLookup, IInstanceFieldLookup,
};

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;
use crate::benchmarking::script_signature_type_model::ScriptSignatureTypeModel;

/// C# `internal sealed class ManagedEntryRegisterBound(records, signatures, abi, fields,
/// helperBindings = null, image = null, delegateSignatures = null, delegateInvokeImplOffset = null)`。
pub struct ManagedEntryRegisterBound {
    records: HashMap<u64, Vec<ScriptMethodRecord>>,
    signatures: Arc<ScriptSignatureTypeModel>,
    abi: Arc<dyn AbiLayoutClassifier + Send + Sync>,
    fields: Arc<dyn IInstanceFieldLookup + Send + Sync>,
    helper_bindings: Option<Arc<HelperAddressBindingTable>>,
    image: Option<Arc<ElfImage>>,
    delegate_signatures: Option<Arc<dyn IDelegateSignatureLookup + Send + Sync>>,
    delegate_invoke_impl_offset: Option<i64>,
    cache: Mutex<HashMap<u64, Option<(u32, u32)>>>,
    stack_size_cache: Mutex<HashMap<u64, Option<i32>>>,
    delegate_cache: Mutex<HashMap<(u64, u64), Option<(u32, u32)>>>,
}

impl ManagedEntryRegisterBound {
    /// C# 主构造（位置参数全形）。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        records: impl IntoIterator<Item = ScriptMethodRecord>,
        signatures: Arc<ScriptSignatureTypeModel>,
        abi: Arc<dyn AbiLayoutClassifier + Send + Sync>,
        fields: Arc<dyn IInstanceFieldLookup + Send + Sync>,
        helper_bindings: Option<Arc<HelperAddressBindingTable>>,
        image: Option<Arc<ElfImage>>,
        delegate_signatures: Option<Arc<dyn IDelegateSignatureLookup + Send + Sync>>,
        delegate_invoke_impl_offset: Option<i64>,
    ) -> Self {
        let mut grouped: HashMap<u64, Vec<ScriptMethodRecord>> = HashMap::new();
        for record in records {
            if record.address != 0 {
                grouped.entry(record.address).or_default().push(record);
            }
        }
        Self {
            records: grouped,
            signatures,
            abi,
            fields,
            helper_bindings,
            image,
            delegate_signatures,
            delegate_invoke_impl_offset,
            cache: Mutex::new(HashMap::new()),
            stack_size_cache: Mutex::new(HashMap::new()),
            delegate_cache: Mutex::new(HashMap::new()),
        }
    }

    /// 只给核心四参的简形（helper/image/delegate 缝全为 None），供接线时按需叠加字段槽。
    pub fn simple(
        records: impl IntoIterator<Item = ScriptMethodRecord>,
        signatures: Arc<ScriptSignatureTypeModel>,
        abi: Arc<dyn AbiLayoutClassifier + Send + Sync>,
        fields: Arc<dyn IInstanceFieldLookup + Send + Sync>,
    ) -> Self {
        Self::new(records, signatures, abi, fields, None, None, None, None)
    }

    /// C# `TryBound(ulong entry)`。
    pub fn try_bound(&self, entry: u64) -> Option<(u32, u32)> {
        {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(&cached) = cache.get(&entry) {
                return cached;
            }
        }
        let answer = self.compute(entry);
        self.cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(entry)
            .or_insert(answer);
        answer
    }

    /// 入口在 AAPCS64 下入栈实参区（NSAA）字节长度上界；0 表示全部实参均走寄存器
    /// （不可能读入口栈上的任何栈传实参）。ICF 多记录取最大值；任一记录签名不可分类或
    /// 分派型 helper 返回 `null`（保持保守）。C# `TryIncomingStackSize`。
    pub fn try_incoming_stack_size(&self, entry: u64) -> Option<i32> {
        {
            let cache = self
                .stack_size_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(&cached) = cache.get(&entry) {
                return cached;
            }
        }
        let answer = self.compute_incoming_stack_size(entry);
        self.stack_size_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(entry)
            .or_insert(answer);
        answer
    }

    /// 识别被调托管方法内的内联委托间接尾调用（`ldr xT, [xDel, #invoke_impl]; ...; br xT`）：
    /// 沿唯一支配定值链将 `xDel` 回溯至入口形参寄存器的字段路径并查出委托类型 `D`，
    /// 返回 `D.Invoke(target, args..., MethodInfo*)` 在 AAPCS64 下的精确寄存器掩码
    /// （如 `Action` 不读任何 `v0–v7`）。无法 100% 证明支配/类型唯一时返回 `null`。
    /// C# `TryDelegateIndirectBound`。
    pub fn try_delegate_indirect_bound(
        &self,
        entry: u64,
        branch_address: u64,
    ) -> Option<(u32, u32)> {
        {
            let cache = self
                .delegate_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(&cached) = cache.get(&(entry, branch_address)) {
                return cached;
            }
        }
        let answer = self.compute_delegate_indirect_bound(entry, branch_address);
        self.delegate_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry((entry, branch_address))
            .or_insert(answer);
        answer
    }

    fn compute_incoming_stack_size(&self, entry: u64) -> Option<i32> {
        if let Some(helper_bindings) = &self.helper_bindings {
            if let Some((helper, _evidence)) = helper_bindings.try_get_fact(entry) {
                return if matches!(
                    helper.operation,
                    RuntimeOperation::Virtual
                        | RuntimeOperation::Interface
                        | RuntimeOperation::Delegate
                ) {
                    None
                } else {
                    Some(0)
                };
            }
        }

        let candidates = self.records.get(&entry)?;
        if candidates.is_empty() {
            return None;
        }

        let mut max_bytes: i32 = 0;
        for record in candidates {
            let layout = self.classify_record_layout(record)?;
            for parameter in &layout.parameters {
                if matches!(
                    parameter.location.kind,
                    Aapcs64LocationKind::Stack | Aapcs64LocationKind::IndirectStack
                ) {
                    if let Some(stack_offset) = parameter.location.stack_offset {
                        let slot_bytes =
                            if parameter.location.kind == Aapcs64LocationKind::IndirectStack {
                                8
                            } else {
                                parameter.location.size
                            };
                        // C# `checked(stackOffset + slotBytes)`：溢出即抛（Rust 镜像为 panic）。
                        let end = stack_offset
                            .checked_add(slot_bytes)
                            .expect("stackOffset + slotBytes 溢出（C# checked 语义）");
                        if end > max_bytes {
                            max_bytes = end;
                        }
                    }
                }
            }
        }

        Some(max_bytes)
    }

    fn compute_delegate_indirect_bound(
        &self,
        entry: u64,
        branch_address: u64,
    ) -> Option<(u32, u32)> {
        let image = self.image.as_ref()?;
        let delegate_signatures = self.delegate_signatures.as_ref()?;
        let invoke_impl_offset = self.delegate_invoke_impl_offset?;
        if branch_address <= entry
            || branch_address - entry > 256
            || (branch_address - entry) % 4 != 0
        {
            return None;
        }
        let candidates = self.records.get(&entry)?;
        if candidates.is_empty() {
            return None;
        }
        let br_word = image.try_read_uint32(branch_address)?;
        if br_word & 0xFFFF_FC1F != 0xD61F_0000 {
            return None;
        }

        let target_reg = ((br_word >> 5) & 0x1F) as i32;
        if target_reg >= 31 {
            return None;
        }

        let insn_count = ((branch_address - entry) / 4) as usize;
        let mut words: Vec<u32> = Vec::with_capacity(insn_count);
        let mut accesses: Vec<Arm64RegisterAccess> = Vec::with_capacity(insn_count);
        let mut branches: Vec<(u64, u64)> = Vec::new();
        for i in 0..insn_count {
            let pc = entry.wrapping_add((i as u64) * 4);
            let w = image.try_read_uint32(pc)?;
            let acc = Arm64RegisterAccess::classify(w, pc);
            if acc.flow == Arm64RegisterFlow::Unknown {
                return None;
            }
            words.push(w);
            accesses.push(acc);
            if matches!(
                acc.flow,
                Arm64RegisterFlow::Jump | Arm64RegisterFlow::ConditionalJump
            ) {
                branches.push((pc, acc.target));
            }
        }

        // 从 br xTarget 沿着严格支配的 64 位寄存器加载链（ldr x_k, [x_prev, #off] / mov）
        // 回溯至入口形参寄存器。
        let mut offsets_reversed: Vec<i64> = Vec::new();
        let mut cur_reg = target_reg;
        let mut use_index = insn_count as i32;
        let mut entry_param_reg: i32 = -1;
        for _hop in 0..8 {
            let mut def_index: i32 = -1;
            let reg_bit = 1u32 << cur_reg;
            for i in (0..use_index).rev() {
                if accesses[i as usize].general_writes & reg_bit != 0 {
                    def_index = i;
                    break;
                }
            }

            if def_index < 0 {
                if cur_reg > 7
                    || !dominates_and_untouched(-1, use_index, cur_reg, entry, &accesses, &branches)
                {
                    return None;
                }
                entry_param_reg = cur_reg;
                break;
            }

            if !dominates_and_untouched(def_index, use_index, cur_reg, entry, &accesses, &branches)
            {
                return None;
            }

            let def_word = words[def_index as usize];
            // LDR Xt, [Xn, #uimm12*8]
            if def_word & 0xFFC0_0000 == 0xF940_0000 && (def_word & 0x1F) as i32 == cur_reg {
                let rn = ((def_word >> 5) & 0x1F) as i32;
                if rn >= 31 {
                    return None;
                }
                let off = i64::from((def_word >> 10) & 0xFFF) * 8;
                offsets_reversed.push(off);
                cur_reg = rn;
                use_index = def_index;
                continue;
            }

            // MOV Xd, Xm（ORR Xd, XZR, Xm）
            if def_word & 0xFFE0_FFE0 == 0xAA00_03E0 && (def_word & 0x1F) as i32 == cur_reg {
                let rm = ((def_word >> 16) & 0x1F) as i32;
                if rm >= 31 {
                    return None;
                }
                cur_reg = rm;
                use_index = def_index;
                continue;
            }

            return None;
        }

        if entry_param_reg < 0
            || offsets_reversed.is_empty()
            || offsets_reversed[0] != invoke_impl_offset
        {
            return None;
        }

        let mut total_general: u32 = 0;
        let mut total_vector: u32 = 0;
        for record in candidates {
            if is_fully_shared(record) {
                return None;
            }
            let (signature, _evidence) = self.signatures.try_get_call_signature(record)?;

            let mut start_type: Option<TypeKey> = None;
            if !signature.is_static && entry_param_reg == 0 {
                start_type = Some(record.method().declaring_type.clone());
            } else if let Some(entry_layout) = self.classify_record_layout(record) {
                let wanted = format!("x{entry_param_reg}");
                let mut user_index: usize = 0;
                for param in &entry_layout.parameters {
                    if param.parameter.hidden_kind != Aapcs64HiddenArgumentKind::None {
                        continue;
                    }
                    if user_index >= signature.parameters.len() {
                        break;
                    }
                    let declared = signature.parameters[user_index].ty.clone();
                    user_index += 1;
                    if param.location.kind == Aapcs64LocationKind::GeneralRegisters
                        && param.location.registers.len() == 1
                        && param.location.registers[0] == wanted
                    {
                        if let TypeConstraint::ManagedReference {
                            ty: Some(ref_type), ..
                        } = &declared
                        {
                            start_type = Some(ref_type.clone());
                            break;
                        }
                    }
                }
            }

            let mut current_type = start_type?;
            let context = record.method().declaring_type.clone();
            for i in (1..offsets_reversed.len()).rev() {
                let binding = self.fields.find_instance_field(
                    &current_type,
                    offsets_reversed[i],
                    Some(&context),
                )?;
                match binding.ty {
                    TypeConstraint::ManagedReference {
                        ty: Some(next_type),
                        ..
                    } => {
                        current_type = next_type;
                    }
                    _ => return None,
                }
            }

            let arity = delegate_signatures.invoke_arity(&current_type)?;
            let invoke_params = delegate_signatures.invoke_parameter_types(&current_type);
            if arity > 0 && invoke_params.len() != arity as usize {
                return None;
            }

            let invoke_param_list: &[TypeConstraint] =
                if arity == 0 { &[] } else { &invoke_params };
            let invoke_return = delegate_signatures
                .invoke_return_type(&current_type)
                .unwrap_or(TypeConstraint::ManagedValue {
                    ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                    evidence: EvidenceSet::empty(),
                });
            if !self.is_classifiable_type(&invoke_return, true)
                || invoke_param_list
                    .iter()
                    .any(|p| !self.is_classifiable_type(p, false))
            {
                return None;
            }

            let return_abi = self.classify_return_abi(&invoke_return)?;
            let layout = call_abi::classify(&Aapcs64MethodSignature::full(
                return_abi,
                invoke_param_list
                    .iter()
                    .enumerate()
                    .map(|(idx, p)| {
                        Aapcs64Parameter::new(format!("p{idx}"), self.abi.classify_parameter(p))
                    })
                    .collect(),
                true,
                true,
                false,
            ));
            for parameter in &layout.parameters {
                accumulate_registers(
                    &parameter.location.registers,
                    &mut total_general,
                    &mut total_vector,
                );
            }
            if let Some(sret) = &layout.structure_return {
                accumulate_registers(
                    &sret.location.registers,
                    &mut total_general,
                    &mut total_vector,
                );
            }
        }

        Some((total_general, total_vector))
    }

    fn classify_record_layout(&self, record: &ScriptMethodRecord) -> Option<Aapcs64CallLayout> {
        if is_fully_shared(record) || self.signatures.returns_through_shared_buffer(record) {
            return None;
        }
        let (signature, _evidence) = self.signatures.try_get_call_signature(record)?;

        if !self.is_classifiable_type(&signature.return_type, true)
            || signature
                .parameters
                .iter()
                .any(|parameter| !self.is_classifiable_type(&parameter.ty, false))
        {
            return None;
        }

        let return_abi = self.classify_return_abi(&signature.return_type)?;
        Some(
            call_abi::classify(&Aapcs64MethodSignature::full(
                return_abi,
                signature
                    .parameters
                    .iter()
                    .map(|parameter| {
                        Aapcs64Parameter::new(
                            parameter.name.clone(),
                            self.abi.classify_parameter(&parameter.ty),
                        )
                    })
                    .collect(),
                !signature.is_static,
                true,
                false,
            )),
        )
    }

    fn classify_return_abi(&self, return_type: &TypeConstraint) -> Option<Aapcs64Type> {
        if let TypeConstraint::ManagedValue { ty, .. } = return_type {
            if !(&*ty.namespace == "System" && &*ty.name == "Void") {
                // 值类型返回值必须经 TryClassifyValueTypeReturn 按 AAPCS64 体积分类（>16B 非 HFA 走 x8
                // 间接返回）；abi.Classify 对所有非 HFA 值类型都答 8 字节 Pointer，会漏掉 x8 并在
                // 调用点把 sret 实参误判为死写。
                return self.abi.try_classify_value_type_return(return_type);
            }
        }
        Some(self.abi.classify(return_type))
    }

    fn compute(&self, entry: u64) -> Option<(u32, u32)> {
        if let Some(helper_bindings) = &self.helper_bindings {
            if let Some((helper, _evidence)) = helper_bindings.try_get_fact(entry) {
                return helper_bound(&helper);
            }
        }

        let candidates = self.records.get(&entry)?;
        if candidates.is_empty() {
            return None;
        }

        let mut general_mask: u32 = 0;
        let mut vector_mask: u32 = 0;
        for record in candidates {
            let layout = self.classify_record_layout(record)?;
            for parameter in &layout.parameters {
                accumulate_registers(
                    &parameter.location.registers,
                    &mut general_mask,
                    &mut vector_mask,
                );
            }
            if let Some(sret) = &layout.structure_return {
                accumulate_registers(
                    &sret.location.registers,
                    &mut general_mask,
                    &mut vector_mask,
                );
            }
        }

        Some((general_mask, vector_mask))
    }

    fn is_classifiable_type(&self, ty: &TypeConstraint, allow_void: bool) -> bool {
        match ty {
            TypeConstraint::Unknown { .. } => false,
            TypeConstraint::Integer { .. }
            | TypeConstraint::Float { .. }
            | TypeConstraint::Enum { .. }
            | TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => {
                if allow_void && &*key.namespace == "System" && &*key.name == "Void" {
                    return true;
                }
                if &*key.name == fully_shared_generic_abi::ANY_TYPE_NAME
                    || &*key.name == fully_shared_generic_abi::STRUCT_TYPE_NAME
                    || !AbiTypeKeys::is_fully_bound(key)
                {
                    return false;
                }
                // 结构体布局必须已知，才能确定它走 HFA（v0–v3）、GPR 对（x）、还是 >16B 间接指针，
                // 绝不靠默认指针猜测。
                self.fields.is_value_type(key, None) == Some(true)
                    && self
                        .fields
                        .unboxed_instance_size(key, None)
                        .is_some_and(|size| size > 0)
            }
            _ => false,
        }
    }
}

/// C# lambda `DominatesAndUntouched(defIndex, useIndex, reg)`。
fn dominates_and_untouched(
    def_index: i32,
    use_index: i32,
    reg: i32,
    entry: u64,
    accesses: &[Arm64RegisterAccess],
    branches: &[(u64, u64)],
) -> bool {
    let reg_bit = 1u32 << reg;
    for i in (def_index + 1)..use_index {
        if i < 0 {
            continue;
        }
        let access = &accesses[i as usize];
        if access.general_writes & reg_bit != 0 {
            return false;
        }
        if reg <= 18
            && matches!(
                access.flow,
                Arm64RegisterFlow::Call | Arm64RegisterFlow::IndirectCall
            )
        {
            return false;
        }
    }

    let def_pc = if def_index < 0 {
        entry
    } else {
        entry.wrapping_add((def_index as u64) * 4)
    };
    let use_pc = entry.wrapping_add((use_index as u64) * 4);
    for &(src, dst) in branches {
        if dst > def_pc && dst <= use_pc && !(src > def_pc && src < use_pc) {
            // clang 共享尾声岛（如 `cbz x9, epilogue; ...` 往回跳到紧邻的 `ldr x30; ret`）：
            // 若目标 `dst` 位于 (defPc, usePc) 且从 `dst` 沿直线走向 `usePc` 之前必然撞上无条件
            // 终止指令（ret / b / br / trap），该分支永远不会落到 `usePc`，不破坏 defPc 对
            // usePc 的支配关系。
            if src >= use_pc && hits_unconditional_terminator_before(dst, use_pc, entry, accesses) {
                continue;
            }
            return false;
        }
    }

    true
}

/// C# lambda `HitsUnconditionalTerminatorBefore(fromPc, beforePc)`。
fn hits_unconditional_terminator_before(
    from_pc: u64,
    before_pc: u64,
    entry: u64,
    accesses: &[Arm64RegisterAccess],
) -> bool {
    if from_pc < entry || from_pc >= before_pc {
        return false;
    }
    let start_idx = ((from_pc - entry) / 4) as usize;
    let end_idx = ((before_pc - entry) / 4) as usize;
    for i in start_idx..end_idx {
        if matches!(
            accesses[i].flow,
            Arm64RegisterFlow::Return
                | Arm64RegisterFlow::Jump
                | Arm64RegisterFlow::IndirectJump
                | Arm64RegisterFlow::Trap
        ) {
            return true;
        }
    }
    false
}

/// IL2CPP 原生运行时 C API helper（非分派调用）在 libil2cpp 中全部仅接收通用寄存器指针/整数实参，
/// 绝不读取 `v0–v7`。给这些入口定出准确上界，防止 `il2cpp_codegen_initialize_runtime_metadata` /
/// `il2cpp_object_new` / `raise_NullReferenceException` 等高频 helper 内部的 libc/C++ 调用
/// 向上游污染所有托管方法的入口寄存器集合。C# `HelperBound`。
fn helper_bound(helper: &HelperIdentity) -> Option<(u32, u32)> {
    // 虚调用 / 接口 / 委托分派会转发任意托管实参（含 v0–v7），保持完全保守。
    if matches!(
        helper.operation,
        RuntimeOperation::Virtual | RuntimeOperation::Interface | RuntimeOperation::Delegate
    ) {
        return None;
    }

    if helper.operation == RuntimeOperation::FloatAggregateMultiply {
        return Some((0x103, 0)); // x0, x1, x8 (sret)
    }

    let mut gpr_count: i32 = match helper.operation {
        RuntimeOperation::MemoryBarrier | RuntimeOperation::ReadMemoryBarrier => 0,
        RuntimeOperation::MetadataInit
        | RuntimeOperation::ClassInit
        | RuntimeOperation::TypeInit
        | RuntimeOperation::ObjectNew
        | RuntimeOperation::Unbox
        | RuntimeOperation::FieldData
        | RuntimeOperation::Terminate
        | RuntimeOperation::UnwindResume
        | RuntimeOperation::NullCheck => 1,
        RuntimeOperation::Box
        | RuntimeOperation::IsInst
        | RuntimeOperation::CastClass
        | RuntimeOperation::IsAssignableFrom
        | RuntimeOperation::ArrayStoreCheck
        | RuntimeOperation::Exchange
        | RuntimeOperation::Rgctx
        | RuntimeOperation::InitializeArray => 2,
        RuntimeOperation::ArrayNew
        | RuntimeOperation::CompareExchange
        | RuntimeOperation::WriteBarrier
        | RuntimeOperation::StaticConstrainedCallData
        | RuntimeOperation::IsInstRuntime => 3,
        RuntimeOperation::Throw => {
            if helper.argument_map.is_empty() && matches!(helper.argument_count, None | Some(0)) {
                1
            } else {
                2
            }
        }
        RuntimeOperation::ExceptionNew => 4,
        RuntimeOperation::ConstrainedCallData
        | RuntimeOperation::BoxUnbox
        | RuntimeOperation::DelegateInvoke => 5,
        RuntimeOperation::ConstrainedCall => 6,
        _ => -1,
    };
    if gpr_count < 0 {
        return None;
    }

    if let Some(declared) = helper.argument_count {
        if declared > gpr_count {
            gpr_count = declared;
        }
    }

    if !helper.argument_map.is_empty() {
        let mut next = helper
            .argument_map
            .iter()
            .copied()
            .filter(|index| *index >= 0)
            .max()
            .unwrap_or(-1)
            + 1;
        for &slot in helper.argument_map.iter() {
            let used = if slot < 0 {
                let taken = next;
                next += 1;
                taken
            } else {
                slot
            };
            if used + 1 > gpr_count {
                gpr_count = used + 1;
            }
        }
    }

    let clamped = gpr_count.clamp(0, 8);
    Some((
        if clamped == 0 {
            0
        } else {
            (1u32 << clamped) - 1
        },
        0,
    ))
}

fn is_fully_shared(record: &ScriptMethodRecord) -> bool {
    const MARKER: &str = "Il2CppFullySharedGeneric";
    let method = record.method();
    (!record.signature.is_empty() && record.signature.contains(MARKER))
        || record.name.contains(MARKER)
        || method.declaring_type.name.contains(MARKER)
        || method.name.contains(MARKER)
        || (!method.generic_arguments.is_empty()
            && method
                .generic_arguments
                .iter()
                .any(|arg| arg.name.contains(MARKER)))
}

fn accumulate_registers(registers: &[String], general_mask: &mut u32, vector_mask: &mut u32) {
    for register in registers {
        let bytes = register.as_bytes();
        if bytes.len() == 2 && (b'0'..=b'8').contains(&bytes[1]) {
            let index = bytes[1] - b'0';
            if bytes[0] == b'x' {
                *general_mask |= 1u32 << index;
            } else if bytes[0] == b'v' && index < 8 {
                *vector_mask |= 1u32 << index;
            }
        }
    }
}
