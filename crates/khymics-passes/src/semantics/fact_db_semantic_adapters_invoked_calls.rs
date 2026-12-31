//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.InvokedCalls.cs`
//! (all 399 lines: `PlanInvokedCall` / `InstantiateOn` / `InvokedCallBinding` /
//! `BuildInvocation` x2 / `InvokedShape` / `AddCellPieces` / `ValuePieces` /
//! `GeneralRegisters` / `RegisterNumber`).
//!
//! NOTE(port): C# these are partials of the central `FactDbSemanticAdapters`
//! type. The stand-in below mirrors the central type's relevant handles
//! (`adapters: Option<Arc<FactDbSemanticAdapters>>`, mirroring `_facts` plus
//! the central helpers `find_method` / `substituted_type` /
//! `supertypes_of_key` / `unboxed_instance_size_of` / `wrap_by_ref` /
//! `is_bare_type_parameter` / `has_value_type_constraint` /
//! `AbiLayoutClassifier::classify`) and the C# caches `_invocations` /
//! `_invocationTokens`. The lead folds these fields and this trait impl into
//! the central type at pipeline wiring; then `new`/`from_adapters`/`Default`
//! and the `adapters` field go away.
//!
//! NOTE(port): C# `Classify(managed)` (the HFA arm of `InvokedShape`) goes
//! through `ValueTypeAbiLayout.ClassifyHomogeneousFloatAggregate`; the
//! central Rust `AbiLayoutClassifier::classify` currently covers scalar /
//! reference shapes only (`abi_type_of`, F5 GenericLayout deferred). Until
//! that lands the HFA arm here is dead and non-primitive value types fall
//! through to `UnboxedInstanceSize`, exactly as the central file documents.
//! Exact missing signature:
//! `classify_homogeneous_float_aggregate(facts, type_definition_index) -> Option<Aapcs64Type>`
//! wired into `FactDbSemanticAdapters::classify`.
//!
//! With no adapters installed (`Default`) every query answers C#'s
//! "say nothing" defaults: `plan_invoked_call` -> `None` (method cannot be
//! found), `instantiate_on` -> the method unchanged.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;

use khymics_core::evidence::{EvidenceConfidence, EvidenceSet, ProvenFact};
use khymics_core::ir::{CallDispatch, SsaOperation, TypeConstraint};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::disasm::call_abi;
use khymics_frontend::disasm::aapcs64_models::{
    Aapcs64HiddenArgumentKind, Aapcs64Location, Aapcs64LocationKind, Aapcs64MethodSignature,
    Aapcs64Parameter, Aapcs64Type, Aapcs64TypeKind,
};
use khymics_frontend::disasm::instruction_substitution::{
    CellPiece, InvokedCallLayout, ResultPiece,
};
use khymics_frontend::metadata::fact_db::FactDb;

use super::fact_db_semantic_adapters::{FactDbSemanticAdapters, wrap_by_ref};
use super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext;
use super::semantic_dump::SemanticDump;
use super::semantic_resolvers::{AbiLayoutClassifier, CallTargetBinding, IInvokedCallPlanner};

/// C# `PlannedInvocation` record (InvokedCalls.cs 20-24).
#[derive(Clone, Debug)]
struct PlannedInvocation {
    layout: InvokedCallLayout,
    binding: CallTargetBinding,
    confidence: EvidenceConfidence,
    evidence: EvidenceSet,
}

/// F3 stand-in for the F8-owned central adapter type (see header note).
pub struct FactDbSemanticAdaptersInvokedCalls {
    /// NOTE(port): mirrors the central type's `_facts` handle; the lead
    /// folds this into `FactDbSemanticAdapters` at pipeline wiring.
    adapters: Option<Arc<FactDbSemanticAdapters>>,
    /// C# `_invocations` (InvokedCalls.cs 29).
    invocations:
        Mutex<IndexMap<(Option<MethodKey>, MethodKey, bool), Option<Arc<PlannedInvocation>>>>,
    /// C# `_invocationTokens` (InvokedCalls.cs 31).
    invocation_tokens: Mutex<IndexMap<String, Arc<PlannedInvocation>>>,
}

impl Default for FactDbSemanticAdaptersInvokedCalls {
    fn default() -> Self {
        Self {
            adapters: None,
            invocations: Mutex::new(IndexMap::new()),
            invocation_tokens: Mutex::new(IndexMap::new()),
        }
    }
}

impl FactDbSemanticAdaptersInvokedCalls {
    /// Stand-in constructor over a bare fact db (central adapters built with
    /// all-default callbacks, mirroring C# default parameters).
    pub fn new(facts: Arc<FactDb>) -> Self {
        Self {
            adapters: Some(Arc::new(FactDbSemanticAdapters::from_facts(facts))),
            invocations: Mutex::new(IndexMap::new()),
            invocation_tokens: Mutex::new(IndexMap::new()),
        }
    }

    /// Stand-in constructor over an already-built central adapter instance.
    pub fn from_adapters(adapters: Arc<FactDbSemanticAdapters>) -> Self {
        Self {
            adapters: Some(adapters),
            invocations: Mutex::new(IndexMap::new()),
            invocation_tokens: Mutex::new(IndexMap::new()),
        }
    }

    fn adapters(&self) -> Option<&FactDbSemanticAdapters> {
        self.adapters.as_deref()
    }

    /// 带着 `managed-call` 属性的调用：目标是登记过的那个方法，实参已经按它的约定摆好。
    /// (C# `InvokedCallBinding`, InvokedCalls.cs 79-88; consumed by the central
    /// `ICallTargetResolver` impl once the lead folds this stand-in in.)
    #[allow(dead_code)]
    pub(crate) fn invoked_call_binding(
        &self,
        token: &str,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<CallTargetBinding>> {
        let tokens = self
            .invocation_tokens
            .lock()
            .expect("invocation_tokens poisoned");
        tokens.get(token).map(|planned| {
            ProvenFact::new(
                planned.binding.clone(),
                planned.confidence,
                planned.evidence.union(&operation.evidence),
            )
        })
    }

    fn trace_invoked() -> bool {
        crate::cached_env!("IL2CPP_TRACE_INVOKED") == Some("1")
    }

    fn build_invocation(&self, method: &MethodKey, token: &str) -> Option<Arc<PlannedInvocation>> {
        let (planned, reason) = self.build_invocation_reason(method, token);
        if Self::trace_invoked() {
            match &planned {
                None => {
                    eprintln!(
                        "[invoked] {}::{} 不答：{}",
                        method.declaring_type, method.name, reason
                    );
                }
                Some(planned) => {
                    // NOTE(port): C# joins the record `ToString()`s of the pieces;
                    // Rust has no such rendering, so the trace uses `Debug`.
                    let arguments = planned
                        .layout
                        .arguments
                        .iter()
                        .map(|piece| format!("{piece:?}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    let results = planned
                        .layout
                        .results
                        .iter()
                        .map(|piece| format!("{piece:?}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    let method_register = planned
                        .layout
                        .method_register
                        .map(|register| register.to_string())
                        .unwrap_or_default();
                    eprintln!(
                        "[invoked] {}::{} → {} this={} 实参 [{}] method=x{} sret={} 结果 [{}]",
                        method.declaring_type,
                        method.name,
                        token,
                        if planned.layout.has_this {
                            "True"
                        } else {
                            "False"
                        },
                        arguments,
                        method_register,
                        if planned.layout.structure_return {
                            "True"
                        } else {
                            "False"
                        },
                        results,
                    );
                }
            }
        }
        planned
    }

    fn build_invocation_reason(
        &self,
        method: &MethodKey,
        token: &str,
    ) -> (Option<Arc<PlannedInvocation>>, String) {
        let reason: String;
        let Some(adapters) = self.adapters() else {
            reason = "方法查不到（按键找不到唯一的定义）".to_string();
            return (None, reason);
        };
        let Some(found) = adapters
            .find_method(method)
            .filter(|fact| fact.can_rewrite())
        else {
            reason = "方法查不到（按键找不到唯一的定义）".to_string();
            return (None, reason);
        };

        // 没有形参的方法形参表是默认值；个数和 metadata 说的对不上才是签名不全。
        let parameter_types = &found.value.parameter_type_indices;
        let return_model = found
            .value
            .return_type_index
            .and_then(|index| adapters.type_model(index));
        if found.value.is_static.is_none()
            || parameter_types.len() as i32 != found.value.parameters.count.max(0)
            || found.value.return_type_index.is_none()
            || return_model.is_none()
        {
            let is_static = match found.value.is_static {
                Some(true) => "True",
                Some(false) => "False",
                None => "?",
            };
            let return_index = match found.value.return_type_index {
                Some(index) => index.to_string(),
                None => "?".to_string(),
            };
            reason = format!(
                "签名不全（static={} 形参 {}/{} 返回类型下标={}）",
                is_static,
                parameter_types.len(),
                found.value.parameters.count,
                return_index
            );
            return (None, reason);
        }
        let is_static = found.value.is_static.expect("checked above");
        let return_index = found.value.return_type_index.expect("checked above");
        let return_model = return_model.expect("checked above");

        let Some(return_type) = adapters.substituted_type(
            return_index,
            &return_model.value,
            method,
            &return_model.evidence.union(&found.evidence),
            true,
        ) else {
            reason = "返回类型代换不出".to_string();
            return (None, reason);
        };

        let mut declared: Vec<TypeConstraint> = Vec::with_capacity(parameter_types.len());
        let mut shapes: Vec<(Aapcs64Type, bool)> = Vec::with_capacity(parameter_types.len());
        for index in parameter_types.iter().copied() {
            let Some(model) = adapters.type_model(index) else {
                reason = "形参类型代换不出".to_string();
                return (None, reason);
            };
            let evidence = model.evidence.union(&found.evidence);
            let Some(mut ty) =
                adapters.substituted_type(index, &model.value, method, &evidence, true)
            else {
                reason = "形参类型代换不出".to_string();
                return (None, reason);
            };

            if model.value.kind != 0x10 && model.value.by_ref {
                let proof = ty.evidence().clone();
                ty = wrap_by_ref(ty, model.value.attributes, &proof);
            }

            let Some(shape) = self.invoked_shape(&ty) else {
                reason = format!("形参的形状说不准：{}", SemanticDump::type_name(&ty));
                return (None, reason);
            };

            declared.push(ty);
            shapes.push(shape);
        }

        let returned = if Self::is_system_void(&return_type) {
            Aapcs64Type::void()
        } else if let Some((abi, _)) = self.invoked_shape(&return_type) {
            abi
        } else {
            reason = format!(
                "返回类型的形状说不准：{}",
                SemanticDump::type_name(&return_type)
            );
            return (None, reason);
        };

        reason = "有实参或结果不在寄存器里，或宽度没有单条指令能表达".to_string();
        let parameters: Vec<Aapcs64Parameter> = shapes
            .iter()
            .enumerate()
            .map(|(index, shape)| Aapcs64Parameter::new(format!("p{index}"), shape.0.clone()))
            .collect();
        let layout = call_abi::classify(&Aapcs64MethodSignature::full(
            returned, parameters, !is_static, true, false,
        ));
        let mut pieces: Vec<CellPiece> = Vec::new();
        let mut inputs: Vec<i32> = Vec::new();
        let mut hidden: Option<i32> = None;
        let mut cell: i32 = 0;
        for parameter in &layout.parameters {
            let location = &parameter.location;
            match parameter.parameter.hidden_kind {
                Aapcs64HiddenArgumentKind::This => {
                    if Self::general_registers(location) != Some(vec![0]) {
                        return (None, reason);
                    }
                    continue;
                }
                Aapcs64HiddenArgumentKind::RuntimeMethod => {
                    let registers = Self::general_registers(location);
                    if registers.as_ref().is_none_or(|items| items.len() != 1) {
                        return (None, reason);
                    }
                    hidden = registers.and_then(|items| items.into_iter().next());
                    continue;
                }
                Aapcs64HiddenArgumentKind::None => {}
                _ => return (None, reason),
            }

            if location.registers.is_empty()
                || call_abi::try_input_index(&location.registers[0]).is_none()
                || !Self::add_cell_pieces(&mut pieces, cell, location, shapes[cell as usize].1)
            {
                return (None, reason);
            }

            inputs.push(
                call_abi::try_input_index(&location.registers[0])
                    .expect("checked above"),
            );
            cell += 1;
        }

        let mut results: Vec<ResultPiece> = Vec::new();
        let structure_return = layout.return_location.kind == Aapcs64LocationKind::IndirectResult;
        if !structure_return && layout.return_location.kind != Aapcs64LocationKind::Void {
            let Some(parts) = Self::value_pieces(&layout.return_location) else {
                return (None, reason);
            };
            results.extend(
                parts
                    .iter()
                    .map(|part| ResultPiece::new(part.0, part.1, part.2, part.3)),
            );
        }

        (
            Some(Arc::new(PlannedInvocation {
                layout: InvokedCallLayout::new(
                    token.to_string(),
                    !is_static,
                    pieces,
                    hidden,
                    structure_return,
                    results,
                ),
                binding: CallTargetBinding {
                    method: Some(method.clone()),
                    display_name: Arc::from(found.value.name.as_str()),
                    dispatch: CallDispatch::Direct,
                    receiver_input_index: if is_static { None } else { Some(0) },
                    argument_input_indices: Arc::from(inputs),
                    return_type: Some(return_type),
                    parameter_types: Arc::from(declared),
                    runtime_method_stack_offset: None,
                    shared_generic_return_input_index: None,
                    shared_generic_return_stack_offset: None,
                    is_fully_shared_callee: false,
                    shared_generic_pointer_param_mask: 0,
                },
                confidence: found.confidence,
                evidence: found.evidence.clone(),
            })),
            reason,
        )
    }

    /// 一个形参 / 返回类型的 ABI 形状，以及它在 invoker 实参列里的放法（`InCell`：格里就是值）。大小说不准的不答。
    fn invoked_shape(&self, ty: &TypeConstraint) -> Option<(Aapcs64Type, bool)> {
        match ty {
            TypeConstraint::ManagedReference {
                ty: Some(parameter),
                ..
            } if FactDbSemanticAdapters::is_bare_type_parameter(parameter)
                && self
                    .adapters()
                    .is_some_and(|adapters| adapters.has_value_type_constraint(parameter)) =>
            {
                return None;
            }
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => {
                return Some((Aapcs64Type::pointer(), true));
            }
            TypeConstraint::Integer { width, .. } => {
                return Self::scalar((*width + 7) / 8);
            }
            TypeConstraint::Enum { underlying, .. } => {
                if let TypeConstraint::Integer { width, .. } = &**underlying {
                    return Self::scalar((*width + 7) / 8);
                }
            }
            TypeConstraint::Float { width: 32, .. } => {
                return Some((Aapcs64Type::float32(), false));
            }
            TypeConstraint::Float { width: 64, .. } => {
                return Some((Aapcs64Type::float64(), false));
            }
            TypeConstraint::ManagedValue { ty: primitive, .. }
                if primitive.namespace.as_ref() == "System"
                    && primitive.generic_arguments.is_empty() =>
            {
                match primitive.name.as_ref() {
                    "Boolean" | "SByte" | "Byte" => return Self::scalar(1),
                    "Int16" | "UInt16" | "Char" => return Self::scalar(2),
                    "Int32" | "UInt32" => return Self::scalar(4),
                    "Int64" | "UInt64" | "IntPtr" | "UIntPtr" => return Self::scalar(8),
                    "Single" => return Some((Aapcs64Type::float32(), false)),
                    "Double" => return Some((Aapcs64Type::float64(), false)),
                    "Void" => return None,
                    _ => {}
                }
            }
            _ => {}
        }

        let TypeConstraint::ManagedValue { ty: managed, .. } = ty else {
            return None;
        };

        if let Some(adapters) = self.adapters() {
            let aggregate = <FactDbSemanticAdapters as AbiLayoutClassifier>::classify(adapters, ty);
            if aggregate.is_homogeneous_floating_aggregate() {
                return Some((aggregate, false));
            }
        }

        self.adapters()
            .and_then(|adapters| adapters.unboxed_instance_size_of(managed))
            .filter(|size| *size > 0)
            .map(|size| (Aapcs64Type::aggregate(size, 8), false))
    }

    fn scalar(bytes: i32) -> Option<(Aapcs64Type, bool)> {
        matches!(bytes, 1 | 2 | 4 | 8).then(|| {
            (
                Aapcs64Type::new(Aapcs64TypeKind::Integer, bytes, bytes),
                false,
            )
        })
    }

    fn add_cell_pieces(
        pieces: &mut Vec<CellPiece>,
        cell: i32,
        location: &Aapcs64Location,
        in_cell: bool,
    ) -> bool {
        // 格里就是值，或者值太大、按约定传的是副本的地址（invoker 取的正是格里那个指针指着的值）：整格进一个通用寄存器。
        if in_cell || location.kind == Aapcs64LocationKind::IndirectGeneralRegister {
            let registers = Self::general_registers(location);
            if registers.as_ref().is_none_or(|items| items.len() != 1) {
                return false;
            }
            let register = registers
                .and_then(|items| items.into_iter().next())
                .expect("len == 1");
            pieces.push(CellPiece::new(cell, false, 0, 8, false, register));
            return true;
        }

        let Some(parts) = Self::value_pieces(location) else {
            return false;
        };
        pieces.extend(
            parts
                .iter()
                .map(|part| CellPiece::new(cell, true, part.2, part.3, part.0, part.1)),
        );
        true
    }

    /// 一颗按值放在寄存器里的值的各段（AAPCS64：通用寄存器每个 8 字节、最后一个装剩下的；浮点寄存器每个装一个元素）。
    fn value_pieces(location: &Aapcs64Location) -> Option<Vec<(bool, i32, i32, i32)>> {
        let mut parts: Vec<(bool, i32, i32, i32)> = Vec::new();
        match location.kind {
            Aapcs64LocationKind::GeneralRegisters => {
                let general = Self::general_registers(location)?;
                if general.is_empty() {
                    return None;
                }
                for (index, register) in general.iter().enumerate() {
                    let index = index as i32;
                    let bytes = (location.size - 8 * index).min(8);
                    if !matches!(bytes, 1 | 2 | 4 | 8) {
                        return None;
                    }
                    parts.push((false, *register, 8 * index, bytes));
                }
                Some(parts)
            }
            Aapcs64LocationKind::VectorRegisters
                if !location.registers.is_empty()
                    && location.size % location.registers.len() as i32 == 0 =>
            {
                let element = location.size / location.registers.len() as i32;
                if !matches!(element, 4 | 8) {
                    return None;
                }
                for (index, register) in location.registers.iter().enumerate() {
                    let Some(vector) = Self::register_number(register, b'v') else {
                        return None;
                    };
                    let index = index as i32;
                    parts.push((true, vector, element * index, element));
                }
                Some(parts)
            }
            _ => None,
        }
    }

    fn general_registers(location: &Aapcs64Location) -> Option<Vec<i32>> {
        if location.registers.is_empty()
            || !matches!(
                location.kind,
                Aapcs64LocationKind::GeneralRegisters
                    | Aapcs64LocationKind::IndirectGeneralRegister
            )
        {
            return None;
        }

        let mut numbers: Vec<i32> = Vec::with_capacity(location.registers.len());
        for register in &location.registers {
            numbers.push(Self::register_number(register, b'x')?);
        }
        Some(numbers)
    }

    fn register_number(name: &str, prefix: u8) -> Option<i32> {
        // C# `NumberStyles.None`: digits only (no sign, no whitespace).
        if name.len() < 2
            || name.as_bytes()[0] != prefix
            || !name[1..].bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        name[1..].parse::<i32>().ok()
    }

    fn is_system_void(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System" && key.name.as_ref() == "Void")
    }
}

impl IInvokedCallPlanner for FactDbSemanticAdaptersInvokedCalls {
    fn plan_invoked_call(
        &self,
        method: &MethodKey,
        via_virtual_slot: bool,
    ) -> Option<InvokedCallLayout> {
        let key = (
            SemanticMethodContext::current(),
            method.clone(),
            via_virtual_slot,
        );
        // 先在锁外构建：`build_invocation` 可能回头查同一缓存，持锁构建会重入死锁。
        {
            let invocations = self.invocations.lock().expect("invocations poisoned");
            if let Some(planned) = invocations.get(&key) {
                return planned.as_ref().map(|planned| planned.layout.clone());
            }
        }
        static NEXT_TOKEN: AtomicU64 = AtomicU64::new(0);
        let token = format!("invoked:{}", NEXT_TOKEN.fetch_add(1, Ordering::Relaxed));
        let mut planned = self.build_invocation(method, &token);
        if planned.is_some() && via_virtual_slot {
            // 从接收者的虚表槽里取的方法：源码是一次虚调用，实例方法才有虚表槽。
            planned = planned.and_then(|planned| {
                planned.layout.has_this.then(|| {
                    let mut binding = planned.binding.clone();
                    binding.dispatch = CallDispatch::Virtual;
                    Arc::new(PlannedInvocation {
                        layout: planned.layout.clone(),
                        binding,
                        confidence: planned.confidence,
                        evidence: planned.evidence.clone(),
                    })
                })
            });
        }

        let mut invocations = self.invocations.lock().expect("invocations poisoned");
        // 另一线程可能已抢先规划同一调用：用它的结果。
        if let Some(existing) = invocations.get(&key) {
            return existing.as_ref().map(|planned| planned.layout.clone());
        }
        if let Some(entry) = &planned {
            self.invocation_tokens
                .lock()
                .expect("invocation_tokens poisoned")
                .insert(entry.layout.token.clone(), entry.clone());
        }
        let layout = planned.as_ref().map(|planned| planned.layout.clone());
        invocations.insert(key, planned);
        layout
    }

    fn instantiate_on(&self, receiver_type: &TypeKey, method: &MethodKey) -> MethodKey {
        let declaring = &method.declaring_type;
        if !declaring.generic_arguments.is_empty() {
            return method.clone();
        }
        let Some(closure) = self
            .adapters()
            .and_then(|adapters| adapters.supertypes_of_key(receiver_type))
        else {
            return method.clone();
        };

        for candidate in &closure {
            if !candidate.generic_arguments.is_empty()
                && candidate.name == declaring.name
                && candidate.namespace == declaring.namespace
            {
                let mut instantiated = method.clone();
                instantiated.declaring_type = candidate.clone();
                return instantiated;
            }
        }

        method.clone()
    }
}
