//! Port of `Khymics.Decompiler/Analysis/Origins/OriginTypes.cs`
//! (main partial; interface-dispatch partial in `origin_types_interface_dispatch.rs`).
//!
//! 值来源求解的第二层：根是什么。每条规则只看根自己的种类与平台事实。
//! 说不清就给出第一处缺的事实（原因码），不猜。

use std::cell::RefCell;
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;

use khymics_core::{FxIndexMap as IndexMap, FxIndexSet as IndexSet};
use khymics_core::evidence::{EvidenceSet, ProvenFact};
use khymics_core::ir::{
    MachineOpcode, SsaOperation, SsaValueId, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;
use khymics_core::model::{FieldKey, MethodKey};
use khymics_frontend::profiles::MethodInfoInvokeLayout;

use super::super::stack_reload_analysis::operation_key;
use crate::semantics::access_path_facts;
use crate::semantics::fully_shared_generic_abi::FullySharedGenericAbi;
use crate::semantics::incoming_stack_argument::IncomingStackArgumentFolding;
use crate::semantics::runtime_operations::{HelperIdentity, RuntimeOperation};
use crate::semantics::runtime_structure_facts::{IRuntimeStructureFacts, RuntimeObjectKind};
use crate::semantics::semantic_dump;
use crate::semantics::semantic_resolvers::{
    AbiLayoutClassifier, CallTargetBinding, ICallTargetResolver, IEntryRegisterUse,
    IEntryStackArgumentUse, IInstanceFieldLookup, IMetadataUsageResolver, InstanceFieldBinding,
    SemanticMethodModel, SemanticParameterModel,
};

use super::call_result_roles::{CallResultRoles, ResultRoleKind};
use super::call_slots::CallSlots;
use super::frame_contents::{FrameCallEffect, FrameCallbacks, FrameContents, FrameMemoryCall};
use super::linear_form::{LinearForm, OriginRoot, OriginRootKind};
use super::origin_analysis::{AddressClass, AddressKind, MemorySite, OriginFacts};
use super::ssa_dominance::SsaDominance;

/// 运行时结构的种类（libil2cpp 的不变量）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuntimeKind {
    ImagePointer,
    Klass,
    ObjectKlass,
    TypeHandle,
    Method,
    VirtualMethod,
    StaticStorage,
    ClassRgctx,
    MethodRgctx,
    Field,
    FieldTable,
    ValuePointer,
    InterfaceOffsets,
    InterfaceOffset,
    InvokeData,
}

/// 根的定性结果：托管值，或运行时结构，或者为什么说不清（第一处缺的事实）。
#[derive(Clone, Debug)]
pub struct RootType {
    pub ty: Option<TypeConstraint>,
    pub reason: Option<Arc<str>>,
    pub runtime: Option<RuntimeKind>,
    pub subject: Option<TypeKey>,
    pub method: Option<MethodKey>,
    pub address: u64,
    pub anchor: Option<OriginRoot>,
}

impl Default for RootType {
    fn default() -> Self {
        Self {
            ty: None,
            reason: None,
            runtime: None,
            subject: None,
            method: None,
            address: 0,
            anchor: None,
        }
    }
}

impl RootType {
    pub fn of(ty: TypeConstraint) -> Self {
        Self {
            ty: Some(ty),
            reason: None,
            runtime: None,
            subject: None,
            method: None,
            address: 0,
            anchor: None,
        }
    }

    pub fn unknown(reason: impl Into<Arc<str>>) -> Self {
        Self {
            ty: None,
            reason: Some(reason.into()),
            runtime: None,
            subject: None,
            method: None,
            address: 0,
            anchor: None,
        }
    }

    pub fn of_runtime(
        kind: RuntimeKind,
        subject: Option<TypeKey>,
        method: Option<MethodKey>,
        address: u64,
        anchor: Option<OriginRoot>,
    ) -> Self {
        Self {
            ty: None,
            reason: None,
            runtime: Some(kind),
            subject,
            method,
            address,
            anchor,
        }
    }

    pub fn is_known(&self) -> bool {
        self.ty.is_some() || self.runtime.is_some()
    }

    /// 托管对象的引用（按布局可以往里解字段）。
    pub fn object(&self) -> Option<TypeKey> {
        match &self.ty {
            Some(TypeConstraint::ManagedReference { ty: Some(key), .. })
                if !key.name.is_empty() =>
            {
                Some(key.clone())
            }
            _ => None,
        }
    }

    /// 两路是不是同一个定性（汇合处用）：托管类型按结构比，运行时结构按种类与所指比。
    pub fn same_as(&self, other: &RootType) -> bool {
        if self.ty.is_some() && other.ty.is_some() {
            return TypeConstraintShape::same(self.ty.as_ref(), other.ty.as_ref());
        }
        self.runtime.is_some()
            && self.runtime == other.runtime
            && self.subject == other.subject
            && self.method == other.method
            && self.address == other.address
            && self.anchor == other.anchor
    }
}

impl std::fmt::Display for RootType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(ty) = &self.ty {
            return write!(f, "{}", semantic_dump::type_name(ty));
        }
        if let Some(kind) = self.runtime {
            write!(f, "runtime:{:?}", kind)?;
            if let Some(subject) = &self.subject {
                write!(f, ":{}", subject.name)?;
            } else if let Some(method) = &self.method {
                write!(f, ":{}", method.name)?;
            }
            return Ok(());
        }
        write!(f, "{}", self.reason.as_deref().unwrap_or("?"))
    }
}

/// 一个访存点访问的是什么：实例字段、静态字段、运行时结构的一格，或者说不清的原因。
#[derive(Clone, Debug)]
pub struct SiteTarget {
    pub field: Option<FieldKey>,
    pub is_static: bool,
    pub inner: i64,
    pub runtime: Option<RootType>,
    pub reason: Option<Arc<str>>,
}

impl std::fmt::Display for SiteTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(field) = &self.field {
            write!(
                f,
                "{}",
                if self.is_static {
                    "resolves:static:"
                } else {
                    "resolves:"
                }
            )?;
            write!(f, "{}.{}", field.declaring_type.name, field.name)?;
            if self.inner != 0 {
                write!(f, "+{}", self.inner)?;
            }
            return Ok(());
        }
        if let Some(runtime) = &self.runtime {
            return write!(f, "runtime-cell:{}", runtime);
        }
        write!(f, "unresolved:{}", self.reason.as_deref().unwrap_or(""))
    }
}

pub(crate) struct OriginTypesShared {
    pub(crate) facts: OriginFacts,
    pub(crate) model: SemanticMethodModel,
    pub(crate) lookup: Arc<dyn IInstanceFieldLookup>,
    pub(crate) calls: Option<Arc<dyn ICallTargetResolver>>,
    pub(crate) usages: Option<Arc<dyn IMetadataUsageResolver>>,
    pub(crate) runtime: Option<Arc<dyn IRuntimeStructureFacts>>,
    pub(crate) abi: Option<Arc<dyn AbiLayoutClassifier>>,
    pub(crate) entry_uses: Option<Arc<dyn IEntryRegisterUse>>,
    pub(crate) helper_of: Option<Arc<dyn Fn(&SsaOperation) -> Option<HelperIdentity>>>,
    pub(crate) import_of: Option<Arc<dyn Fn(&SsaOperation) -> Option<Arc<str>>>>,
    pub(crate) storage_size_of: Option<Arc<dyn Fn(&TypeKey) -> Option<i32>>>,
    pub(crate) virtual_method_at: Option<Arc<dyn Fn(&TypeKey, i32) -> Option<MethodKey>>>,
    pub(crate) entry_stack: Option<Arc<dyn IEntryStackArgumentUse>>,
    pub(crate) interface_method_at: Option<Arc<dyn Fn(&TypeKey, i32) -> Option<MethodKey>>>,
    pub(crate) reference_shape_of: Option<Arc<dyn Fn(&TypeKey) -> Option<bool>>>,
    pub(crate) context: TypeKey,
    pub(crate) state: RefCell<OriginTypesState>,
    /// `through` 的记忆缓存：同一轮规划里同一个地址线性形被逐访存点反复查询。
    pub(crate) through_cache: RefCell<HashMap<LinearForm, LinearForm>>,
    /// 每条调用指令的传参寄存器布局（解析属性串并分配）：纯函数，整方法有效。
    pub(crate) slots_cache: RefCell<HashMap<usize, Option<Vec<Arc<str>>>>>,
    /// 每条调用指令认出的运行时 helper：纯函数，整方法有效。
    pub(crate) helper_cache: RefCell<HashMap<usize, Option<HelperIdentity>>>,
    /// 每条调用指令解析出的调用目标事实：纯函数，整方法有效。
    pub(crate) resolved_call_cache: RefCell<HashMap<usize, Option<ProvenFact<CallTargetBinding>>>>,
    /// 每条调用指令的搬/填内存形状：纯函数，整方法有效。
    pub(crate) memory_call_cache: RefCell<HashMap<usize, Option<FrameMemoryCall>>>,
    /// 每条调用指令的栈传实参字节数：纯函数，整方法有效。
    pub(crate) stack_bytes_cache: RefCell<HashMap<usize, Option<i32>>>,
    /// 每轮内每条调用指令各输入是否不是实参：依赖当轮状态，每轮清空。
    pub(crate) is_not_passed_cache: RefCell<HashMap<(usize, i32), bool>>,
    /// 每轮内每条调用指令各输入的帧效果：依赖当轮状态，每轮清空。
    pub(crate) frame_effect_cache: RefCell<HashMap<(usize, i32, i64), Option<(FrameCallEffect, i32)>>>,
    /// 每轮内间接调用的签名：依赖当轮状态，每轮清空。
    pub(crate) indirect_dispatch_cache:
        RefCell<HashMap<usize, Option<(MethodKey, bool, TypeConstraint, Arc<[TypeConstraint]>)>>>,
    /// Weak self-reference set at construction so frame callbacks can capture
    /// a strong `Arc` only while building (C# delegates capture `this`).
    pub(crate) self_weak: std::sync::OnceLock<std::sync::Weak<OriginTypesShared>>,
}

pub(crate) struct OriginTypesState {
    pub(crate) types: IndexMap<OriginRoot, RootType>,
    pub(crate) visiting: IndexSet<OriginRoot>,
    pub(crate) building: bool,
    pub(crate) frame: Option<std::rc::Rc<FrameContents<'static>>>,
    pub(crate) resolver: Option<std::rc::Rc<FrameContents<'static>>>,
    pub(crate) assumed_invokers: Option<IndexMap<usize, Option<MethodKey>>>,
    pub(crate) optimistic_invokers: bool,
    pub(crate) stack_homes: Option<Arc<[(i32, i64, i32, bool)]>>,
    pub(crate) frame_structs: Option<Arc<[(i64, i32, TypeKey)]>>,
    pub(crate) dominance: Option<SsaDominance>,
    pub(crate) equalities: Option<Vec<(SsaValueId, SsaValueId, khymics_core::ir::BlockId)>>,
}

impl Default for OriginTypesState {
    fn default() -> Self {
        Self {
            types: IndexMap::default(),
            visiting: IndexSet::default(),
            building: false,
            frame: None,
            resolver: None,
            assumed_invokers: None,
            optimistic_invokers: false,
            stack_homes: None,
            frame_structs: None,
            dominance: None,
            equalities: None,
        }
    }
}

pub struct OriginTypes {
    pub(crate) shared: Arc<OriginTypesShared>,
}

impl Clone for OriginTypes {
    fn clone(&self) -> Self {
        Self {
            shared: self.shared.clone(),
        }
    }
}

pub(crate) static C_ORIGIN_TYPES_NEW: crate::prof::Counter = crate::prof::Counter::new("origins.types_new");
pub(crate) static C_BUILD_FRAME: crate::prof::Counter = crate::prof::Counter::new("origins.build_frame");

impl OriginTypes {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        facts: OriginFacts,
        model: SemanticMethodModel,
        lookup: Arc<dyn IInstanceFieldLookup>,
        calls: Option<Arc<dyn ICallTargetResolver>>,
        usages: Option<Arc<dyn IMetadataUsageResolver>>,
        runtime: Option<Arc<dyn IRuntimeStructureFacts>>,
        abi: Option<Arc<dyn AbiLayoutClassifier>>,
        entry_uses: Option<Arc<dyn IEntryRegisterUse>>,
        helper_of: Option<Arc<dyn Fn(&SsaOperation) -> Option<HelperIdentity>>>,
        import_of: Option<Arc<dyn Fn(&SsaOperation) -> Option<Arc<str>>>>,
        storage_size_of: Option<Arc<dyn Fn(&TypeKey) -> Option<i32>>>,
        virtual_method_at: Option<Arc<dyn Fn(&TypeKey, i32) -> Option<MethodKey>>>,
        entry_stack: Option<Arc<dyn IEntryStackArgumentUse>>,
        interface_method_at: Option<Arc<dyn Fn(&TypeKey, i32) -> Option<MethodKey>>>,
        reference_shape_of: Option<Arc<dyn Fn(&TypeKey) -> Option<bool>>>,
    ) -> Self {
        C_ORIGIN_TYPES_NEW.count();
        let context = facts.method().method.declaring_type.clone();
        let shared = Arc::new(OriginTypesShared {
            facts,
            model,
            lookup,
            calls,
            usages,
            runtime,
            abi,
            entry_uses,
            helper_of,
            import_of,
            storage_size_of,
            virtual_method_at,
            entry_stack,
            interface_method_at,
            reference_shape_of,
            context,
            state: RefCell::new(OriginTypesState::default()),
            through_cache: RefCell::new(HashMap::default()),
            slots_cache: RefCell::new(HashMap::default()),
            helper_cache: RefCell::new(HashMap::default()),
            resolved_call_cache: RefCell::new(HashMap::default()),
            memory_call_cache: RefCell::new(HashMap::default()),
            stack_bytes_cache: RefCell::new(HashMap::default()),
            is_not_passed_cache: RefCell::new(HashMap::default()),
            frame_effect_cache: RefCell::new(HashMap::default()),
            indirect_dispatch_cache: RefCell::new(HashMap::default()),
            self_weak: std::sync::OnceLock::new(),
        });
        let _ = shared.self_weak.set(Arc::downgrade(&shared));
        Self { shared }
    }

    pub fn facts(&self) -> &OriginFacts {
        &self.shared.facts
    }

    pub fn model(&self) -> &SemanticMethodModel {
        &self.shared.model
    }

    /// 线性形里「从帧格整格读回的值」换成存进去的那颗值。
    pub fn through(&self, form: &LinearForm) -> LinearForm {
        self.shared.through(form)
    }

    /// 地址分类（`through` 后分类；没有 Memory 项的形不必克隆）。
    pub fn classify(&self, form: &LinearForm) -> AddressClass {
        self.shared.classify(form)
    }

    pub fn type_of(&self, root: OriginRoot) -> RootType {
        self.shared.type_of(root)
    }

    /// 一个访存点落在哪个实例字段上（兼容旧的调用方）；别的情形给原因。
    pub fn field_at(&self, site: &MemorySite) -> (Option<FieldKey>, Option<Arc<str>>) {
        let target = self.shared.resolve(site);
        match &target.field {
            Some(field) if !target.is_static && target.inner == 0 => (Some(field.clone()), None),
            _ => (
                None,
                Some(
                    target
                        .reason
                        .clone()
                        .unwrap_or_else(|| Arc::from(target.to_string().as_str())),
                ),
            ),
        }
    }

    pub fn resolve(&self, site: &MemorySite) -> SiteTarget {
        self.shared.resolve(site)
    }

    pub fn static_field_covering(
        &self,
        holder: &TypeKey,
        offset: i64,
    ) -> Option<(InstanceFieldBinding, i64)> {
        self.shared.static_field_covering(holder, offset)
    }

    pub fn stack_home_covering(
        &self,
        offset: i64,
        size: i32,
    ) -> Option<(SemanticParameterModel, i64, i32, bool)> {
        self.shared.stack_home_covering(offset, size)
    }

    pub fn frame_effect(
        &self,
        call: &SsaOperation,
        input: i32,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        self.shared.frame_effect(call, input, offset)
    }

    pub fn frame(&self) -> std::rc::Rc<FrameContents<'static>> {
        self.shared.frame_contents()
    }

    /// 帧内容，调用的签名另由语义层此刻已解出的调用结点补充。每次按给的事实重算，不缓存。
    pub fn frame_with(
        &self,
        resolved: Arc<dyn Fn(&SsaOperation) -> Option<khymics_core::ir::SemanticExpression> + 'static>,
    ) -> FrameContents<'static> {
        self.shared.frame_with(resolved)
    }

    pub fn memory_call(&self, call: &SsaOperation) -> Option<FrameMemoryCall> {
        self.shared.memory_call(call)
    }

    pub fn indirect_return_size(&self, returned: &TypeConstraint) -> Option<i32> {
        let TypeConstraint::ManagedValue { ty: key, .. } = returned else {
            return None;
        };
        self.shared.indirect_return_size(key, returned)
    }

    pub fn is_not_passed(&self, call: &SsaOperation, input: i32) -> bool {
        self.shared.is_not_passed(call, input)
    }

    pub fn stack_argument_bytes(&self, call: &SsaOperation) -> Option<i32> {
        self.shared.stack_argument_bytes(call)
    }

    pub fn entry_value_of(&self, parameter_index: i32) -> Option<SsaValueId> {
        self.shared.entry_value_of(parameter_index)
    }

    pub fn parameter_of(&self, root: OriginRoot) -> Option<SemanticParameterModel> {
        self.shared.parameter_of(root)
    }

    pub fn cell_at(&self, address: u64) -> RootType {
        self.shared.image_cell(address)
    }

    pub fn is_established_pointer(&self, value: SsaValueId) -> bool {
        self.shared.is_established_pointer(value)
    }

    pub fn runtime_pointer_key(&self, value: SsaValueId) -> Option<String> {
        self.shared.runtime_pointer_key(value)
    }

    pub fn result_depends_on_argument(&self, call: &SsaOperation, input: i32) -> bool {
        self.shared.result_depends_on_argument(call, input)
    }

    pub fn is_real_argument(&self, call: &SsaOperation, input: i32) -> bool {
        self.shared.is_real_argument(call, input)
    }

    pub(crate) fn is_real_argument_with_slots(
        &self,
        call: &SsaOperation,
        input: i32,
        slots: Option<&[Arc<str>]>,
    ) -> bool {
        self.shared.is_real_argument_with_slots(call, input, slots)
    }

    pub fn returns_value(&self) -> bool {
        !Self::is_void(&self.shared.model.return_type)
    }

    fn is_void(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void")
    }

    pub fn is_runtime_helper(&self, call: &SsaOperation) -> bool {
        self.shared.helper_of_call(call).is_some()
    }

    pub fn is_known_callee(&self, call: &SsaOperation) -> bool {
        self.is_runtime_helper(call)
            || self
                .shared
                .calls
                .as_ref()
                .and_then(|calls| calls.resolve_call(self.shared.facts.method(), call))
                .is_some_and(|fact| fact.can_rewrite())
    }

    pub fn is_allocation(&self, call: &SsaOperation) -> bool {
        self.shared.helper_of_call(call).is_some_and(|helper| {
            matches!(
                Some(helper.operation),
                Some(RuntimeOperation::ObjectNew | RuntimeOperation::ArrayNew)
            )
        })
    }

    pub fn returned_argument(&self, call: &SsaOperation) -> Option<SsaValueId> {
        self.shared.returned_argument(call)
    }

    pub fn invoked_method(&self, call: &SsaOperation) -> Option<(MethodKey, bool)> {
        self.shared.invoked_method(call)
    }

    pub fn called_method_pointer(&self, call: &SsaOperation) -> Option<(MethodKey, Option<i32>)> {
        self.shared.called_method_pointer(call)
    }

    pub fn invoker_argument(
        &self,
        call: &SsaOperation,
        input: i32,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        self.shared.invoker_argument(call, input, offset)
    }

    pub fn is_dispatch_lookup(&self, call: &SsaOperation) -> bool {
        self.shared.interface_lookup_result(call).is_some()
    }

    pub fn invoked_through_join(&self, call: &SsaOperation) -> Option<SsaValueId> {
        self.shared.invoked_through_join(call)
    }

    pub fn reads_runtime_structure(&self, site: &MemorySite) -> bool {
        self.shared.reads_runtime_structure(site)
    }
}

impl OriginTypesShared {
    fn abi_classifier(&self) -> Option<&dyn AbiLayoutClassifier> {
        if let Some(abi) = self.abi.as_deref() {
            return Some(abi);
        }
        let lookup: &dyn AbiLayoutClassifier = &*self.lookup;
        Some(lookup)
    }

    /// 线性形里「从帧格整格读回的值」换成存进去的那颗值。
    /// 地址分类：与 `self.facts.classify(&self.through(form))` 同结果，但不需要
    /// `through` 恒等时克隆整份 `LinearForm`。
    pub(crate) fn pointer_size(&self) -> i32 {
        self.runtime
            .as_ref()
            .and_then(|runtime| runtime.runtime_layout())
            .map(|layout| layout.pointer_size as i32)
            .unwrap_or_else(|| {
                if khymics_frontend::disasm::call_abi::is_arm32() {
                    4
                } else {
                    8
                }
            })
    }

    pub(crate) fn pointer_bits(&self) -> i32 {
        self.pointer_size() * 8
    }

    fn int_arg_slot_index(&self, slot: &str) -> Option<i32> {
        let lower = slot.trim().to_ascii_lowercase();
        let arch = khymics_frontend::disasm::call_abi::current_architecture();
        match arch {
            khymics_core::model::TargetArchitecture::Arm32 => {
                let rest = lower.strip_prefix('r').or_else(|| lower.strip_prefix('x'))?;
                let index: i32 = rest.parse().ok()?;
                (0..=3).contains(&index).then_some(index)
            }
            khymics_core::model::TargetArchitecture::X64 => match lower.as_str() {
                "rdi" | "edi" | "di" | "dil" => Some(0),
                "rsi" | "esi" | "si" | "sil" => Some(1),
                "rdx" | "edx" | "dx" | "dl" | "dh" => Some(2),
                "rcx" | "ecx" | "cx" | "cl" | "ch" => Some(3),
                "r8" | "r8d" | "r8w" | "r8b" => Some(4),
                "r9" | "r9d" | "r9w" | "r9b" => Some(5),
                _ => None,
            },
            _ => {
                let rest = lower.strip_prefix('x').or_else(|| lower.strip_prefix('w'))?;
                let index: i32 = rest.parse().ok()?;
                (0..=7).contains(&index).then_some(index)
            }
        }
    }

    pub(crate) fn classify(&self, form: &LinearForm) -> AddressClass {
        if form.width() != self.pointer_bits()
            || form
                .terms()
                .iter()
                .all(|(term, _)| term.kind != OriginRootKind::Memory)
        {
            return self.facts.classify(form);
        }
        self.facts.classify(&self.through(form))
    }

    pub(crate) fn through(&self, form: &LinearForm) -> LinearForm {
        if form.width() != self.pointer_bits()
            || form
                .terms()
                .iter()
                .all(|(term, _)| term.kind != OriginRootKind::Memory)
        {
            return form.clone();
        }

        // 就地解，不克隆整份帧：`shallow_clone()` 会深拷贝帧的每张表
        // （含 `operations_by_key` 里全部指令），逐访存点调用时是 O(n²)。
        // `resolve` 只读帧字段并写帧内的 `resolved` 记忆缓存，不回调 `state`，
        // 所以可以在持有 `state` 借用时直接调用。
        let existing = {
            let state = self.state.borrow();
            if state.building {
                return match state.resolver.as_ref() {
                    Some(frame) => frame.resolve(form),
                    None => form.clone(),
                };
            }
            state.frame.clone()
        };

        if let Some(cached) = self.through_cache.borrow().get(form) {
            return cached.clone();
        }
        let result = match existing {
            Some(frame) => frame.resolve(form),
            None => {
                let built = std::rc::Rc::new(self.build_frame());
                let result = built.resolve(form);
                self.state.borrow_mut().frame = Some(built);
                result
            }
        };
        self.through_cache
            .borrow_mut()
            .insert(form.clone(), result.clone());
        result
    }

    pub(crate) fn type_of(&self, root: OriginRoot) -> RootType {
        // 作用域内抄出再判：守卫不跨越后面的 borrow_mut。
        let known = { self.state.borrow().types.get(&root).cloned() };
        if let Some(known) = known {
            return known;
        }

        // 汇合成环（循环里的 φ）：环上的这一路先不表态，由别的路定；全是环就说不清。
        if !self.state.borrow_mut().visiting.insert(root) {
            return RootType::unknown("cycle");
        }

        let result = self.compute(root);
        self.state.borrow_mut().visiting.shift_remove(&root);
        if result.reason.as_deref() != Some("cycle") {
            self.state.borrow_mut().types.insert(root, result.clone());
        }

        result
    }

    /// 一个访存点访问的是什么。
    pub(crate) fn resolve(&self, site: &MemorySite) -> SiteTarget {
        let address = self.classify(&site.address);
        match address.kind {
            AddressKind::Rooted => {}
            AddressKind::Image => {
                let cell = self.image_cell(address.offset as u64);
                return if cell.is_known() {
                    SiteTarget {
                        field: None,
                        is_static: false,
                        inner: 0,
                        runtime: Some(cell),
                        reason: None,
                    }
                } else {
                    SiteTarget {
                        field: None,
                        is_static: false,
                        inner: 0,
                        runtime: None,
                        reason: Some(Arc::from("image")),
                    }
                };
            }
            AddressKind::Frame => {
                return SiteTarget {
                    field: None,
                    is_static: false,
                    inner: 0,
                    runtime: None,
                    reason: Some(Arc::from("frame")),
                };
            }
            AddressKind::StackRegion => {
                return SiteTarget {
                    field: None,
                    is_static: false,
                    inner: 0,
                    runtime: None,
                    reason: Some(Arc::from("stack-region")),
                };
            }
            AddressKind::Indexed => {
                return SiteTarget {
                    field: None,
                    is_static: false,
                    inner: 0,
                    runtime: None,
                    reason: Some(Arc::from("indexed")),
                };
            }
            AddressKind::Unknown => {
                return SiteTarget {
                    field: None,
                    is_static: false,
                    inner: 0,
                    runtime: None,
                    reason: Some(Arc::from(format!(
                        "address:{}",
                        address.reason.as_deref().unwrap_or("unknown")
                    ))),
                };
            }
        }

        let owner = self.type_of(address.base);
        if owner.runtime == Some(RuntimeKind::StaticStorage)
            && let Some(holder) = &owner.subject
        {
            return match self.static_field_covering(holder, address.offset) {
                Some((binding, inner)) => SiteTarget {
                    field: Some(binding.key),
                    is_static: true,
                    inner,
                    runtime: None,
                    reason: None,
                },
                None => SiteTarget {
                    field: None,
                    is_static: false,
                    inner: 0,
                    runtime: None,
                    reason: Some(Arc::from("static-field-missing")),
                },
            };
        }

        if owner.runtime == Some(RuntimeKind::ValuePointer)
            && let Some(pointed) = &owner.subject
        {
            return match self.lookup.find_instance_field(
                pointed,
                address.offset,
                Some(&self.context),
            ) {
                Some(binding) => SiteTarget {
                    field: Some(binding.key),
                    is_static: false,
                    inner: 0,
                    runtime: None,
                    reason: None,
                },
                None => SiteTarget {
                    field: None,
                    is_static: false,
                    inner: 0,
                    runtime: None,
                    reason: Some(Arc::from("value-field-missing")),
                },
            };
        }

        if owner.runtime.is_some() {
            let member = self.runtime_member(&owner, address.offset, Some(address.base));
            return if member.is_known() {
                SiteTarget {
                    field: None,
                    is_static: false,
                    inner: 0,
                    runtime: Some(member),
                    reason: None,
                }
            } else {
                SiteTarget {
                    field: None,
                    is_static: false,
                    inner: 0,
                    runtime: None,
                    reason: Some(Arc::from(format!(
                        "runtime-member:{:?}+{}",
                        owner.runtime.unwrap(),
                        address.offset
                    ))),
                }
            };
        }

        let Some(ty) = owner.object() else {
            return SiteTarget {
                field: None,
                is_static: false,
                inner: 0,
                runtime: None,
                reason: Some(owner.reason.clone().unwrap_or_else(|| {
                    Arc::from(format!("base-not-object:{:?}", address.base.kind))
                })),
            };
        };

        match self
            .lookup
            .find_instance_field(&ty, address.offset, Some(&self.context))
        {
            Some(binding) => SiteTarget {
                field: Some(binding.key),
                is_static: false,
                inner: 0,
                runtime: None,
                reason: None,
            },
            None => SiteTarget {
                field: None,
                is_static: false,
                inner: 0,
                runtime: None,
                reason: Some(Arc::from("field-missing")),
            },
        }
    }

    /// 静态存储块里位移 `offset` 落在哪个静态字段上。
    pub(crate) fn static_field_covering(
        &self,
        holder: &TypeKey,
        offset: i64,
    ) -> Option<(InstanceFieldBinding, i64)> {
        let runtime = self.runtime.as_ref()?;
        if offset < 0 {
            return None;
        }

        if let Some(exact) = runtime.static_field_at(holder, offset, &self.context) {
            return Some((exact, 0));
        }

        // 往前找起点：值类型的静态字段占 [起点, 起点 + 体积)。
        let mut start = offset - 1;
        while start >= 0 && offset - start < 4096 {
            if let Some(before) = runtime.static_field_at(holder, start, &self.context) {
                return match &before.ty {
                    TypeConstraint::ManagedValue { ty: value_type, .. }
                        if self
                            .lookup
                            .unboxed_instance_size(value_type, Some(&self.context))
                            .is_some_and(|size| offset - start < size as i64) =>
                    {
                        Some((before, offset - start))
                    }
                    _ => None,
                };
            }
            start -= 1;
        }

        None
    }

    /// 按值的形参交的是不是地址：AAPCS64 B.4，大于 16 字节的非 HFA 复合类型由调用方拷贝一份。
    fn passed_by_address(&self, ty: &TypeConstraint) -> bool {
        let classifier = self.abi_classifier();
        let classified = classifier.map(|classifier| classifier.classify(ty));
        if let Some(classified) = &classified
            && classified.kind
                == khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Aggregate
            && !classified.is_homogeneous_floating_aggregate()
            && classified.size > 16
        {
            return true;
        }

        // 分类器对放不进寄存器的复合类型直接答「一枚指针」：按 metadata 的实例大小判，HFA 除外。
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return false;
        };
        classified.is_none_or(|classified| !classified.is_homogeneous_floating_aggregate())
            && !crate::semantics::semantic_resolvers::is_primitive_value_type(key)
            && self.lookup.is_value_type(key, Some(&self.context)) == Some(true)
            && self
                .lookup
                .unboxed_instance_size(key, Some(&self.context))
                .is_some_and(|size| size > 16)
    }

    fn frame_struct_field_at(&self, offset: i64, width: i32) -> Option<RootType> {
        if width <= 0 {
            return None;
        }

        let structs = self.frame_structs();
        for (base_offset, size, struct_type) in structs.iter() {
            if offset < *base_offset || offset + width as i64 > *base_offset + *size as i64 {
                continue;
            }

            if let Some(resolved) =
                self.resolve_unboxed_field_at(struct_type, offset - *base_offset, width, 0)
            {
                return Some(RootType::of(resolved));
            }
        }

        None
    }

    fn frame_structs(&self) -> Arc<[(i64, i32, TypeKey)]> {
        if let Some(cached) = self.state.borrow().frame_structs.clone() {
            return cached;
        }
        let built = self.collect_frame_structs();
        let arc: Arc<[(i64, i32, TypeKey)]> = Arc::from(built);
        self.state.borrow_mut().frame_structs = Some(arc.clone());
        arc
    }

    fn resolve_unboxed_field_at(
        &self,
        struct_type: &TypeKey,
        inner_offset: i64,
        width: i32,
        depth: i32,
    ) -> Option<TypeConstraint> {
        if depth > 4 || inner_offset < 0 {
            return None;
        }

        if let Some(exact) =
            self.lookup
                .find_instance_field(struct_type, inner_offset, Some(&self.context))
        {
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &exact.ty
                && let Some(nested_size) = self
                    .lookup
                    .unboxed_instance_size(nested, Some(&self.context))
                && nested_size > width
                && let Some(inner) = self.resolve_unboxed_field_at(nested, 0, width, depth + 1)
            {
                return Some(inner);
            }

            return if Self::field_matches_load_width(self, &exact.ty, width) {
                Some(exact.ty.clone())
            } else {
                None
            };
        }

        let fields = self
            .lookup
            .complete_unboxed_instance_fields(struct_type, Some(&self.context))?;
        for (field_offset, field) in &fields {
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &field.ty
                && inner_offset >= *field_offset
                && let Some(nested_size) = self
                    .lookup
                    .unboxed_instance_size(nested, Some(&self.context))
                && inner_offset + width as i64 <= *field_offset + nested_size as i64
            {
                return self.resolve_unboxed_field_at(
                    nested,
                    inner_offset - *field_offset,
                    width,
                    depth + 1,
                );
            }
        }

        None
    }

    fn field_matches_load_width(&self, field_type: &TypeConstraint, load_width: i32) -> bool {
        let pointer_size = self.pointer_size();
        match field_type {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => load_width == pointer_size,
            TypeConstraint::Float { width, .. } if *width > 0 => load_width == width / 8,
            TypeConstraint::Integer { width, .. } if *width > 0 => {
                load_width == std::cmp::max(1, (width + 7) / 8)
            }
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => {
                    load_width == std::cmp::max(1, (width + 7) / 8)
                }
                _ => load_width == 4,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => self
                .lookup
                .unboxed_instance_size(key, Some(&self.context))
                .is_some_and(|size| size == load_width),
            _ => false,
        }
    }

    fn collect_frame_structs(&self) -> Vec<(i64, i32, TypeKey)> {
        let Some(calls) = self.calls.as_ref() else {
            return Vec::new();
        };

        let mut raw: Vec<(i64, i32, TypeKey)> = Vec::new();
        for operation in self
            .facts
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.opcode != MachineOpcode::Call {
                continue;
            }
            let Some(slots) = self.slots_of(operation) else {
                continue;
            };
            let Some(target) = self.resolved_call_of(operation) else {
                continue;
            };
            if !target.can_rewrite() {
                continue;
            }
            let target = target.value;

            let count = std::cmp::min(operation.inputs.len(), slots.len());
            for input in 0..count {
                let addr = self
                    .facts
                    .classify(&self.facts.form_of(operation.inputs[input]));
                if addr.kind != AddressKind::Frame {
                    continue;
                }

                let mut struct_type: Option<TypeKey> = None;
                let mut size: i32 = 0;
                if slots[input].as_ref() == "x8"
                    && let Some(TypeConstraint::ManagedValue { ty: ret_type, .. }) =
                        &target.return_type
                    && let Some(ret_size) =
                        self.indirect_return_size(ret_type, target.return_type.as_ref().unwrap())
                    && ret_size > 0
                {
                    struct_type = Some(ret_type.clone());
                    size = ret_size;
                } else if target.receiver_input_index == Some(input as i32)
                    && self.lookup.is_value_type(
                        &target.method.as_ref().unwrap().declaring_type,
                        Some(&self.context),
                    ) == Some(true)
                    && let Some(decl_size) = self
                        .lookup
                        .unboxed_instance_size(
                            &target.method.as_ref().unwrap().declaring_type,
                            Some(&self.context),
                        )
                        .filter(|size| *size > 0)
                {
                    struct_type = Some(target.method.as_ref().unwrap().declaring_type.clone());
                    size = decl_size;
                } else if !target.argument_input_indices.is_empty()
                    && !target.parameter_types.is_empty()
                {
                    for i in 0..std::cmp::min(
                        target.argument_input_indices.len(),
                        target.parameter_types.len(),
                    ) {
                        if target.argument_input_indices[i] != input as i32 {
                            continue;
                        }

                        match &target.parameter_types[i] {
                            TypeConstraint::ManagedByRef {
                                ty: Some(by_ref_type),
                                ..
                            } if self.lookup.is_value_type(by_ref_type, Some(&self.context))
                                == Some(true) =>
                            {
                                if let Some(by_ref_size) = self
                                    .lookup
                                    .unboxed_instance_size(by_ref_type, Some(&self.context))
                                    .filter(|size| *size > 0)
                                {
                                    struct_type = Some(by_ref_type.clone());
                                    size = by_ref_size;
                                }
                            }
                            TypeConstraint::ManagedValue { ty: val_type, .. }
                                if self.passed_by_address(&target.parameter_types[i]) =>
                            {
                                if let Some(val_size) = self
                                    .lookup
                                    .unboxed_instance_size(val_type, Some(&self.context))
                                    .filter(|size| *size > 0)
                                {
                                    struct_type = Some(val_type.clone());
                                    size = val_size;
                                }
                            }
                            _ => {}
                        }

                        break;
                    }
                }

                if let Some(found) = struct_type
                    && size > 0
                {
                    raw.push((addr.offset, size, found));
                }
            }
        }

        if raw.is_empty() {
            return Vec::new();
        }

        // 去重并剔除被不同值类型重叠复用的冲突区间（栈着色保护）。
        let mut unique: Vec<(i64, i32, TypeKey)> = Vec::new();
        for item in &raw {
            if !unique.iter().any(|existing| {
                existing.0 == item.0
                    && existing.1 == item.1
                    && access_path_facts::same_type(Some(&existing.2), Some(&item.2))
            }) {
                unique.push(item.clone());
            }
        }

        let mut safe: Vec<(i64, i32, TypeKey)> = Vec::new();
        for item in &unique {
            let end = item.0 + item.1 as i64;
            let conflicts = unique.iter().any(|other| {
                other.0 < end
                    && item.0 < other.0 + other.1 as i64
                    && !(other.0 == item.0
                        && other.1 == item.1
                        && access_path_facts::same_type(Some(&other.2), Some(&item.2)))
            });
            if !conflicts {
                safe.push(item.clone());
            }
        }

        safe
    }

    /// 入口栈上 `[入口 sp + offset, +size)` 落在哪个栈传形参的家里。
    pub(crate) fn stack_home_covering(
        &self,
        offset: i64,
        size: i32,
    ) -> Option<(SemanticParameterModel, i64, i32, bool)> {
        if offset < 0 || size <= 0 {
            return None;
        }

        let homes = self.stack_homes();
        for home in homes.iter() {
            if offset >= home.1 && offset + size as i64 <= home.1 + home.2 as i64 {
                return self
                    .model
                    .parameters
                    .iter()
                    .find(|parameter| parameter.index == home.0)
                    .map(|parameter| (parameter.clone(), offset - home.1, home.2, home.3));
            }
        }

        None
    }

    fn stack_homes(&self) -> Arc<[(i32, i64, i32, bool)]> {
        if let Some(cached) = self.state.borrow().stack_homes.clone() {
            return cached;
        }
        let parameters: Vec<(i32, String, TypeConstraint)> = self
            .model
            .parameters
            .iter()
            .filter(|parameter| parameter.index >= 0)
            .cloned()
            .map(|parameter| {
                (
                    parameter.index,
                    parameter.name.to_string(),
                    parameter.ty.clone(),
                )
            })
            .collect();
        let mut sorted = parameters;
        sorted.sort_by_key(|parameter| parameter.0);
        let homes = IncomingStackArgumentFolding::stack_locations(
            self.model.is_static,
            &self.model.return_type,
            &sorted,
            self.abi_classifier(),
        );
        let arc: Arc<[(i32, i64, i32, bool)]> = Arc::from(homes);
        self.state.borrow_mut().stack_homes = Some(arc.clone());
        arc
    }

    fn trace_effects() -> bool {
        crate::cached_env!("IL2CPP_TRACE_FRAMEMODEL") == Some("1")
    }

    /// 一次调用的第 `input` 个输入是帧地址时，这次调用对那段帧做了什么。
    pub(crate) fn frame_effect(
        &self,
        call: &SsaOperation,
        input: i32,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        let slots = self.slots_of(call)?;
        if input < 0 || input as usize >= slots.len() {
            return None;
        }

        // 运行时 helper（按被调地址认定的 libil2cpp 函数）。
        if let Some(helper) = self.helper_of_call(call)
        {
            let effect = self.helper_frame_effect(call, &helper, &slots, input);
            if Self::trace_effects() {
                eprintln!(
                    "[frame-model-callee] 0x{:X} {} helper {} → {}",
                    OriginFacts::call_address(call).unwrap_or(0),
                    slots[input as usize],
                    helper.display_name(),
                    effect
                        .map(|known| format!("{:?}/{}", known.0, known.1))
                        .unwrap_or_else(|| "说不出".to_string())
                );
            }
            return effect;
        }

        // 经 MethodInfo 的 invoker 调用。
        if let Some((invoker, invoked)) = self.invoker_of(call) {
            let protocol = self.invoker_effect(&slots[input as usize], invoker, invoked.as_ref());
            if Self::trace_effects() {
                let invoked_name = invoked
                    .as_ref()
                    .map(|method| method.name.to_string())
                    .unwrap_or_else(|| "?".to_string());
                eprintln!(
                    "[frame-model-callee] 0x{:X} {} invoker {} → {}",
                    OriginFacts::call_address(call).unwrap_or(0),
                    slots[input as usize],
                    invoked_name,
                    protocol
                        .map(|known| format!(
                            "{:?}/{}",
                            known.0,
                            if known.1 == super::frame_contents::UNKNOWN_EXTENT {
                                "往上".to_string()
                            } else {
                                known.1.to_string()
                            }
                        ))
                        .unwrap_or_else(|| "说不出".to_string())
                );
            }
            return protocol;
        }

        let resolved = self.resolved_call_of(call);
        if Self::trace_effects() {
            let returned = resolved
                .as_ref()
                .and_then(|fact| fact.value.return_type.as_ref());
            let through = if resolved.is_none()
                && let Some(target_input) = CallSlots::target_input(call)
            {
                let target_form = self.facts.form_of(call.inputs[target_input as usize]);
                let mut text = format!("；目标 = {}", self.facts.describe(&target_form, 4));
                if let Some((target_root, _)) = target_form.try_single_root()
                    && let Some(target_site) = self.facts.load_of(target_root.value)
                {
                    let classified = self.facts.classify(&target_site.address);
                    if classified.kind == AddressKind::Rooted {
                        text.push_str(&format!(
                            "（{} + {}）",
                            self.type_of(classified.base),
                            classified.offset
                        ));
                    }
                }
                text
            } else {
                String::new()
            };
            eprintln!(
                "[frame-model-callee] 0x{:X} {} {}{}",
                OriginFacts::call_address(call).unwrap_or(0),
                slots[input as usize],
                match &resolved {
                    None => "目标没解出".to_string(),
                    Some(fact) => format!(
                        "{} 可改写={} 返回={}",
                        fact.value.display_name,
                        fact.can_rewrite(),
                        returned
                            .map(semantic_dump::type_name)
                            .unwrap_or_else(|| "?".to_string())
                    ),
                },
                match returned {
                    Some(TypeConstraint::ManagedValue { ty: key, .. }) => {
                        let managed = TypeConstraint::ManagedValue {
                            ty: key.clone(),
                            evidence: EvidenceSet::empty(),
                        };
                        format!(
                            " 经内存返回的大小={}",
                            self.indirect_return_size(key, &managed)
                                .map(|size| size.to_string())
                                .unwrap_or_else(|| "否".to_string())
                        )
                    }
                    _ => String::new(),
                }
            );
            let _ = through;
        }

        let Some(target) = resolved
            .filter(|fact| fact.can_rewrite())
            .map(|fact| fact.value)
        else {
            return self.indirect_dispatch_frame_effect(call, &slots[input as usize], offset);
        };

        if slots[input as usize].as_ref() == "x8" {
            return match &target.return_type {
                Some(TypeConstraint::ManagedValue { ty: key, .. }) => self
                    .indirect_return_size(key, target.return_type.as_ref().unwrap())
                    .map(|size| (FrameCallEffect::Defines, size)),
                _ => None,
            };
        }

        // 值类型实例方法的 this：指向接收者那颗值的托管指针。
        if target.receiver_input_index == Some(input)
            && let Some(direct_method) = &target.method
        {
            let declaring = &direct_method.declaring_type;
            if self.lookup.is_value_type(declaring, Some(&self.context)) == Some(true)
                && let Some(own) = self
                    .lookup
                    .unboxed_instance_size(declaring, Some(&self.context))
                    .filter(|size| *size > 0)
            {
                return if self.call_may_retain_by_ref_address(
                    Some(declaring),
                    target.return_type.as_ref(),
                    &target.parameter_types,
                ) {
                    None
                } else {
                    Some((FrameCallEffect::MayWrite, own))
                };
            }

            if let Some(fake_box) = self.fake_box_receiver_effect(call, direct_method, offset) {
                return Some(fake_box);
            }
        }

        for index in 0..target.argument_input_indices.len() {
            if target.argument_input_indices[index] != input
                || target.parameter_types.is_empty()
                || index >= target.parameter_types.len()
            {
                continue;
            }

            if Self::trace_effects() {
                eprintln!(
                    "[frame-model-callee] 0x{:X} {} 形参 {} = {}{}",
                    OriginFacts::call_address(call).unwrap_or(0),
                    slots[input as usize],
                    index,
                    semantic_dump::type_name(&target.parameter_types[index]),
                    match &target.parameter_types[index] {
                        TypeConstraint::ManagedByRef {
                            ty: Some(traced), ..
                        } => format!(
                            "（被指 {}:{}:{} 实参 {}，值类型={}，占 {}）",
                            traced.assembly,
                            traced.namespace,
                            traced.name,
                            traced.generic_arguments.len(),
                            self.lookup
                                .is_value_type(traced, Some(&self.context))
                                .map(|value| value.to_string())
                                .unwrap_or_else(|| "?".to_string()),
                            self.storage_size_of
                                .as_ref()
                                .and_then(|storage| storage(traced))
                                .map(|size| size.to_string())
                                .unwrap_or_else(|| "?".to_string())
                        ),
                        TypeConstraint::ManagedByRef {
                            erased_reference: true,
                            ..
                        } => {
                            "（被指是某个引用）".to_string()
                        }
                        _ => String::new(),
                    }
                );
            }

            match &target.parameter_types[index] {
                TypeConstraint::ManagedValue { ty: passed, .. }
                    if self.passed_by_address(&target.parameter_types[index]) =>
                {
                    return self
                        .lookup
                        .unboxed_instance_size(passed, Some(&self.context))
                        .filter(|bytes| *bytes > 0)
                        .map(|bytes| (FrameCallEffect::Reads, bytes));
                }
                TypeConstraint::ManagedByRef { .. } => {
                    // 若调用返回 ref / ref struct、IntPtr、具有 out ref 形参或正在构造/调用 ref struct，
                    // 该帧地址会被保存流出，绝不能视作非逃逸借用！
                    if self.call_may_retain_by_ref_address(
                        target.method.as_ref().map(|method| &method.declaring_type),
                        target.return_type.as_ref(),
                        &target.parameter_types,
                    ) {
                        return None;
                    }

                    return self.by_reference(&target.parameter_types[index]);
                }
                _ => {}
            }
        }

        None
    }

    /// 这次间接调用的目标是不是某个 `MethodInfo` 的 `invoker_method`。
    fn invoker_of(
        &self,
        call: &SsaOperation,
    ) -> Option<(MethodInfoInvokeLayout, Option<MethodKey>)> {
        let layout = self
            .runtime
            .as_ref()
            .and_then(|runtime| runtime.runtime_layout())
            .and_then(|layout| layout.method_info_invoke)?;

        // 建基础帧的第一遍：按假设答（见 BuildFrame）。
        if let Some(assumed) = self.state.borrow().assumed_invokers.clone() {
            return assumed
                .get(&operation_key(call))
                .map(|known| (layout, known.clone()));
        }

        let (holder, member) =
            self.member_read(call.inputs[CallSlots::target_input(call)? as usize])?;
        if member != layout.invoker_method {
            return None;
        }
        let holder_type = self.type_of(holder);
        if matches!(
            holder_type.runtime,
            Some(RuntimeKind::Method | RuntimeKind::VirtualMethod)
        ) {
            Some((layout, holder_type.method.clone()))
        } else {
            None
        }
    }

    /// 这颗值是从「某个根 + 位移」那一格整颗读出来的：给出那个根与位移。
    pub(crate) fn member_read(&self, value: SsaValueId) -> Option<(OriginRoot, i64)> {
        let (pointer, displacement) = self.facts.form_of(value).try_single_root()?;
        if displacement != 0 || pointer.kind != OriginRootKind::Memory {
            return None;
        }
        let site = self.facts.load_of(pointer.value)?;
        let classified = self.classify(&site.address);
        if classified.kind != AddressKind::Rooted {
            return None;
        }
        Some((
            classified.base,
            classified.offset + Self::lane_offset(&site, pointer.value),
        ))
    }

    pub(crate) fn lane_offset(site: &MemorySite, value: SsaValueId) -> i64 {
        if site.values.len() > 1
            && let Some(position) = site.values.iter().position(|candidate| *candidate == value)
            && position > 0
        {
            position as i64 * (site.size / site.values.len() as i32) as i64
        } else {
            0
        }
    }

    /// 这次间接调用走的是 invoker 协议、被调方法也认出来了：给出那个方法，以及它是不是从接收者的虚表槽里取的。
    pub(crate) fn invoked_method(&self, call: &SsaOperation) -> Option<(MethodKey, bool)> {
        let (layout, method) = self.invoker_of(call)?;
        let invoked = method?;
        if !layout.has_return_pointer() {
            return None;
        }

        let virtual_method = CallSlots::target_input(call)
            .and_then(|target| self.member_read(call.inputs[target as usize]))
            .is_some_and(|(holder, _)| {
                self.type_of(holder).runtime == Some(RuntimeKind::VirtualMethod)
            });
        Some((invoked, virtual_method))
    }

    /// invoker 协议里那几个指针实参被怎么用。
    fn invoker_effect(
        &self,
        slot: &str,
        layout: MethodInfoInvokeLayout,
        method: Option<&MethodKey>,
    ) -> Option<(FrameCallEffect, i32)> {
        let ptr_bytes = self.pointer_size();
        match self.int_arg_slot_index(slot) {
            Some(3) => {
                let parameters = method.and_then(|method| self.method_parameter_types(method));
                match parameters {
                    Some(parameters) => {
                        if parameters.is_empty() {
                            Some((FrameCallEffect::Reads, ptr_bytes))
                        } else {
                            Some((
                                FrameCallEffect::ReadsPointers,
                                ptr_bytes * parameters.len() as i32,
                            ))
                        }
                    }
                    None => {
                        if self.state.borrow().optimistic_invokers {
                            Some((FrameCallEffect::ReadsPointers, ptr_bytes * OPTIMISTIC_ARGUMENTS))
                        } else {
                            Some((
                                FrameCallEffect::Reads,
                                super::frame_contents::UNKNOWN_EXTENT,
                            ))
                        }
                    }
                }
            }
            Some(4) if layout.has_return_pointer() => {
                let size = match method {
                    Some(method) => self.return_bytes(self.method_return_type(method).as_ref()),
                    None => {
                        if self.state.borrow().optimistic_invokers {
                            ptr_bytes
                        } else {
                            super::frame_contents::UNKNOWN_EXTENT
                        }
                    }
                };
                Some((FrameCallEffect::MayWrite, size))
            }
            Some(2) => {
                let size = method
                    .and_then(|method| {
                        let declaring = &method.declaring_type;
                        if self.lookup.is_value_type(declaring, Some(&self.context)) == Some(true) {
                            self.lookup
                                .unboxed_instance_size(declaring, Some(&self.context))
                                .filter(|size| *size > 0)
                        } else {
                            None
                        }
                    })
                    .unwrap_or(super::frame_contents::UNKNOWN_EXTENT);
                Some((FrameCallEffect::MayWrite, size))
            }
            _ => None,
        }
    }

    fn method_parameter_types(&self, method: &MethodKey) -> Option<Arc<[TypeConstraint]>> {
        self.lookup
            .method_parameter_types(method)
            .or_else(|| self.lookup.method_parameter_types_in_scope(method))
    }

    fn method_return_type(&self, method: &MethodKey) -> Option<TypeConstraint> {
        self.lookup
            .method_return_type(method)
            .or_else(|| self.lookup.method_return_type_in_scope(method))
    }

    /// invoker 的 args 那一列里第 `offset` / 8 格的指针被怎么用。
    pub(crate) fn invoker_argument(
        &self,
        call: &SsaOperation,
        input: i32,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        let slots = self.slots_of(call)?;
        if input < 0
            || input as usize >= slots.len()
            || self.int_arg_slot_index(&slots[input as usize]) != Some(3)
        {
            return None;
        }
        let ptr_bytes = self.pointer_size() as i64;
        let (_, invoked) = self.invoker_of(call)?;

        let Some(method) = invoked else {
            return if self.state.borrow().optimistic_invokers {
                Some((FrameCallEffect::Reads, ptr_bytes as i32))
            } else {
                None
            };
        };

        let parameters = self.method_parameter_types(&method)?;
        if offset < 0 || offset % ptr_bytes != 0 || (offset / ptr_bytes) as usize >= parameters.len()
        {
            return None;
        }

        let parameter = &parameters[(offset / ptr_bytes) as usize];
        match parameter {
            TypeConstraint::ManagedByRef { .. } => {
                let returned = self.method_return_type(&method);
                if self.return_bytes(returned.as_ref()) == super::frame_contents::UNKNOWN_EXTENT
                    || matches!(
                        returned,
                        Some(
                            TypeConstraint::ManagedByRef { .. }
                                | TypeConstraint::NativePointer { .. }
                                | TypeConstraint::Integer { width: 64, .. }
                        )
                    )
                    || self.call_may_retain_by_ref_address(
                        Some(&method.declaring_type),
                        returned.as_ref(),
                        &parameters,
                    )
                {
                    return None;
                }

                let (effect, size) = self.by_reference(parameter)?;
                if size == super::frame_contents::UNKNOWN_EXTENT {
                    None
                } else {
                    Some((effect, size))
                }
            }
            TypeConstraint::Integer { width, .. } => {
                Some((FrameCallEffect::Reads, std::cmp::max(1, (width + 7) / 8)))
            }
            TypeConstraint::Float { width, .. } => Some((FrameCallEffect::Reads, width / 8)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => {
                    Some((FrameCallEffect::Reads, std::cmp::max(1, (width + 7) / 8)))
                }
                _ => None,
            },
            TypeConstraint::ManagedValue { ty: passed, .. } => {
                if self.lookup.is_value_type(passed, Some(&self.context)) == Some(true)
                    && let Some(bytes) = self
                        .lookup
                        .unboxed_instance_size(passed, Some(&self.context))
                        .filter(|bytes| *bytes > 0)
                {
                    Some((FrameCallEffect::Reads, bytes))
                } else {
                    None
                }
            }
            // 引用类型：格里是引用本身；类型形参落在静态帧上的只能是装着引用的那一格。
            TypeConstraint::ManagedReference { .. } => {
                Some((FrameCallEffect::Reads, self.pointer_size()))
            }
            _ => None,
        }
    }

    /// 返回值写进 ret 的字节数。
    fn return_bytes(&self, returned: Option<&TypeConstraint>) -> i32 {
        match returned {
            Some(TypeConstraint::Integer { width, .. }) => std::cmp::max(1, (width + 7) / 8),
            Some(TypeConstraint::Float { width, .. }) => width / 8,
            Some(TypeConstraint::Enum { underlying, .. }) => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => std::cmp::max(1, (width + 7) / 8),
                _ => super::frame_contents::UNKNOWN_EXTENT,
            },
            Some(
                TypeConstraint::ManagedReference { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::ManagedByRef { .. },
            ) => self.pointer_size(),
            Some(TypeConstraint::ManagedValue { ty, .. })
                if self.lookup.is_value_type(ty, Some(&self.context)) == Some(true) =>
            {
                self.lookup
                    .unboxed_instance_size(ty, Some(&self.context))
                    .filter(|size| *size > 0)
                    .unwrap_or(super::frame_contents::UNKNOWN_EXTENT)
            }
            _ => super::frame_contents::UNKNOWN_EXTENT,
        }
    }

    /// 运行时 helper 拿到帧地址时对它做什么。
    fn helper_frame_effect(
        &self,
        call: &SsaOperation,
        helper: &HelperIdentity,
        slots: &[Arc<str>],
        input: i32,
    ) -> Option<(FrameCallEffect, i32)> {
        // 规范实参 → 调用点的第几个实参（通用寄存器 x0、x1……）。
        let canonical = |position: i32| -> Option<i32> {
            let site = if helper.argument_map.is_empty() {
                position
            } else if (position as usize) < helper.argument_map.len() {
                helper.argument_map[position as usize]
            } else {
                -1
            };
            if !(0..=7).contains(&site) {
                return None;
            }
            let name = format!("x{}", site);
            slots
                .iter()
                .position(|slot| slot.as_ref() == name)
                .filter(|index| *index < call.inputs.len())
                .map(|index| index as i32)
        };

        match helper.operation {
            RuntimeOperation::Box if canonical(1) == Some(input) => {
                let klass_input = canonical(0)?;
                let form = self.facts.form_of(call.inputs[klass_input as usize]);
                let (root, offset) = form.try_single_root()?;
                if offset != 0 {
                    return None;
                }
                let root_type = self.type_of(root);
                if root_type.runtime != Some(RuntimeKind::Klass) {
                    return None;
                }
                let boxed = root_type.subject?;

                // vm/Object.cpp：类不是值类型时 Box 只把 data 里那一枚引用读出来交回。
                match self.is_reference_here(&boxed) {
                    Some(false) => self
                        .lookup
                        .unboxed_instance_size(&boxed, Some(&self.context))
                        .filter(|size| *size > 0)
                        .map(|size| (FrameCallEffect::Reads, size)),
                    Some(true) => Some((
                        FrameCallEffect::Reads,
                        self.runtime
                            .as_ref()
                            .and_then(|runtime| runtime.runtime_layout())
                            .map(|layout| layout.pointer_size as i32)
                            .unwrap_or(8),
                    )),
                    None => None,
                }
            }
            RuntimeOperation::WriteBarrier => {
                let destination = if helper.argument_map.is_empty() {
                    0
                } else {
                    helper
                        .argument_map
                        .iter()
                        .position(|mapped| *mapped == 0)
                        .map(|position| position as i32)
                        .unwrap_or(-1)
                };
                // 规范实参 0 是 dest。
                if canonical(0) == Some(input)
                    || (destination >= 0 && canonical(destination) == Some(input))
                {
                    Some((FrameCallEffect::Reads, 8))
                } else {
                    None
                }
            }
            RuntimeOperation::CompareExchange | RuntimeOperation::Exchange
                if canonical(0) == Some(input) =>
            {
                Some((FrameCallEffect::MayWrite, 8))
            }
            _ => None,
        }
    }

    /// 间接调用的目标是一颗认得出的 `MethodInfo` 的 `methodPointer`：给出那个方法。
    pub(crate) fn called_method_pointer(
        &self,
        call: &SsaOperation,
    ) -> Option<(MethodKey, Option<i32>)> {
        let layout = self
            .runtime
            .as_ref()
            .and_then(|runtime| runtime.runtime_layout())
            .and_then(|layout| layout.method_info_invoke)?;
        let target = CallSlots::target_input(call)?;
        let (holder, member) = self.member_read(call.inputs[target as usize])?;
        if member != layout.method_pointer {
            return None;
        }
        let holder_type = self.type_of(holder);
        if holder_type.runtime != Some(RuntimeKind::Method) {
            return None;
        }
        let invoked = holder_type.method.clone()?;

        let mut register: Option<i32> = None;
        if let Some(slots) = self.slots_of(call) {
            for index in 0..std::cmp::min(slots.len(), call.inputs.len()) {
                let slot = &slots[index];
                // 同一个 MethodInfo 不一定是同一次读出来的：按定性比。
                if slot.len() == 2
                    && slot.as_bytes()[0] == b'x'
                    && (b'0'..=b'7').contains(&slot.as_bytes()[1])
                {
                    let form = self.through(&self.facts.form_of(call.inputs[index]));
                    if let Some((passed, offset)) = form.try_single_root()
                        && offset == 0
                        && (passed == holder
                            || self.type_of(passed).method.as_ref() == Some(&invoked)
                                && self.type_of(passed).runtime == Some(RuntimeKind::Method))
                    {
                        register = Some((slot.as_bytes()[1] - b'0') as i32);
                    }
                }
            }
        }

        Some((invoked, register))
    }

    fn called_through_method_info(&self, call: &SsaOperation) -> Option<MethodKey> {
        self.called_method_pointer(call).map(|(method, _)| method)
    }

    /// 目标地址未编入方法表（共享泛型副本）的直接 `bl` 调用：隐藏 `MethodInfo*` 的位置核对。
    fn called_direct_with_method_info(&self, call: &SsaOperation) -> Option<(MethodKey, i32)> {
        if !matches!(call.opcode, MachineOpcode::Call | MachineOpcode::TailCall)
            || CallSlots::direct_target(call).is_none()
            || self.helper_of_call(call).is_some()
            || self.resolved_call_of(call)
                .is_some_and(|fact| fact.can_rewrite())
        {
            return None;
        }
        let slots = self.slots_of(call)?;

        let mut found: Option<(MethodKey, i32)> = None;
        for index in 0..std::cmp::min(slots.len(), call.inputs.len()) {
            let slot = &slots[index];
            if slot.len() != 2
                || slot.as_bytes()[0] != b'x'
                || !(b'0'..=b'7').contains(&slot.as_bytes()[1])
            {
                continue;
            }

            let form = self.through(&self.facts.form_of(call.inputs[index]));
            let Some((passed, offset)) = form.try_single_root() else {
                continue;
            };
            if offset != 0 || passed.kind == OriginRootKind::Entry {
                continue;
            }
            let passed_type = self.type_of(passed);
            if passed_type.runtime != Some(RuntimeKind::Method) {
                continue;
            }
            let Some(invoked) = passed_type.method.clone() else {
                continue;
            };

            if found.is_some() {
                return None;
            }

            found = Some((invoked, (slot.as_bytes()[1] - b'0') as i32));
        }

        found.filter(|(_, method_register)| *method_register >= 1)
    }

    /// helper 的类实参在调用点上是一颗认得出所指的 `Il2CppClass*` 时，给出那个类。
    fn helper_class_argument(
        &self,
        call: &SsaOperation,
        helper: &HelperIdentity,
    ) -> Option<TypeKey> {
        let position: i32 = if helper.operation == RuntimeOperation::ObjectNew {
            0
        } else {
            1
        };
        let register = if helper.argument_map.is_empty() {
            position
        } else if (position as usize) < helper.argument_map.len() {
            helper.argument_map[position as usize]
        } else {
            -1
        };
        if !(0..=7).contains(&register) {
            return None;
        }
        let slots = self.slots_of(call)?;
        let name = format!("x{}", register);
        let index = slots.iter().position(|slot| slot.as_ref() == name)?;
        if index >= call.inputs.len() {
            return None;
        }
        let (root, offset) = self.facts.form_of(call.inputs[index]).try_single_root()?;
        if offset != 0 {
            return None;
        }
        let root_type = self.type_of(root);
        if root_type.runtime == Some(RuntimeKind::Klass) {
            root_type.subject.clone()
        } else {
            None
        }
    }

    /// 一个类型在这份方法体里是不是引用。
    fn is_reference_here(&self, ty: &TypeKey) -> Option<bool> {
        match self.lookup.is_value_type(ty, Some(&self.context)) {
            Some(true) => Some(false),
            Some(false) => Some(true),
            None => self.reference_shape_of.as_ref().and_then(|shape| shape(ty)),
        }
    }

    fn call_may_retain_by_ref_address(
        &self,
        declaring_type: Option<&TypeKey>,
        return_type: Option<&TypeConstraint>,
        parameter_types: &[TypeConstraint],
    ) -> bool {
        if Self::is_pointer_or_by_ref_like_carrier(return_type, self) {
            return true;
        }

        if declaring_type.is_some_and(|owner| self.is_by_ref_like_type(owner)) {
            return true;
        }

        for param in parameter_types {
            if let TypeConstraint::ManagedByRef {
                ty: Some(pointee), ..
            } = param
                && (self.is_by_ref_like_type(pointee)
                    || (pointee.namespace.as_ref() == "System"
                        && matches!(pointee.name.as_ref(), "IntPtr" | "UIntPtr")))
            {
                return true;
            }
        }

        false
    }

    fn is_pointer_or_by_ref_like_carrier(
        ty: Option<&TypeConstraint>,
        shared: &OriginTypesShared,
    ) -> bool {
        match ty {
            Some(TypeConstraint::ManagedByRef { .. } | TypeConstraint::NativePointer { .. }) => {
                true
            }
            Some(TypeConstraint::ManagedValue { ty: key, .. }) => {
                shared.is_by_ref_like_type(key)
                    || (key.namespace.as_ref() == "System"
                        && matches!(key.name.as_ref(), "IntPtr" | "UIntPtr"))
            }
            _ => false,
        }
    }

    fn is_by_ref_like_type(&self, key: &TypeKey) -> bool {
        self.lookup.is_by_ref_like(key) == Some(true)
            || (key.namespace.as_ref() == "System"
                && (matches!(
                    key.name.as_ref(),
                    "Span`1"
                        | "ReadOnlySpan`1"
                        | "TypedReference"
                        | "ArgIterator"
                        | "RuntimeArgumentHandle"
                ) || key.name.starts_with("Span<")
                    || key.name.starts_with("ReadOnlySpan<")))
    }

    fn by_reference(&self, parameter: &TypeConstraint) -> Option<(FrameCallEffect, i32)> {
        let TypeConstraint::ManagedByRef {
            ty: pointee,
            erased_reference,
            ..
        } = parameter
        else {
            return None;
        };
        let Some(pointee) = pointee else {
            // 类擦掉了但确定是引用：那一格就是一枚指针。
            return Some((
                FrameCallEffect::MayWrite,
                if *erased_reference {
                    self.runtime
                        .as_ref()
                        .and_then(|runtime| runtime.runtime_layout())
                        .map(|layout| layout.pointer_size as i32)
                        .unwrap_or(8)
                } else {
                    super::frame_contents::UNKNOWN_EXTENT
                },
            ));
        };

        match self.lookup.is_value_type(pointee, Some(&self.context)) {
            Some(true) => self
                .lookup
                .unboxed_instance_size(pointee, Some(&self.context))
                .filter(|size| *size > 0)
                .map(|size| (FrameCallEffect::MayWrite, size))
                .or_else(|| {
                    Some((
                        FrameCallEffect::MayWrite,
                        super::frame_contents::UNKNOWN_EXTENT,
                    ))
                }),
            Some(false) => Some((FrameCallEffect::MayWrite, 8)),
            None => Some((
                FrameCallEffect::MayWrite,
                self.storage_size_of
                    .as_ref()
                    .and_then(|storage| storage(pointee))
                    .filter(|bytes| *bytes > 0)
                    .unwrap_or(super::frame_contents::UNKNOWN_EXTENT),
            )),
        }
    }

    /// 这次调用是 memcpy / memmove / memset（按导入名认）。
    pub(crate) fn memory_call(&self, call: &SsaOperation) -> Option<FrameMemoryCall> {
        let name = self
            .import_of
            .as_ref()
            .and_then(|import_of| import_of(call))?;
        if !matches!(
            name.as_ref(),
            "memcpy" | "memmove" | "memset" | "__memcpy_chk" | "__memmove_chk" | "__memset_chk"
        ) {
            return None;
        }
        let slots = self.slots_of(call)?;
        let destination = slots.iter().position(|slot| slot.as_ref() == "x0")? as i32;
        let source = slots.iter().position(|slot| slot.as_ref() == "x1")? as i32;
        let count = slots.iter().position(|slot| slot.as_ref() == "x2")? as i32;
        if std::cmp::max(destination, std::cmp::max(source, count)) as usize >= call.inputs.len() {
            return None;
        }

        // 字节数常在序言里算好存进帧格、用的时候读回：不是字面常数时把那个输入交给帧内容。
        let form = self.facts.form_of(call.inputs[count as usize]);
        let bytes =
            if form.is_constant() && form.constant() >= 0 && form.constant() <= i32::MAX as i64 {
                Some(form.constant())
            } else {
                None
            };
        Some(FrameMemoryCall::new(
            name.contains("memset"),
            destination,
            source,
            bytes,
            count,
        ))
    }

    /// 返回值经内存返回（x8 指着结果缓冲）时它占多少字节。
    pub(crate) fn indirect_return_size(
        &self,
        key: &TypeKey,
        returned: &TypeConstraint,
    ) -> Option<i32> {
        let layout = self
            .abi_classifier()
            .and_then(|abi| abi.try_classify_value_type_return(returned))?;
        if !is_indirect_structure_return(Some(&layout)) || layout.size <= 16 {
            return None;
        }

        if self
            .lookup
            .unboxed_instance_size(key, Some(&self.context))
            .is_some_and(|size| size == layout.size)
        {
            Some(layout.size)
        } else {
            None
        }
    }

    /// 调用的第 `input` 个输入不是它的实参。
    pub(crate) fn is_not_passed(&self, call: &SsaOperation, input: i32) -> bool {
        if let Some(passed) =
            super::super::constant_folding::ssa_attribute(call, "passed-registers")
        {
            return self.slots_of(call).is_some_and(|layout| {
                input >= 0
                    && (input as usize) < layout.len()
                    && !passed
                        .split(',')
                        .any(|name| name.trim() == layout[input as usize].as_ref())
            });
        }

        self.is_not_read_by_target(call, input)
            || self.is_residue_at_unwinding(call, input)
            || self.is_not_passed_to_indirect_dispatch(call, input)
    }

    fn is_residue_at_unwinding(&self, call: &SsaOperation, input: i32) -> bool {
        self.helper_of_call(call).is_some_and(|helper| {
            matches!(
                Some(helper.operation),
                Some(
                    RuntimeOperation::UnwindResume
                        | RuntimeOperation::Terminate
                        | RuntimeOperation::Throw
                )
            )
        }) && !self.is_real_argument(call, input)
    }

    fn is_not_read_by_target(&self, call: &SsaOperation, input: i32) -> bool {
        let Some(entry_uses) = self.entry_uses.as_ref() else {
            return false;
        };
        let Some(target) = CallSlots::direct_target(call) else {
            return false;
        };
        let Some(slots) = self.slots_of(call) else {
            return false;
        };
        if input < 0 || input as usize >= slots.len() {
            return false;
        }
        entry_uses
            .entry_use(target)
            .is_some_and(|use_slots| !use_slots.reads(&slots[input as usize]))
    }

    /// 一次调用的栈传实参占出参区多少字节。
    pub(crate) fn stack_argument_bytes(&self, call: &SsaOperation) -> Option<i32> {
        let (is_static, return_type, parameter_types): (
            bool,
            TypeConstraint,
            Arc<[TypeConstraint]>,
        ) = if let Some(target) = self.resolved_call_of(call)
            .filter(|fact| fact.can_rewrite())
            .map(|fact| fact.value)
            && target.return_type.is_some()
            && !matches!(
                target.return_type,
                Some(TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. })
            )
            && !target.parameter_types.is_empty()
            && !target.parameter_types.iter().any(|ty| {
                matches!(
                    ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            }) {
            (
                target.receiver_input_index.is_none(),
                target.return_type.clone().unwrap(),
                target.parameter_types.clone(),
            )
        } else if let Some((_, indirect_static, indirect_return, indirect_parameters)) =
            self.cached_indirect_dispatch_signature(call)
        {
            (indirect_static, indirect_return, indirect_parameters)
        } else {
            // 签名答不出、地址是定的（原生函数）：它读不读自己入口栈上的实参区，它的机器码说了算。
            return if self.entry_stack.is_some()
                && let Some(native) = CallSlots::direct_target(call)
                && !self.entry_stack.as_ref().unwrap().reads_incoming(
                    native,
                    0,
                    INCOMING_ARGUMENT_WINDOW,
                ) {
                Some(0)
            } else {
                None
            };
        };

        let parameters: Vec<(i32, String, TypeConstraint)> = parameter_types
            .iter()
            .enumerate()
            .map(|(index, ty)| (index as i32, format!("p{}", index), ty.clone()))
            .collect();
        let homes = IncomingStackArgumentFolding::stack_locations(
            is_static,
            &return_type,
            &parameters,
            self.abi_classifier(),
        );
        if !homes.is_empty() {
            let max_end = homes
                .iter()
                .map(|home| home.1 + home.2 as i64)
                .max()
                .unwrap_or(0);
            return Some(max_end as i32 + 16);
        }

        // 空表有两种：确实没有栈传形参，或排不出来。只有每个形参都各占一颗寄存器时，才说得死出参区是空的。
        let single = parameter_types.iter().all(|ty| {
            matches!(
                ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::NativePointer { .. }
            )
        });
        if single && parameter_types.len() + (if is_static { 0 } else { 1 }) + 2 <= 8 {
            Some(0)
        } else {
            None
        }
    }

    /// 帧内容，调用的签名另由语义层此刻已解出的调用结点补充。每次按给的事实重算，不缓存。
    pub(crate) fn frame_with(
        &self,
        resolved: Arc<dyn Fn(&SsaOperation) -> Option<khymics_core::ir::SemanticExpression> + 'static>,
    ) -> FrameContents<'static> {
        let shared = self
            .self_arc()
            .expect("shared constructed via OriginTypes::new");
        let resolved_for_effects = resolved.clone();
        let callbacks = FrameCallbacks {
            call_effects: Some(Arc::new(move |call, input, offset| {
                shared.frame_effect(call, input, offset).or_else(|| {
                    resolved_for_effects(call)
                        .and_then(|node| shared.resolved_effect(call, input, offset, &node))
                })
            })),
            stack_argument_bytes: {
                let shared = self
                    .self_arc()
                    .expect("shared constructed via OriginTypes::new");
                Some(Arc::new(move |call| shared.stack_argument_bytes(call)))
            },
            is_not_passed: {
                let shared = self
                    .self_arc()
                    .expect("shared constructed via OriginTypes::new");
                Some(Arc::new(move |call, input| {
                    shared.is_not_passed(call, input)
                }))
            },
            result_is_not_an_address: {
                let shared = self
                    .self_arc()
                    .expect("shared constructed via OriginTypes::new");
                Some(Arc::new(move |call, register| match resolved(call) {
                    Some(node) => shared.result_is_not_an_address_for_node(&node, register),
                    None => shared.returns_no_address(call, register),
                }))
            },
            memory_calls: {
                let shared = self
                    .self_arc()
                    .expect("shared constructed via OriginTypes::new");
                Some(Arc::new(move |call| shared.memory_call(call)))
            },
            pointees: {
                let shared = self
                    .self_arc()
                    .expect("shared constructed via OriginTypes::new");
                Some(Arc::new(move |call, input, offset| {
                    shared.invoker_argument(call, input, offset)
                }))
            },
            load_is_not_an_address: {
                let shared = self
                    .self_arc()
                    .expect("shared constructed via OriginTypes::new");
                Some(Arc::new(move |call, site| {
                    shared.load_is_not_a_frame_address(call, site)
                }))
            },
        };
        FrameContents::run(&self.facts, callbacks)
    }

    fn self_arc(&self) -> Option<Arc<OriginTypesShared>> {
        self.self_weak.get().and_then(|weak| weak.upgrade())
    }

    pub(crate) fn frame_contents(&self) -> std::rc::Rc<FrameContents<'static>> {
        if let Some(cached) = self.state.borrow().frame.clone() {
            return cached;
        }
        let built = std::rc::Rc::new(self.build_frame());
        self.state.borrow_mut().frame = Some(built.clone());
        built
    }

    pub(crate) fn slots_of(&self, call: &SsaOperation) -> Option<Vec<Arc<str>>> {
        let key = operation_key(call);
        if let Some(known) = self.slots_cache.borrow().get(&key) {
            return known.clone();
        }
        let computed = CallSlots::registers(call);
        self.slots_cache.borrow_mut().insert(key, computed.clone());
        computed
    }

    pub(crate) fn helper_of_call(&self, call: &SsaOperation) -> Option<HelperIdentity> {
        let key = operation_key(call);
        if let Some(known) = self.helper_cache.borrow().get(&key) {
            return known.clone();
        }
        let computed = self.helper_of.as_ref().and_then(|helper_of| helper_of(call));
        self.helper_cache.borrow_mut().insert(key, computed.clone());
        computed
    }

    pub(crate) fn resolved_call_of(&self, call: &SsaOperation) -> Option<ProvenFact<CallTargetBinding>> {
        let key = operation_key(call);
        if let Some(known) = self.resolved_call_cache.borrow().get(&key) {
            return known.clone();
        }
        let computed = self
            .calls
            .as_ref()
            .and_then(|calls| calls.resolve_call(self.facts.method(), call));
        self.resolved_call_cache
            .borrow_mut()
            .insert(key, computed.clone());
        computed
    }

    pub(crate) fn cached_memory_call(&self, call: &SsaOperation) -> Option<FrameMemoryCall> {
        let key = operation_key(call);
        if let Some(known) = self.memory_call_cache.borrow().get(&key) {
            return *known;
        }
        let computed = self.memory_call(call);
        self.memory_call_cache.borrow_mut().insert(key, computed);
        computed
    }

    pub(crate) fn cached_stack_argument_bytes(&self, call: &SsaOperation) -> Option<i32> {
        let key = operation_key(call);
        if let Some(known) = self.stack_bytes_cache.borrow().get(&key) {
            return *known;
        }
        let computed = self.stack_argument_bytes(call);
        self.stack_bytes_cache.borrow_mut().insert(key, computed);
        computed
    }

    pub(crate) fn cached_is_not_passed(&self, call: &SsaOperation, input: i32) -> bool {
        let key = (operation_key(call), input);
        if let Some(known) = self.is_not_passed_cache.borrow().get(&key) {
            return *known;
        }
        let computed = self.is_not_passed(call, input);
        self.is_not_passed_cache.borrow_mut().insert(key, computed);
        computed
    }

    pub(crate) fn cached_frame_effect(
        &self,
        call: &SsaOperation,
        input: i32,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        let key = (operation_key(call), input, offset);
        if let Some(known) = self.frame_effect_cache.borrow().get(&key) {
            return *known;
        }
        let computed = self.frame_effect(call, input, offset);
        self.frame_effect_cache.borrow_mut().insert(key, computed);
        computed
    }

    pub(crate) fn cached_indirect_dispatch_signature(
        &self,
        call: &SsaOperation,
    ) -> Option<(MethodKey, bool, TypeConstraint, Arc<[TypeConstraint]>)> {
        let key = operation_key(call);
        if let Some(known) = self.indirect_dispatch_cache.borrow().get(&key) {
            return known.clone();
        }
        let computed = self.indirect_dispatch_signature(call);
        self.indirect_dispatch_cache
            .borrow_mut()
            .insert(key, computed.clone());
        computed
    }

    /// 每轮重算前清掉依赖当轮状态的调用缓存。
    pub(crate) fn clear_round_caches(&self) {
        self.is_not_passed_cache.borrow_mut().clear();
        self.frame_effect_cache.borrow_mut().clear();
        self.indirect_dispatch_cache.borrow_mut().clear();
    }

    pub(crate) fn make_callbacks(self_arc: &Arc<OriginTypesShared>) -> FrameCallbacks<'static> {
        // 回调只持弱引用：帧缓存在 `state.frame` / `state.resolver` 里，回调若持强引用
        // 会与 `OriginTypesShared` 成环，整份事实与帧永不释放（每方法漏 1–3 MB）。
        let effect_shared = Arc::downgrade(self_arc);
        let bytes_shared = Arc::downgrade(self_arc);
        let passed_shared = Arc::downgrade(self_arc);
        let result_shared = Arc::downgrade(self_arc);
        let memory_shared = Arc::downgrade(self_arc);
        let pointee_shared = Arc::downgrade(self_arc);
        let load_shared = Arc::downgrade(self_arc);
        FrameCallbacks {
            call_effects: Some(Arc::new(move |call, input, offset| {
                effect_shared
                    .upgrade()
                    .and_then(|shared| shared.cached_frame_effect(call, input, offset))
            })),
            stack_argument_bytes: Some(Arc::new(move |call| {
                bytes_shared
                    .upgrade()
                    .and_then(|shared| shared.cached_stack_argument_bytes(call))
            })),
            is_not_passed: Some(Arc::new(move |call, input| {
                passed_shared
                    .upgrade()
                    .is_some_and(|shared| shared.cached_is_not_passed(call, input))
            })),
            result_is_not_an_address: Some(Arc::new(move |call, register| {
                result_shared
                    .upgrade()
                    .is_some_and(|shared| shared.returns_no_address(call, register))
            })),
            memory_calls: Some(Arc::new(move |call| {
                memory_shared
                    .upgrade()
                    .and_then(|shared| shared.cached_memory_call(call))
            })),
            pointees: Some(Arc::new(move |call, input, offset| {
                pointee_shared
                    .upgrade()
                    .and_then(|shared| shared.invoker_argument(call, input, offset))
            })),
            load_is_not_an_address: Some(Arc::new(move |call, site| {
                load_shared
                    .upgrade()
                    .is_some_and(|shared| shared.load_is_not_a_frame_address(call, site))
            })),
        }
    }

    fn result_is_not_an_address_for_node(
        &self,
        node: &khymics_core::ir::SemanticExpression,
        register: &str,
    ) -> bool {
        let khymics_core::ir::SemanticExpressionKind::Call {
            instance_value_return,
            ..
        } = &node.kind
        else {
            return false;
        };
        let returned = match instance_value_return {
            Some(instance) => Some(TypeConstraint::ManagedValue {
                ty: instance.clone(),
                evidence: node.evidence.clone(),
            }),
            None => Some(node.ty.clone()),
        };
        self.result_is_not_an_address(returned.as_ref(), register)
    }

    /// 调用之后这颗结果寄存器里的东西按返回类型不可能是地址。
    fn result_is_not_an_address(&self, returned: Option<&TypeConstraint>, register: &str) -> bool {
        let Some(returned_ty) = returned else {
            return false;
        };
        if matches!(
            returned_ty,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) {
            return false;
        }

        let role = CallResultRoles::of(Some(returned_ty), register, self.abi_classifier());
        match role.kind {
            ResultRoleKind::None => true,
            ResultRoleKind::Whole => {
                matches!(
                    returned_ty,
                    TypeConstraint::Float { .. } | TypeConstraint::ManagedReference { .. }
                ) || matches!(returned_ty, TypeConstraint::Integer { width, .. } if *width < 64)
                    || matches!(returned_ty, TypeConstraint::Enum { underlying, .. } if matches!(underlying.as_ref(), TypeConstraint::Integer { width, .. } if *width < 64))
                    || matches!(returned_ty, TypeConstraint::ManagedValue { ty, .. } if self.value_contains_no_native_address(ty, 0))
            }
            ResultRoleKind::Word => matches!(
                returned_ty,
                TypeConstraint::ManagedValue { ty, .. } if self.value_contains_no_native_address(ty, 0)
            ),
            ResultRoleKind::Element => true,
            _ => false,
        }
    }

    fn value_contains_no_native_address(&self, value_type: &TypeKey, depth: i32) -> bool {
        if depth >= 6
            || (value_type.namespace.as_ref() == "System"
                && matches!(
                    value_type.name.as_ref(),
                    "IntPtr" | "UIntPtr" | "Int64" | "UInt64"
                ))
            || self.lookup.is_value_type(value_type, Some(&self.context)) != Some(true)
        {
            return false;
        }
        let Some(fields) = self
            .lookup
            .complete_unboxed_instance_fields(value_type, Some(&self.context))
        else {
            return false;
        };

        for (_, field) in &fields {
            let safe = match &field.ty {
                TypeConstraint::ManagedReference { .. } => true,
                TypeConstraint::Float { .. } => true,
                TypeConstraint::Integer { width, .. } => *width < 64,
                TypeConstraint::Enum { underlying, .. } => matches!(
                    underlying.as_ref(),
                    TypeConstraint::Integer { width, .. } if *width < 64
                ),
                TypeConstraint::ManagedValue { ty: nested, .. } => {
                    self.value_contains_no_native_address(nested, depth + 1)
                }
                _ => false,
            };
            if !safe {
                return false;
            }
        }

        true
    }

    fn resolved_effect(
        &self,
        call: &SsaOperation,
        input: i32,
        offset: i64,
        node: &khymics_core::ir::SemanticExpression,
    ) -> Option<(FrameCallEffect, i32)> {
        let khymics_core::ir::SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            parameter_types,
            instance_value_return,
            ..
        } = &node.kind
        else {
            return None;
        };
        let slots = self.slots_of(call)?;
        if input < 0 || input as usize >= slots.len() {
            return None;
        }

        let slot = &slots[input as usize];
        let returned: Option<TypeConstraint> = match instance_value_return {
            Some(instance) => Some(TypeConstraint::ManagedValue {
                ty: instance.clone(),
                evidence: node.evidence.clone(),
            }),
            None => Some(node.ty.clone()),
        };
        if slot.as_ref() == "x8" {
            return match &returned {
                Some(TypeConstraint::ManagedValue { ty: key, .. }) => self
                    .indirect_return_size(key, returned.as_ref().unwrap())
                    .map(|size| (FrameCallEffect::Defines, size)),
                _ => None,
            };
        }

        if method.is_none()
            || method
                .as_ref()
                .is_some_and(|m| FullySharedGenericAbi::is_fully_shared_generic_method(m))
            || parameter_types.is_empty()
            || parameter_types.len() != arguments.len()
            || returned.as_ref().is_some_and(|ty| {
                matches!(
                    ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            })
            || parameter_types.iter().any(|ty| {
                matches!(
                    ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            })
        {
            if Self::trace_effects() {
                let reason = if method.is_none() {
                    "没有方法".to_string()
                } else if method
                    .as_ref()
                    .is_some_and(|m| FullySharedGenericAbi::is_fully_shared_generic_method(m))
                {
                    "完全共享的被调方".to_string()
                } else if parameter_types.is_empty() {
                    "没有形参类型".to_string()
                } else if parameter_types.len() != arguments.len() {
                    format!("形参 {} ≠ 实参 {}", parameter_types.len(), arguments.len())
                } else {
                    "返回 / 形参类型不明".to_string()
                };
                eprintln!(
                    "[frame-model-callee] 0x{:X} {} 语义层 {} 答不出：{}",
                    OriginFacts::call_address(call).unwrap_or(0),
                    slot,
                    display_name,
                    reason
                );
            }
            return None;
        }
        let method = method.clone().unwrap();

        // 值类型实例方法的 this 在 x0；System.Enum / ValueType / Object 的直接方法是 Il2CppFakeBox<T>。
        if receiver.is_some() && slot.as_ref() == "x0" {
            if self
                .lookup
                .is_value_type(&method.declaring_type, Some(&self.context))
                == Some(true)
                && let Some(own) = self
                    .lookup
                    .unboxed_instance_size(&method.declaring_type, Some(&self.context))
                    .filter(|size| *size > 0)
            {
                return if self.call_may_retain_by_ref_address(
                    Some(&method.declaring_type),
                    returned.as_ref(),
                    parameter_types,
                ) {
                    None
                } else {
                    Some((FrameCallEffect::MayWrite, own))
                };
            }

            return self
                .fake_box_receiver_effect(call, &method, offset)
                .map(|(effect, _)| (effect, super::frame_contents::UNKNOWN_EXTENT));
        }

        let parameters: Vec<(i32, String, TypeConstraint)> = parameter_types
            .iter()
            .enumerate()
            .map(|(index, ty)| (index as i32, format!("p{}", index), ty.clone()))
            .collect();
        let locations = IncomingStackArgumentFolding::parameter_locations(
            receiver.is_none(),
            returned.as_ref().unwrap(),
            &parameters,
            self.abi_classifier(),
        );
        for (index, location) in &locations {
            if location.registers.is_empty()
                || !location
                    .registers
                    .iter()
                    .any(|register| register == slot.as_ref())
            {
                continue;
            }

            if Self::trace_effects() {
                let shown_args = match &parameter_types[*index as usize] {
                    TypeConstraint::ManagedValue { ty: shown, .. } => format!(
                        "<{}> 大小={}",
                        shown
                            .generic_arguments
                            .iter()
                            .map(|argument| argument.name.to_string())
                            .collect::<Vec<_>>()
                            .join(","),
                        self.lookup
                            .unboxed_instance_size(shown, Some(&self.context))
                            .map(|size| size.to_string())
                            .unwrap_or_else(|| "?".to_string())
                    ),
                    _ => String::new(),
                };
                eprintln!(
                    "[frame-model-callee] 0x{:X} {} 语义层 {} 第 {} 个形参 {}{} 位置={:?} 方法={}::{} 按实例=[{}]",
                    OriginFacts::call_address(call).unwrap_or(0),
                    slot,
                    display_name,
                    index,
                    semantic_dump::type_name(&parameter_types[*index as usize]),
                    shown_args,
                    location.kind,
                    method.declaring_type.name,
                    method.name,
                    self.method_parameter_types(&method)
                        .map(|types| types
                            .iter()
                            .map(semantic_dump::type_name)
                            .collect::<Vec<_>>()
                            .join(","))
                        .unwrap_or_else(|| "没有".to_string())
                );
            }

            return match &parameter_types[*index as usize] {
                TypeConstraint::ManagedValue { ty: passed, .. }
                    if (location.kind
                        == khymics_frontend::disasm::aapcs64_models::Aapcs64LocationKind::IndirectGeneralRegister
                        || (location.kind
                            == khymics_frontend::disasm::aapcs64_models::Aapcs64LocationKind::GeneralRegisters
                            && location.registers.len() == 1
                            && self.passed_by_address(&parameter_types[*index as usize])))
                        && self
                            .lookup
                            .is_value_type(passed, Some(&self.context))
                            .is_some() =>
                {
                    self.lookup
                        .unboxed_instance_size(passed, Some(&self.context))
                        .filter(|bytes| *bytes > 0)
                        .map(|bytes| (FrameCallEffect::Reads, bytes))
                }
                TypeConstraint::ManagedByRef { .. } => {
                    if self.call_may_retain_by_ref_address(
                        Some(&method.declaring_type),
                        returned.as_ref(),
                        parameter_types,
                    ) {
                        None
                    } else {
                        self.by_reference(&parameter_types[*index as usize])
                    }
                }
                _ => None,
            };
        }

        None
    }

    fn returns_no_address(&self, call: &SsaOperation, register: &str) -> bool {
        if let Some(helper) = self.helper_of_call(call)
        {
            matches!(
                helper.operation,
                RuntimeOperation::ObjectNew
                    | RuntimeOperation::ArrayNew
                    | RuntimeOperation::Box
                    | RuntimeOperation::ExceptionNew
                    | RuntimeOperation::IsInst
                    | RuntimeOperation::CastClass
                    | RuntimeOperation::ClassInit
                    | RuntimeOperation::TypeInit
                    | RuntimeOperation::MetadataInit
                    | RuntimeOperation::Rgctx
                    | RuntimeOperation::IsAssignableFrom
                    | RuntimeOperation::WriteBarrier
                    | RuntimeOperation::MemoryBarrier
                    | RuntimeOperation::NullCheck
                    | RuntimeOperation::ArrayStoreCheck
                    | RuntimeOperation::Throw
                    | RuntimeOperation::Terminate
                    | RuntimeOperation::UnwindResume
            )
        } else {
            let declared = self.resolved_call_of(call)
                .filter(|fact| fact.can_rewrite())
                .and_then(|fact| fact.value.return_type.clone());
            let returned = match declared {
                Some(returned) => Some(returned),
                None => self
                    .cached_indirect_dispatch_signature(call)
                    .map(|(_, _, return_type, _)| return_type),
            };
            self.result_is_not_an_address(returned.as_ref(), register)
        }
    }

    pub(crate) fn build_frame(&self) -> FrameContents<'static> {
        C_BUILD_FRAME.time(|| self.build_frame_timed())
    }

    fn build_frame_timed(&self) -> FrameContents<'static> {
        let (saved_types, saved_visiting) = {
            let mut state = self.state.borrow_mut();
            (
                std::mem::take(&mut state.types),
                std::mem::take(&mut state.visiting),
            )
        };
        self.state.borrow_mut().building = true;
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.build_frame_inner()));
        {
            let mut state = self.state.borrow_mut();
            state.types = saved_types;
            state.visiting = saved_visiting;
            state.resolver = None;
            state.assumed_invokers = None;
            state.optimistic_invokers = false;
            state.building = false;
        }
        match result {
            Ok(frame) => frame,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    fn build_frame_inner(&self) -> FrameContents<'static> {
        let run = |shared: &OriginTypesShared| -> FrameContents<'static> {
            let arc = shared
                .self_arc()
                .expect("shared constructed via OriginTypes::new");
            let callbacks = OriginTypesShared::make_callbacks(&arc);
            FrameContents::run(&shared.facts, callbacks)
        };

        let mut assumed: IndexMap<usize, Option<MethodKey>> = IndexMap::default();
        for call_key in self.invoker_candidates() {
            assumed.insert(call_key, None);
        }

        let mut round = 0usize;
        loop {
            self.state.borrow_mut().optimistic_invokers = round == 0;
            {
                let mut state = self.state.borrow_mut();
                state.types.clear();
                state.visiting.clear();
                state.resolver = None;
                state.assumed_invokers = Some(assumed.clone());
            }
            self.clear_round_caches();
            let frame = run(self);
            self.state.borrow_mut().optimistic_invokers = false;
            if assumed.is_empty() {
                return self.tightened(frame);
            }

            let verified = self.verify_invokers(
                &assumed.keys().copied().collect::<Vec<_>>(),
                Some(std::rc::Rc::new(frame.shallow_clone())),
            );
            if round > 0
                && verified.len() == assumed.len()
                && verified
                    .iter()
                    .all(|(key, value)| assumed.get(key) == Some(value))
            {
                return self.tightened(frame);
            }

            // 核对不上的去掉、认出方法的带上方法再算；几轮还不定就只留不靠帧读也认得出的那些。
            assumed = if round < 4 {
                verified
            } else {
                let keys: Vec<usize> = verified.keys().copied().collect();
                self.verify_invokers(&keys, None)
            };
            if round >= 4 {
                {
                    let mut state = self.state.borrow_mut();
                    state.types.clear();
                    state.visiting.clear();
                    state.resolver = None;
                    state.assumed_invokers = Some(assumed.clone());
                }
                self.clear_round_caches();
                let frame = run(self);
                return self.tightened(frame);
            }
            round += 1;
        }
    }

    fn verify_invokers(
        &self,
        candidates: &[usize],
        contents: Option<std::rc::Rc<FrameContents<'static>>>,
    ) -> IndexMap<usize, Option<MethodKey>> {
        {
            let mut state = self.state.borrow_mut();
            state.types.clear();
            state.visiting.clear();
            state.resolver = contents;
            state.assumed_invokers = None;
        }
        let mut verified: IndexMap<usize, Option<MethodKey>> = IndexMap::default();
        for call_key in candidates {
            let Some(call) = self
                .facts
                .method()
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
                .find(|operation| operation_key(operation) == *call_key)
                .cloned()
            else {
                continue;
            };
            if let Some((_, method)) = self.invoker_of(&call) {
                verified.insert(*call_key, method);
            }
        }
        verified
    }

    fn tightened(&self, baseline: FrameContents<'static>) -> FrameContents<'static> {
        let no_tighten = crate::cached_env!("IL2CPP_NO_FRAME_TIGHTEN") == Some("1");
        if no_tighten || !baseline.has_unclear_effects() {
            return baseline;
        }

        // Optimistic resolver: unclear answers read as Reads/1 so frame reads resolve.
        {
            let mut state = self.state.borrow_mut();
            state.types.clear();
            state.visiting.clear();
            state.resolver = Some(std::rc::Rc::new(baseline.shallow_clone()));
            state.assumed_invokers = None;
        }
        self.state.borrow_mut().optimistic_invokers = true;
        let resolver = {
            let arc = self
                .self_arc()
                .expect("shared constructed via OriginTypes::new");
            let callbacks = Self::make_tighten_callbacks(&arc);
            FrameContents::run(&self.facts, callbacks)
        };
        self.state.borrow_mut().optimistic_invokers = false;

        let mut resolver = resolver;
        for round in 0..MAXIMUM_TIGHTENINGS {
            if !resolver.is_usable {
                break;
            }
            {
                let mut state = self.state.borrow_mut();
                state.types.clear();
                state.visiting.clear();
                state.resolver = Some(std::rc::Rc::new(resolver.shallow_clone()));
                state.assumed_invokers = None;
            }
            let asked_cell: Arc<
                RefCell<IndexMap<usize, IndexMap<(i32, i32, i64), TightenAnswer>>>,
            > = Arc::new(RefCell::new(IndexMap::default()));
            let frame = {
                let arc = self
                    .self_arc()
                    .expect("shared constructed via OriginTypes::new");
                let callbacks = Self::make_tighten_callbacks_asked(&arc, asked_cell.clone());
                FrameContents::run(&self.facts, callbacks)
            };
            let asked = asked_cell.borrow().clone();
            if !frame.is_usable {
                break;
            }

            {
                let mut state = self.state.borrow_mut();
                state.types.clear();
                state.visiting.clear();
                state.resolver = Some(std::rc::Rc::new(frame.shallow_clone()));
            }
            let settled = self.tighten_settled(&asked);
            if Self::trace_effects() {
                let total: usize = asked.values().map(|answers| answers.len()).sum();
                eprintln!(
                    "[frame-model-tighten] 第 {} 轮：问了 {} 句，{}；说不清的作用 {}",
                    round,
                    total,
                    if settled {
                        "自洽"
                    } else {
                        "与上一轮不同"
                    },
                    if frame.has_unclear_effects() {
                        "还有"
                    } else {
                        "没有了"
                    }
                );
                self.trace_tighten_unanswered(&asked, &frame);
            }

            if settled {
                return frame;
            }

            resolver = frame;
        }

        baseline
    }

    /// Optimistic resolver callbacks: unclear answers read as Reads/1 so frame
    /// reads resolve (C# Tightened's first resolver run).
    fn make_tighten_callbacks(self_arc: &Arc<OriginTypesShared>) -> FrameCallbacks<'static> {
        let mut callbacks = Self::make_callbacks(self_arc);
        let effect_shared = Arc::downgrade(self_arc);
        callbacks.call_effects = Some(Arc::new(move |call, input, offset| {
            match effect_shared
                .upgrade()
                .and_then(|shared| shared.frame_effect(call, input, offset))
            {
                None => Some((FrameCallEffect::Reads, 1)),
                Some((effect, super::frame_contents::UNKNOWN_EXTENT)) => Some((
                    if effect == FrameCallEffect::ReadsPointers {
                        FrameCallEffect::Reads
                    } else {
                        effect
                    },
                    1,
                )),
                Some(known) => Some(known),
            }
        }));
        let bytes_shared = Arc::downgrade(self_arc);
        callbacks.stack_argument_bytes = Some(Arc::new(move |call| {
            bytes_shared
                .upgrade()
                .and_then(|shared| shared.stack_argument_bytes(call))
                .or(Some(0))
        }));
        let memory_shared = Arc::downgrade(self_arc);
        callbacks.memory_calls = Some(Arc::new(move |call| {
            memory_shared
                .upgrade()
                .and_then(|shared| shared.memory_call(call))
                .map(|shape| FrameMemoryCall {
                    size: shape.size.or(Some(0)),
                    ..shape
                })
        }));
        let pointee_shared = Arc::downgrade(self_arc);
        callbacks.pointees = Some(Arc::new(move |call, input, offset| {
            pointee_shared
                .upgrade()
                .and_then(|shared| shared.invoker_argument(call, input, offset))
                .or(Some((FrameCallEffect::Reads, 8)))
        }));
        callbacks
    }

    fn make_tighten_callbacks_asked(
        self_arc: &Arc<OriginTypesShared>,
        asked_outer: Arc<RefCell<IndexMap<usize, IndexMap<(i32, i32, i64), TightenAnswer>>>>,
    ) -> FrameCallbacks<'static> {
        let mut callbacks = Self::make_callbacks(self_arc);
        {
            let shared = Arc::downgrade(self_arc);
            let asked = asked_outer.clone();
            callbacks.call_effects = Some(Arc::new(move |call, input, offset| {
                let key = (operation_key(call), 0, input, offset);
                if let Some(answer) = Self::tighten_noted(&asked, key.0, 0, input, offset) {
                    return match answer {
                        TightenAnswer::Effect(effect) => effect,
                        _ => unreachable!(),
                    };
                }
                let answer = shared
                    .upgrade()
                    .and_then(|shared| shared.frame_effect(call, input, offset));
                Self::tighten_note(
                    &asked,
                    key.0,
                    0,
                    input,
                    offset,
                    TightenAnswer::Effect(answer),
                );
                answer
            }));
        }
        {
            let shared = Arc::downgrade(self_arc);
            let asked = asked_outer.clone();
            callbacks.memory_calls = Some(Arc::new(move |call| {
                let call_key = operation_key(call);
                if let Some(answer) = Self::tighten_noted(&asked, call_key, 1, 0, 0) {
                    return match answer {
                        TightenAnswer::Memory(shape) => shape,
                        _ => unreachable!(),
                    };
                }
                let answer = shared
                    .upgrade()
                    .and_then(|shared| shared.memory_call(call));
                Self::tighten_note(&asked, call_key, 1, 0, 0, TightenAnswer::Memory(answer));
                answer
            }));
        }
        {
            let shared = Arc::downgrade(self_arc);
            let asked = asked_outer.clone();
            callbacks.pointees = Some(Arc::new(move |call, input, offset| {
                let call_key = operation_key(call);
                if let Some(answer) = Self::tighten_noted(&asked, call_key, 2, input, offset) {
                    return match answer {
                        TightenAnswer::Effect(effect) => effect,
                        _ => unreachable!(),
                    };
                }
                let answer = shared
                    .upgrade()
                    .and_then(|shared| shared.invoker_argument(call, input, offset));
                Self::tighten_note(
                    &asked,
                    call_key,
                    2,
                    input,
                    offset,
                    TightenAnswer::Effect(answer),
                );
                answer
            }));
        }
        callbacks
    }

    fn tighten_noted(
        asked: &RefCell<IndexMap<usize, IndexMap<(i32, i32, i64), TightenAnswer>>>,
        call_key: usize,
        kind: i32,
        input: i32,
        offset: i64,
    ) -> Option<TightenAnswer> {
        asked
            .borrow()
            .get(&call_key)
            .and_then(|answers| answers.get(&(kind, input, offset)).copied())
    }

    fn tighten_note(
        asked: &RefCell<IndexMap<usize, IndexMap<(i32, i32, i64), TightenAnswer>>>,
        call_key: usize,
        kind: i32,
        input: i32,
        offset: i64,
        answer: TightenAnswer,
    ) {
        asked
            .borrow_mut()
            .entry(call_key)
            .or_default()
            .insert((kind, input, offset), answer);
    }

    fn tighten_settled(
        &self,
        asked: &IndexMap<usize, IndexMap<(i32, i32, i64), TightenAnswer>>,
    ) -> bool {
        for (call_key, answers) in asked {
            let Some(call) = self
                .facts
                .method()
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
                .find(|operation| operation_key(operation) == *call_key)
                .cloned()
            else {
                continue;
            };
            for ((kind, input, offset), _answer) in answers {
                let current = match kind {
                    0 => TightenAnswer::Effect(self.frame_effect(&call, *input, *offset)),
                    1 => TightenAnswer::Memory(self.memory_call(&call)),
                    _ => TightenAnswer::Effect(self.invoker_argument(&call, *input, *offset)),
                };
                if current != *_answer {
                    return false;
                }
            }
        }
        true
    }

    fn trace_tighten_unanswered(
        &self,
        asked: &IndexMap<usize, IndexMap<(i32, i32, i64), TightenAnswer>>,
        frame: &FrameContents,
    ) {
        for (call_key, answers) in asked {
            let Some(call) = self
                .facts
                .method()
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
                .find(|operation| operation_key(operation) == *call_key)
                .cloned()
            else {
                continue;
            };
            for ((kind, input, offset), answer) in answers {
                let unanswered = match answer {
                    TightenAnswer::Effect(None) => *kind != 1,
                    TightenAnswer::Effect(Some((_, size))) => {
                        *size == super::frame_contents::UNKNOWN_EXTENT
                    }
                    TightenAnswer::Memory(Some(shape)) => shape.size.is_none(),
                    TightenAnswer::Memory(None) => false,
                };
                if !unanswered {
                    continue;
                }
                let kind_name = match kind {
                    0 => "作用",
                    1 => "搬内存",
                    _ => "指针列",
                };
                let slot_name = self.slots_of(&call)
                    .and_then(|slots| slots.get(*input as usize).map(|slot| slot.to_string()))
                    .unwrap_or_else(|| "?".to_string());
                let answer_text = match answer {
                    TightenAnswer::Effect(None) | TightenAnswer::Memory(None) => "空".to_string(),
                    TightenAnswer::Effect(Some((effect, size))) => {
                        format!("({:?}, {})", effect, size)
                    }
                    TightenAnswer::Memory(Some(shape)) => format!(
                        "FrameMemoryCall {{ Fills = {}, Destination = {}, Source = {}, Size = {:?}, Count = {} }}",
                        shape.fills, shape.destination, shape.source, shape.size, shape.count
                    ),
                };
                eprintln!(
                    "[frame-model-tighten]   答不出：0x{:X} {} 输入 {}（{}）帧{} = {}",
                    OriginFacts::call_address(&call).unwrap_or(0),
                    kind_name,
                    input,
                    slot_name,
                    format_offset_hash_pub(*offset),
                    answer_text
                );
                if matches!(answer, TightenAnswer::Memory(Some(_)))
                    && let Some(registers) = self.slots_of(&call)
                    && let Some(count) = registers.iter().position(|slot| slot.as_ref() == "x2")
                    && count < call.inputs.len()
                {
                    let raw = self.facts.form_of(call.inputs[count]);
                    eprintln!(
                        "[frame-model-tighten]     字节数 = {} → {}",
                        raw,
                        frame.resolve(&raw)
                    );
                    if let Some((read, _)) = raw.try_single_root()
                        && read.kind == OriginRootKind::Memory
                        && let Some(site) = self.facts.load_of(read.value)
                        && let Some(lanes) = frame.access_of(&site.operation)
                    {
                        for (start, end) in lanes {
                            let reaching_text: Vec<String> = frame
                                .reaching_at(&site.operation, start, end)
                                .iter()
                                .map(|definition| {
                                    format!(
                                        "{:?}@0x{:X}[{}, {})",
                                        definition.kind,
                                        definition
                                            .operation
                                            .as_ref()
                                            .and_then(|op| OriginFacts::call_address(op))
                                            .unwrap_or(0),
                                        definition.start,
                                        definition.end
                                    )
                                })
                                .collect();
                            eprintln!(
                                "[frame-model-tighten]     读 [{}, {}) 到达：{}",
                                start,
                                end,
                                reaching_text.join(" | ")
                            );
                        }
                    }
                }
            }
        }
    }

    /// 目标是「某个根 + invoker_method 位移」上读出来的间接调用。
    fn invoker_candidates(&self) -> Vec<usize> {
        let mut result: Vec<usize> = Vec::new();
        let Some(layout) = self
            .runtime
            .as_ref()
            .and_then(|runtime| runtime.runtime_layout())
            .and_then(|layout| layout.method_info_invoke)
        else {
            return result;
        };

        for call in self
            .facts
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if matches!(call.opcode, MachineOpcode::Call | MachineOpcode::TailCall)
                && let Some(target) = CallSlots::target_input(call)
                && let Some((pointer, displacement)) = self
                    .facts
                    .form_of(call.inputs[target as usize])
                    .try_single_root()
                && displacement == 0
                && pointer.kind == OriginRootKind::Memory
                && let Some(site) = self.facts.load_of(pointer.value)
                && site.address.width() == 64
                && !site.address.is_constant()
                && self.facts.classify(&site.address).kind == AddressKind::Rooted
                && self.facts.classify(&site.address).offset
                    + Self::lane_offset(&site, pointer.value)
                    == layout.invoker_method
            {
                result.push(operation_key(call));
            }
        }

        result
    }

    /// 形参（-1 是 this）入口时所在的那颗 SSA 值。
    pub(crate) fn entry_value_of(&self, parameter_index: i32) -> Option<SsaValueId> {
        if parameter_index < 0 {
            self.model.receiver_value
        } else {
            self.model
                .parameters
                .iter()
                .find(|parameter| parameter.index == parameter_index)
                .and_then(|parameter| parameter.source_value)
        }
    }

    /// 根是哪个形参。
    pub(crate) fn parameter_of(&self, root: OriginRoot) -> Option<SemanticParameterModel> {
        match root.kind {
            OriginRootKind::Entry => self
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.source_value == Some(root.value))
                .cloned(),
            OriginRootKind::Memory => self.stack_home_of(root).map(|(parameter, _)| parameter),
            _ => None,
        }
    }

    /// 读出这颗值的访存正好整颗读一个栈传形参的家：那个形参，和家里放的是不是副本地址。
    fn stack_home_of(&self, root: OriginRoot) -> Option<(SemanticParameterModel, bool)> {
        let site = self.facts.load_of(root.value)?;
        if site.values.is_empty() || site.size <= 0 || site.size % site.values.len() as i32 != 0 {
            return None;
        }

        let lane_width = site.size / site.values.len() as i32;
        let position = if site.values.len() == 1 {
            0
        } else {
            site.values.iter().position(|value| *value == root.value)?
        };
        let within = position as i64 * lane_width as i64;
        let classified = self.facts.classify(&site.address);
        if classified.kind != AddressKind::Frame || classified.offset < 0 {
            return None;
        }
        let home = self.stack_home_covering(classified.offset + within, lane_width)?;
        if home.1 == 0 && home.2 == lane_width {
            Some((home.0, home.3))
        } else {
            None
        }
    }

    /// 镜像地址上那一格装着什么。
    pub(crate) fn image_cell(&self, address: u64) -> RootType {
        let Some(runtime) = self.runtime.as_ref() else {
            return RootType::unknown("via:image");
        };

        if let Some(usage) = runtime.usage_slot(address) {
            return Self::from_runtime_object(&usage);
        }

        if let Some(defaults) = runtime.defaults_address()
            && let Some(layout) = runtime.runtime_layout()
            && let Some(size) = layout.defaults_size
            && address >= defaults
            && address < defaults + size as u64
        {
            let classes = layout
                .defaults_init_classes
                .as_ref()
                .or(layout.defaults_classes.as_ref());
            return match classes.and_then(|classes| classes.get(&((address - defaults) as i64))) {
                Some(ty) => {
                    RootType::of_runtime(RuntimeKind::Klass, Some(ty.clone()), None, 0, None)
                }
                None => RootType::unknown("via:il2cpp-defaults"),
            };
        }

        match runtime.try_relocation_target(address) {
            Some(target) => {
                RootType::of_runtime(RuntimeKind::ImagePointer, None, None, target, None)
            }
            None => RootType::unknown("via:image-data"),
        }
    }

    fn from_runtime_object(
        item: &crate::semantics::runtime_structure_facts::RuntimeObject,
    ) -> RootType {
        match item.kind {
            RuntimeObjectKind::Klass => match &item.binding.ty {
                Some(ty) => {
                    RootType::of_runtime(RuntimeKind::Klass, Some(ty.clone()), None, 0, None)
                }
                None => RootType::unknown(format!("runtime:unbound-{:?}", item.kind)),
            },
            RuntimeObjectKind::TypeHandle => match &item.binding.ty {
                Some(ty) => {
                    RootType::of_runtime(RuntimeKind::TypeHandle, Some(ty.clone()), None, 0, None)
                }
                None => RootType::unknown(format!("runtime:unbound-{:?}", item.kind)),
            },
            RuntimeObjectKind::Method => match &item.binding.method {
                Some(method) => {
                    RootType::of_runtime(RuntimeKind::Method, None, Some(method.clone()), 0, None)
                }
                None => RootType::unknown(format!("runtime:unbound-{:?}", item.kind)),
            },
            RuntimeObjectKind::Field => {
                RootType::of_runtime(RuntimeKind::Field, None, None, 0, None)
            }
            RuntimeObjectKind::String => RootType::of(TypeConstraint::ManagedReference {
                ty: Some(TypeKey::new("mscorlib.dll", "System", "String")),
                evidence: EvidenceSet::empty(),
            }),
        }
    }

    fn runtime_member(
        &self,
        owner: &RootType,
        offset: i64,
        owner_root: Option<OriginRoot>,
    ) -> RootType {
        let Some(runtime) = self.runtime.as_ref() else {
            return RootType::unknown("runtime-layout-missing");
        };
        let Some(layout) = runtime.runtime_layout() else {
            return RootType::unknown("runtime-layout-missing");
        };

        match owner.runtime {
            Some(RuntimeKind::ImagePointer) => {
                self.image_cell(owner.address.wrapping_add(offset as u64))
            }
            Some(RuntimeKind::Klass) => {
                let Some(type_key) = owner.subject.clone() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                if offset == layout.static_fields {
                    return RootType::of_runtime(
                        RuntimeKind::StaticStorage,
                        Some(type_key),
                        None,
                        0,
                        None,
                    );
                }
                if layout.class_fields.is_some_and(|fields| offset == fields) {
                    return RootType::of_runtime(
                        RuntimeKind::FieldTable,
                        Some(type_key),
                        None,
                        0,
                        None,
                    );
                }
                if layout.class_rgctx_data.is_some_and(|rgctx| offset == rgctx) {
                    return RootType::of_runtime(
                        RuntimeKind::ClassRgctx,
                        Some(type_key),
                        None,
                        0,
                        None,
                    );
                }
                RootType::unknown(format!("klass-member:{}", offset))
            }
            Some(RuntimeKind::ObjectKlass)
                if owner_root.is_some()
                    && layout
                        .interface_dispatch
                        .is_some_and(|dispatch| offset == dispatch.interface_offsets) =>
            {
                // klass->interfaceOffsets：这个对象的类的接口位移表的表头。
                RootType::of_runtime(RuntimeKind::InterfaceOffsets, None, None, 0, owner_root)
            }
            Some(RuntimeKind::InvokeData) => {
                let Some(declared) = owner.method.clone() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                let method_offset = layout
                    .structures
                    .as_ref()
                    .and_then(|structures| structures.find("VirtualInvokeData"))
                    .and_then(|structure| structure.member("method"))
                    .map(|member| member.offset)
                    .unwrap_or(layout.pointer_size);
                if offset == method_offset {
                    RootType::of_runtime(RuntimeKind::VirtualMethod, None, Some(declared), 0, None)
                } else {
                    RootType::unknown(format!("invoke-data-member:{}", offset))
                }
            }
            Some(RuntimeKind::ObjectKlass) => {
                let Some(receiver) = owner.subject.clone() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                let Some(layout_tables) = self.dispatch_layout() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                if offset < layout_tables.table || layout_tables.entry_size <= 0 {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                }
                // 虚表一格是 VirtualInvokeData { methodPtr, method }：槽号按静态类型的虚表数。
                let inner = (offset - layout_tables.table) % layout_tables.entry_size;
                match self
                    .virtual_method_at
                    .as_ref()
                    .and_then(|virtual_method_at| {
                        virtual_method_at(
                            &receiver,
                            ((offset - layout_tables.table) / layout_tables.entry_size) as i32,
                        )
                    }) {
                    Some(slotted) if inner == layout_tables.method_member => RootType::of_runtime(
                        RuntimeKind::VirtualMethod,
                        None,
                        Some(slotted),
                        0,
                        None,
                    ),
                    _ => RootType::unknown(format!("vtable-member:{}", offset)),
                }
            }
            Some(RuntimeKind::FieldTable) => {
                let Some(declaring) = owner.subject.clone() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                let entry_ok = layout.field_info_size.filter(|entry| *entry > 0).is_some();
                let parent_offset = layout
                    .structures
                    .as_ref()
                    .and_then(|structures| structures.find("FieldInfo"))
                    .and_then(|structure| structure.member("parent"))
                    .map(|member| member.offset);
                match (entry_ok, parent_offset) {
                    (true, Some(parent)) => {
                        let entry = layout.field_info_size.unwrap();
                        if offset % entry == parent {
                            RootType::of_runtime(RuntimeKind::Klass, Some(declaring), None, 0, None)
                        } else {
                            RootType::unknown(format!("field-member:{}", offset % entry))
                        }
                    }
                    _ => RootType::unknown(format!("runtime-member:{:?}", owner.runtime.unwrap())),
                }
            }
            Some(RuntimeKind::Method) => {
                let Some(method) = owner.method.clone() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                if layout
                    .method_info_klass
                    .is_some_and(|klass| offset == klass)
                {
                    // 本方法自己的类按定义视图写（共享体键上的实参是占位）。
                    let declaring = method.declaring_type.clone();
                    let view = if method == self.facts.method().method {
                        runtime.own_class_view(&declaring).unwrap_or(declaring)
                    } else {
                        declaring
                    };
                    return RootType::of_runtime(RuntimeKind::Klass, Some(view), None, 0, None);
                }
                if layout
                    .method_info_rgctx_data
                    .is_some_and(|rgctx| offset == rgctx)
                {
                    return RootType::of_runtime(
                        RuntimeKind::MethodRgctx,
                        None,
                        Some(method),
                        0,
                        None,
                    );
                }
                RootType::unknown(format!("method-member:{}", offset))
            }
            Some(RuntimeKind::ClassRgctx) => {
                let Some(owning) = owner.subject.clone() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                if offset < 0 || layout.pointer_size <= 0 || offset % layout.pointer_size != 0 {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                }
                match runtime.class_rgctx_entry(&owning, (offset / layout.pointer_size) as i32) {
                    Some(entry) => Self::from_runtime_object(&entry),
                    None => RootType::unknown("rgctx-entry-missing"),
                }
            }
            Some(RuntimeKind::MethodRgctx) => {
                let Some(generic) = owner.method.clone() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                if offset < 0 || layout.pointer_size <= 0 || offset % layout.pointer_size != 0 {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                }
                match runtime.method_rgctx_entry(&generic, (offset / layout.pointer_size) as i32) {
                    Some(entry) => Self::from_runtime_object(&entry),
                    None => RootType::unknown("rgctx-entry-missing"),
                }
            }
            Some(RuntimeKind::StaticStorage) => {
                let Some(holder) = owner.subject.clone() else {
                    return RootType::unknown(format!(
                        "runtime-member:{:?}",
                        owner.runtime.unwrap()
                    ));
                };
                match runtime.static_field_at(&holder, offset, &self.context) {
                    Some(field) => RootType::of(field.ty.clone()),
                    None => RootType::unknown("static-field-missing"),
                }
            }
            _ => RootType::unknown(format!(
                "runtime-member:{:?}",
                owner
                    .runtime
                    .map(|kind| format!("{:?}", kind))
                    .unwrap_or_else(|| "null".to_string())
            )),
        }
    }

    fn compute(&self, root: OriginRoot) -> RootType {
        match root.kind {
            OriginRootKind::Entry => {
                if self.model.receiver_value == Some(root.value) {
                    // 非托管原生函数（<native>::sub_*）的 x0 是任意 C++ 指针，不能按托管对象引用定性。
                    if self.context.assembly.is_empty()
                        && self.context.namespace.is_empty()
                        && self.context.name.as_ref() == "<native>"
                    {
                        return RootType::unknown("entry:native-receiver");
                    }

                    // 值类型实例方法的 this 是指向未装箱值的指针；类方法的 this 是对象引用。
                    return if self
                        .lookup
                        .is_value_type(&self.context, Some(&self.context))
                        == Some(true)
                    {
                        RootType::of_runtime(
                            RuntimeKind::ValuePointer,
                            Some(self.context.clone()),
                            None,
                            0,
                            None,
                        )
                    } else {
                        RootType::of(TypeConstraint::ManagedReference {
                            ty: Some(self.context.clone()),
                            evidence: EvidenceSet::empty(),
                        })
                    };
                }

                for parameter in self.model.parameters.iter() {
                    if parameter.source_value != Some(root.value) {
                        continue;
                    }

                    // ref / out / in：寄存器里是被指存储的地址。按值的大结构体交的是调用方那份拷贝的地址。
                    return match &parameter.ty {
                        TypeConstraint::ManagedByRef {
                            ty: Some(pointee), ..
                        } if self.lookup.is_value_type(pointee, Some(&self.context))
                            == Some(true) =>
                        {
                            RootType::of_runtime(
                                RuntimeKind::ValuePointer,
                                Some(pointee.clone()),
                                None,
                                0,
                                None,
                            )
                        }
                        value @ TypeConstraint::ManagedValue { ty: passed, .. }
                            if self.passed_by_address(value) =>
                        {
                            RootType::of_runtime(
                                RuntimeKind::ValuePointer,
                                Some(passed.clone()),
                                None,
                                0,
                                None,
                            )
                        }
                        _ => RootType::of(parameter.ty.clone()),
                    };
                }

                // il2cpp 每个托管方法末尾那个隐藏的 `const MethodInfo* method`。
                if self.model.runtime_method_value == Some(root.value) {
                    return RootType::of_runtime(
                        RuntimeKind::Method,
                        None,
                        Some(self.facts.method().method.clone()),
                        0,
                        None,
                    );
                }

                RootType::unknown(
                    if self.model.structure_return_value == Some(root.value)
                        || self.model.shared_generic_return_value == Some(root.value)
                    {
                        "root:return-buffer"
                    } else {
                        "root:entry-register"
                    },
                )
            }
            OriginRootKind::Memory => self.compute_memory_root(root),
            OriginRootKind::Phi | OriginRootKind::Select => self.compute_phi_select_root(root),
            OriginRootKind::Call => self.compute_call_root(root),
            OriginRootKind::SignExtended | OriginRootKind::ZeroExtended => {
                RootType::unknown("root:extended-scalar")
            }
            OriginRootKind::Computed => {
                let opcode_name = self
                    .facts
                    .definition_of(root.value)
                    .map(|(operation, _)| format!("{:?}", operation.opcode))
                    .unwrap_or_else(|| "?".to_string());
                RootType::unknown(format!("root:computed:{}", opcode_name))
            }
            OriginRootKind::EntryStack => RootType::unknown("root:stack"),
            _ => RootType::unknown("root:undefined"),
        }
    }

    fn compute_memory_root(&self, root: OriginRoot) -> RootType {
        let Some(site) = self.facts.load_of(root.value) else {
            return RootType::unknown("root:memory-without-site");
        };

        // 成对读（ldp）的第二颗在基址之后一个元素宽处：每颗值按自己的位移定性。
        let within = if site.values.len() > 1
            && let Some(position) = site.values.iter().position(|value| *value == root.value)
            && position > 0
        {
            position as i64 * (site.size / site.values.len() as i32) as i64
        } else {
            0
        };
        let mut address = self.facts.classify(&site.address);
        if address.kind == AddressKind::Image {
            // 镜像里的一格：usage 槽、il2cpp_defaults、GOT。由重定位与 global-metadata 定。
            let cell = self.image_cell((address.offset + within) as u64);
            if cell.is_known() || self.usages.is_none() {
                return cell;
            }

            // 没有运行时结构事实时退到按运算的 usage 解析。
            return match self
                .usages
                .as_ref()
                .and_then(|usages| usages.resolve_usage(self.facts.method(), &site.operation))
                .filter(|fact| fact.can_rewrite())
            {
                Some(usage) if usage.value.kind == crate::semantics::semantic_resolvers::MetadataUsageKind::StringLiteral => {
                    RootType::of(TypeConstraint::ManagedReference {
                        ty: Some(TypeKey::new("mscorlib.dll", "System", "String")),
                        evidence: EvidenceSet::empty(),
                    })
                }
                Some(usage) => RootType::unknown(format!(
                    "runtime:{:?}{}",
                    usage.value.kind,
                    if usage.value.is_slot_address { "-slot" } else { "" }
                )),
                None => cell,
            };
        }

        // 入口栈上的隐藏实参：单路读与成对读的每一路均按各自位移精确匹配。
        let lane_width = if site.values.is_empty() {
            0
        } else {
            site.size / site.values.len() as i32
        };
        if address.kind == AddressKind::Frame
            && lane_width == 8
            && site.size == lane_width * site.values.len() as i32
        {
            let at = address.offset + within;
            if self.model.runtime_method_stack_offset == Some(at) {
                return RootType::of_runtime(
                    RuntimeKind::Method,
                    None,
                    Some(self.facts.method().method.clone()),
                    0,
                    None,
                );
            }

            if self.model.shared_generic_return_stack_offset == Some(at) {
                return RootType::unknown("root:return-buffer");
            }
        }

        // 入口栈上栈传形参的家：整颗读出来的就是那个形参。
        if address.kind == AddressKind::Frame
            && let Some((stacked, indirect)) = self.stack_home_of(root)
        {
            return match &stacked.ty {
                TypeConstraint::ManagedValue { ty: copied, .. } if indirect => {
                    RootType::of_runtime(
                        RuntimeKind::ValuePointer,
                        Some(copied.clone()),
                        None,
                        0,
                        None,
                    )
                }
                TypeConstraint::ManagedByRef {
                    ty: Some(pointee), ..
                } if self.lookup.is_value_type(pointee, Some(&self.context)) == Some(true) => {
                    RootType::of_runtime(
                        RuntimeKind::ValuePointer,
                        Some(pointee.clone()),
                        None,
                        0,
                        None,
                    )
                }
                _ if indirect => RootType::unknown("via:indirect-stack-argument"),
                _ => RootType::of(stacked.ty.clone()),
            };
        }

        // 从帧格整格读回的值就是存进去的那颗（唯一到达的存储）：定性照它的。
        if address.kind == AddressKind::Frame {
            let stored_root_form = LinearForm::root(root, 64);
            if let Some((stored, moved)) = self.through(&stored_root_form).try_single_root()
                && moved == 0
                && stored != root
            {
                return self.type_of(stored);
            }

            let field_width = if site.values.is_empty() {
                site.size
            } else {
                site.size / site.values.len() as i32
            };
            if let Some(frame_field) =
                self.frame_struct_field_at(address.offset + within, field_width)
            {
                return frame_field;
            }

            return RootType::unknown("via:frame");
        }

        // 地址里从帧格读回的基址换成存进去的那颗之后再看。
        let through = self.through(&site.address);
        address = self.facts.classify(&through);

        // 接口位移表 / 虚表里按下标算出来的一格（见 OriginTypes.InterfaceDispatch）。
        if matches!(address.kind, AddressKind::Rooted | AddressKind::Indexed)
            && let Some(dispatched) = self.dispatch_cell(&site, &through.offset(within))
        {
            return dispatched;
        }
        if address.kind != AddressKind::Rooted {
            return RootType::unknown(match address.kind {
                AddressKind::Frame => "via:frame",
                AddressKind::StackRegion => "via:stack-region",
                AddressKind::Indexed => "via:indexed",
                _ => "via:unknown-address",
            });
        }

        let offset = address.offset + within;
        let owner = self.type_of(address.base);
        if owner.runtime == Some(RuntimeKind::ValuePointer)
            && let Some(pointed) = &owner.subject
        {
            return match self
                .lookup
                .find_instance_field(pointed, offset, Some(&self.context))
            {
                Some(member) => RootType::of(member.ty.clone()),
                None => RootType::unknown("via:value-field-missing"),
            };
        }

        // ref / out / in 指着一格引用类型的存储：整格读出来的就是那个类型的引用。
        if let Some(TypeConstraint::ManagedByRef {
            ty: Some(referent), ..
        }) = &owner.ty
            && offset == 0
            && site.values.len() == 1
            && site.size
                == self
                    .runtime
                    .as_ref()
                    .and_then(|runtime| runtime.runtime_layout())
                    .map(|layout| layout.pointer_size as i32)
                    .unwrap_or(8)
            && self.is_reference_here(referent) == Some(true)
        {
            return RootType::of(TypeConstraint::ManagedReference {
                ty: Some(referent.clone()),
                evidence: EvidenceSet::empty(),
            });
        }

        if owner.runtime.is_some() {
            return self.runtime_member(&owner, offset, Some(address.base));
        }

        let object_type = match owner.object() {
            Some(ty) => ty,
            None => {
                // 放在通用寄存器里的 ≤16 字节值类型：若偏移 0 上是一枚托管引用字段，
                // 对它解引用读的是那颗引用所指对象的 klass（位移 0）或字段（位移 > 0）。
                match &owner.ty {
                    Some(TypeConstraint::ManagedValue { ty: value_type, .. })
                        if self.leading_reference_field(value_type).is_some() =>
                    {
                        self.leading_reference_field(value_type).unwrap()
                    }
                    _ => {
                        return RootType::unknown(
                            owner
                                .reason
                                .clone()
                                .unwrap_or_else(|| Arc::from("via:base-not-object")),
                        );
                    }
                }
            }
        };

        // 对象头的第一格是它的 klass（Il2CppObject 的布局；实例字段从对象头之后起）。
        if offset == 0
            && site.values.len() == 1
            && site.size
                == self
                    .runtime
                    .as_ref()
                    .and_then(|runtime| runtime.runtime_layout())
                    .map(|layout| layout.pointer_size as i32)
                    .unwrap_or(8)
        {
            return RootType::of_runtime(
                RuntimeKind::ObjectKlass,
                Some(object_type),
                None,
                0,
                None,
            );
        }

        match self
            .lookup
            .find_instance_field(&object_type, offset, Some(&self.context))
        {
            Some(field) => RootType::of(field.ty.clone()),
            None => RootType::unknown("via:field-missing"),
        }
    }

    fn compute_phi_select_root(&self, root: OriginRoot) -> RootType {
        let Some((operation, _)) = self
            .facts
            .definition_of(root.value)
            .map(|(operation, index)| (operation.clone(), index))
        else {
            return RootType::unknown("root:phi-without-definition");
        };

        let inputs: Vec<SsaValueId> = if root.kind == OriginRootKind::Phi {
            operation
                .phi_inputs
                .iter()
                .map(|input| input.value)
                .collect()
        } else {
            let skip = operation.inputs.len().saturating_sub(2);
            operation.inputs.iter().skip(skip).copied().collect()
        };
        let mut joined: Option<RootType> = None;
        // 环上的那几路每转一圈把指针挪多少：别的路定了性之后核对「挪了还是不是同一种东西」。
        let mut strides: Vec<i64> = Vec::new();
        for input in inputs {
            let form = self.facts.form_of(input);
            // 这一路是 null（常数 0）：对类型没有约束。
            if form.is_constant() && form.constant() == 0 {
                continue;
            }

            let mut arm: RootType;
            match form.try_single_root() {
                None => {
                    // 不止一个根：只有按下标算出来的「虚表里的一格」说得清。
                    if !matches!(self.invoke_data_at(&self.through(&form)), Some((_, 0))) {
                        return RootType::unknown("root:phi-of-interior");
                    }
                    let (slotted, _) = self.invoke_data_at(&self.through(&form)).unwrap();
                    arm =
                        RootType::of_runtime(RuntimeKind::InvokeData, None, Some(slotted), 0, None);
                }
                Some((inner, offset)) => {
                    arm = self.type_of(inner);
                    if arm.reason.as_deref() == Some("cycle") {
                        strides.push(offset);
                        continue;
                    }

                    if !arm.is_known() {
                        return if offset == 0 {
                            arm
                        } else {
                            RootType::unknown("root:phi-of-interior")
                        };
                    }

                    match self.shifted(&arm, offset) {
                        Some(moved) => arm = moved,
                        None => return RootType::unknown("root:phi-of-interior"),
                    }
                }
            }

            if let Some(seen) = &joined
                && !seen.same_as(&arm)
            {
                // 两个分支都是托管引用类型时，沿类型层次求公共基类。
                if let (Some(left_type), Some(right_type)) = (seen.object(), arm.object())
                    && let Some(supertype) =
                        self.lookup.common_supertype(&[left_type, right_type], None)
                {
                    joined = Some(RootType::of(TypeConstraint::ManagedReference {
                        ty: Some(supertype),
                        evidence: EvidenceSet::empty(),
                    }));
                    continue;
                }

                return RootType::unknown("root:phi-mixed");
            }

            joined = Some(arm);
        }

        let Some(settled) = joined else {
            return if !strides.is_empty() && strides.iter().any(|stride| *stride != 0) {
                RootType::unknown("root:phi-of-interior")
            } else {
                RootType::unknown("cycle")
            };
        };

        if strides.is_empty()
            || strides.iter().all(|stride| {
                self.shifted(&settled, *stride)
                    .is_some_and(|kept| kept.same_as(&settled))
            })
        {
            settled
        } else {
            RootType::unknown("root:phi-of-interior")
        }
    }

    fn compute_call_root(&self, root: OriginRoot) -> RootType {
        // 被调方的机器码证明它把入口 x0 原样交回：x0 里的结果就是交进去的那颗值。
        if self.runtime.is_some()
            && let Some((returning, register)) = self.facts.call_of(root.value)
            && register == "x0"
            && let Some(site) = OriginFacts::call_address(&returning)
            && self
                .runtime
                .as_ref()
                .unwrap()
                .call_returns_first_argument(site)
            && let Some(slots) = self.slots_of(&returning)
            && let Some(first) = slots.iter().position(|slot| slot.as_ref() == "x0")
            && first < returning.inputs.len()
        {
            return match self
                .facts
                .form_of(returning.inputs[first])
                .try_single_root()
            {
                Some((passed, 0)) => self.type_of(passed),
                _ => RootType::unknown("root:call-returns-interior"),
            };
        }

        // 运行时 helper 的结果：新分配的对象、转换 / 判型交回的引用，是类实参说的那个类的对象。
        if let Some((made, register)) = self.facts.call_of(root.value)
            && register == "x0"
            && let Some(helper) = self
                .helper_of
                .as_ref()
                .and_then(|helper_of| helper_of(&made))
            && matches!(
                helper.operation,
                RuntimeOperation::ObjectNew
                    | RuntimeOperation::CastClass
                    | RuntimeOperation::IsInst
            )
            && let Some(created) = self.helper_class_argument(&made, &helper)
        {
            return RootType::of(TypeConstraint::ManagedReference {
                ty: Some(created),
                evidence: EvidenceSet::empty(),
            });
        }

        // 元数据初始化 helper：把 usage 槽初始化好，交回槽里的那颗值。
        if let Some((initializing, register)) = self.facts.call_of(root.value)
            && register == "x0"
            && let Some(initializer) = self
                .helper_of
                .as_ref()
                .and_then(|helper_of| helper_of(&initializing))
            && initializer.operation == RuntimeOperation::MetadataInit
        {
            let position = if initializer.argument_map.is_empty() {
                0
            } else {
                initializer.argument_map[0]
            };
            let register_name = format!("x{}", position);
            if let Some(slots) = self.slots_of(&initializing)
                && let Some(slot_input) =
                    slots.iter().position(|slot| slot.as_ref() == register_name)
                && slot_input < initializing.inputs.len()
            {
                let slot = self
                    .facts
                    .classify(&self.through(&self.facts.form_of(initializing.inputs[slot_input])));
                return match slot.kind {
                    AddressKind::Image => self.image_cell(slot.offset as u64),
                    AddressKind::Rooted => {
                        self.runtime_member(&self.type_of(slot.base), slot.offset, Some(slot.base))
                    }
                    _ => RootType::unknown("root:metadata-init-of-unknown-slot"),
                };
            }
        }

        // 取虚方法的 helper：交回的是 obj 的类在 method 那一槽上的覆写。
        if let Some((dispatching, register)) = self.facts.call_of(root.value)
            && register == "x0"
            && let Some(helper) = self
                .helper_of
                .as_ref()
                .and_then(|helper_of| helper_of(&dispatching))
            && helper.operation == RuntimeOperation::Virtual
            && let Some(slots) = self.slots_of(&dispatching)
            && let Some(second) = slots.iter().position(|slot| slot.as_ref() == "x1")
            && second < dispatching.inputs.len()
        {
            let classified = self
                .facts
                .classify(&self.through(&self.facts.form_of(dispatching.inputs[second])));
            if classified.kind == AddressKind::Rooted && classified.offset == 0 {
                let declared_type = self.type_of(classified.base);
                if declared_type.runtime == Some(RuntimeKind::Method)
                    && let Some(slotted) = declared_type.method.clone()
                {
                    return RootType::of_runtime(
                        RuntimeKind::VirtualMethod,
                        None,
                        Some(slotted),
                        0,
                        None,
                    );
                }
            }
        }

        // 接口派发的查询 helper：交回的是虚表里那个接口方法的一格。
        if let Some((looking, register)) = self.facts.call_of(root.value)
            && register == "x0"
            && let Some(looked) = self.interface_lookup_result(&looking)
        {
            return RootType::of_runtime(RuntimeKind::InvokeData, None, Some(looked), 0, None);
        }

        // 调用结果按被调方的签名。只认首个结果寄存器（x0 / v0）。
        let Some((call, index)) = self
            .facts
            .definition_of(root.value)
            .map(|(operation, index)| (operation.clone(), index))
        else {
            return RootType::unknown("root:call-unresolved");
        };

        let resolved = self.resolved_call_of(&call)
            .filter(|fact| fact.can_rewrite());
        let Some(target) = resolved else {
            // 经 MethodInfo 调的：认得出是哪个方法时，结果按它的签名（只认交回引用的）。
            let invoked = if index == 0 {
                self.called_through_method_info(&call)
                    .or_else(|| self.called_through_invoke_data(&call))
            } else {
                None
            };
            return match invoked {
                Some(invoked) => {
                    let returned = self.method_return_type(&invoked);
                    match &returned {
                        Some(TypeConstraint::ManagedReference {
                            ty: Some(result), ..
                        }) if self.lookup.is_value_type(result, Some(&self.context))
                            == Some(false) =>
                        {
                            RootType::of(returned.clone().unwrap())
                        }
                        _ => RootType::unknown("root:call-unresolved"),
                    }
                }
                None => RootType::unknown("root:call-unresolved"),
            };
        };

        if index != 0 {
            return RootType::unknown("root:call-second-register");
        }

        match &target.value.return_type {
            Some(returned) if !matches!(returned, TypeConstraint::Unknown { .. }) => {
                RootType::of(returned.clone())
            }
            _ => RootType::unknown("root:call-untyped-result"),
        }
    }

    /// 放在通用寄存器里的 ≤16 字节值类型：若偏移 0 上是一枚托管引用字段，返回该引用的类型。
    fn leading_reference_field(&self, value_type: &TypeKey) -> Option<TypeKey> {
        if self.lookup.is_value_type(value_type, Some(&self.context)) != Some(true) {
            return None;
        }
        let size = self
            .lookup
            .unboxed_instance_size(value_type, Some(&self.context))?;
        if !(size > 0 && size <= 16) {
            return None;
        }

        let mut current = value_type.clone();
        for _depth in 0..4 {
            let field = self
                .lookup
                .find_instance_field(&current, 0, Some(&self.context))?;
            match &field.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(reference),
                    ..
                } => {
                    return Some(reference.clone());
                }
                TypeConstraint::ManagedValue { ty: inner, .. }
                    if self.lookup.is_value_type(inner, Some(&self.context)) == Some(true) =>
                {
                    current = inner.clone();
                    continue;
                }
                _ => return None,
            }
        }

        None
    }

    fn is_void(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void")
    }
}

pub(crate) const OPTIMISTIC_ARGUMENTS: i32 = 4;
pub(crate) const INCOMING_ARGUMENT_WINDOW: i32 = 4096;
pub(crate) const MAXIMUM_TIGHTENINGS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TightenAnswer {
    Effect(Option<(FrameCallEffect, i32)>),
    Memory(Option<FrameMemoryCall>),
}

fn format_offset_hash_pub(offset: i64) -> String {
    if offset >= 0 {
        format!("+{}", offset)
    } else {
        format!("{}", offset)
    }
}

/// 非 HFA/HVA、大于 16 字节：AAPCS64 间接结果。(`Metadata.ValueTypeAbiLayout.IsIndirectStructureReturn`)
pub(crate) fn is_indirect_structure_return(
    ty: Option<&khymics_frontend::disasm::aapcs64_models::Aapcs64Type>,
) -> bool {
    match ty {
        Some(ty) => {
            ty.kind == khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Aggregate
                && ty.size > 16
                && !ty.is_homogeneous_aggregate()
        }
        None => false,
    }
}

impl OriginTypesShared {
    /// 这颗值是不是运行时自己的结构指针里「填好之后不为空」的那几种。
    pub(crate) fn is_established_pointer(&self, value: SsaValueId) -> bool {
        let form = self.facts.form_of(value);
        let through = if form.width() != 64
            || form
                .terms()
                .iter()
                .all(|(term, _)| term.kind != OriginRootKind::Memory)
        {
            form
        } else {
            self.through(&form)
        };
        let Some((root, offset)) = through.try_single_root() else {
            return false;
        };
        if offset != 0 {
            return false;
        }
        matches!(
            self.type_of(root).runtime,
            Some(
                RuntimeKind::Klass
                    | RuntimeKind::ObjectKlass
                    | RuntimeKind::Method
                    | RuntimeKind::VirtualMethod
                    | RuntimeKind::InvokeData
                    | RuntimeKind::ClassRgctx
                    | RuntimeKind::MethodRgctx
                    | RuntimeKind::StaticStorage
                    | RuntimeKind::FieldTable
                    | RuntimeKind::Field
            )
        )
    }

    /// 这颗值是指进运行时结构里的指针时，给出来历描述；不是为空。
    pub(crate) fn runtime_pointer_key(&self, value: SsaValueId) -> Option<String> {
        let form = self.facts.form_of(value);
        let form = if form.width() != 64
            || form
                .terms()
                .iter()
                .all(|(term, _)| term.kind != OriginRootKind::Memory)
        {
            form
        } else {
            self.through(&form)
        };
        for (root, coefficient) in form.terms().iter() {
            if *coefficient == 1
                && let Some(kind) = self.type_of(*root).runtime
                && !matches!(
                    kind,
                    RuntimeKind::ValuePointer | RuntimeKind::TypeHandle | RuntimeKind::ImagePointer
                )
            {
                return Some(self.provenance_form(&form, 6));
            }
        }

        None
    }

    fn provenance_form(&self, form: &LinearForm, depth: i32) -> String {
        let mut parts: Vec<String> = Vec::new();
        for (root, coefficient) in form.terms().iter() {
            let text = self.provenance_root(*root, depth);
            parts.push(if *coefficient == 1 {
                text
            } else {
                format!("{}*{}", coefficient, text)
            });
        }

        if form.constant() != 0 || parts.is_empty() {
            parts.push(format!("0x{:X}", form.constant()));
        }

        parts.join(" + ")
    }

    fn provenance_root(&self, root: OriginRoot, depth: i32) -> String {
        match root.kind {
            OriginRootKind::Memory if depth > 0 => match self.facts.load_of(root.value) {
                Some(site) => format!(
                    "[{}]",
                    self.provenance_form(&self.through(&site.address), depth - 1)
                ),
                None => self.facts.describe(&LinearForm::root(root, 64), 0),
            },
            OriginRootKind::Phi if depth > 0 => {
                let Some((merge, _)) = self.facts.definition_of(root.value) else {
                    return format!("φ({})", root.value);
                };
                let mut same: Option<String> = None;
                for input in merge.phi_inputs.iter() {
                    if input.value == root.value {
                        continue;
                    }

                    let arm = self.provenance_form(
                        &self.through(&self.facts.form_of(input.value)),
                        depth - 1,
                    );
                    if same.is_some_and(|existing| existing != arm) {
                        return format!("φ({})", root.value);
                    }

                    same = Some(arm);
                }

                same.unwrap_or_else(|| format!("φ({})", root.value))
            }
            _ => self.facts.describe(&LinearForm::root(root, 64), 0),
        }
    }

    /// 调用的第 `input` 个输入是不是被调方签名里的接收者 / 形参、而且这次调用有返回值。
    pub(crate) fn result_depends_on_argument(&self, call: &SsaOperation, input: i32) -> bool {
        let Some(target) = self.resolved_call_of(call)
            .filter(|fact| fact.can_rewrite())
            .map(|fact| fact.value)
        else {
            return false;
        };
        let Some(returned) = &target.return_type else {
            return false;
        };
        if matches!(
            returned,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) || Self::is_void(returned)
        {
            return false;
        }

        target.receiver_input_index == Some(input)
            || target
                .argument_input_indices
                .iter()
                .any(|index| *index == input)
    }

    /// 调用的第 `input` 个输入是不是真交给被调方的实参。
    pub(crate) fn is_real_argument(&self, call: &SsaOperation, input: i32) -> bool {
        let slots = self.slots_of(call);
        self.is_real_argument_with_slots(call, input, slots.as_deref())
    }

    pub(crate) fn is_real_argument_with_slots(
        &self,
        call: &SsaOperation,
        input: i32,
        slots: Option<&[Arc<str>]>,
    ) -> bool {
        let Some(slots) = slots else {
            return true;
        };
        if input < 0 || input as usize >= slots.len() {
            return true;
        }

        let slot = &slots[input as usize];
        let general = if slot.len() >= 2 && slot.as_bytes()[0] == b'x' {
            slot[1..].parse::<i32>().unwrap_or(-1)
        } else {
            -1
        };
        if let Some(helper) = self.helper_of_call(call)
        {
            // helper 的操作数表是那条 IL 指令的操作数表，不是被调函数的形参表。
            let mut operands: i32 = match helper.operation {
                RuntimeOperation::Unbox
                | RuntimeOperation::CastClass
                | RuntimeOperation::IsInst
                | RuntimeOperation::Box
                | RuntimeOperation::ArrayNew
                | RuntimeOperation::IsAssignableFrom
                | RuntimeOperation::Exchange
                | RuntimeOperation::ArrayElementLoad => 2,
                RuntimeOperation::ObjectNew
                | RuntimeOperation::ClassInit
                | RuntimeOperation::TypeInit
                | RuntimeOperation::MetadataInit
                | RuntimeOperation::NullCheck
                | RuntimeOperation::MemoryBarrier
                | RuntimeOperation::Terminate
                | RuntimeOperation::UnwindResume => 1,
                RuntimeOperation::WriteBarrier
                | RuntimeOperation::CompareExchange
                | RuntimeOperation::Rgctx
                | RuntimeOperation::FieldData => 3,
                _ => 2,
            };
            let from_map = if helper.argument_map.is_empty() {
                0
            } else {
                std::cmp::max(
                    helper
                        .argument_map
                        .iter()
                        .copied()
                        .max()
                        .map(|max| max + 1)
                        .unwrap_or(0),
                    helper.argument_map.len() as i32,
                )
            };
            operands = std::cmp::max(
                operands,
                std::cmp::max(helper.argument_count.unwrap_or(0), from_map),
            );
            return general >= 0 && general < std::cmp::min(8, operands);
        }

        if let Some(direct) = CallSlots::direct_target(call)
            && let Some(entry_uses) = self.entry_uses.as_ref()
            && let Some(use_slots) = entry_uses.entry_use(direct)
        {
            return use_slots.reads(slot);
        }

        if let Some(target) = self.resolved_call_of(call)
            .filter(|fact| fact.can_rewrite())
            .map(|fact| fact.value)
        {
            if target.receiver_input_index == Some(input)
                || target
                    .argument_input_indices
                    .iter()
                    .any(|index| *index == input)
            {
                return true;
            }

            // 签名里最后一颗通用寄存器之后的那一颗：隐藏的 MethodInfo*。
            let last = target
                .argument_input_indices
                .iter()
                .copied()
                .chain(std::iter::once(target.receiver_input_index.unwrap_or(-1)))
                .filter(|index| {
                    *index >= 0
                        && (*index as usize) < slots.len()
                        && slots[*index as usize].starts_with('x')
                        && slots[*index as usize].as_ref() != "x8"
                })
                .max()
                .unwrap_or(-1);
            return (0..=7).contains(&general) && input == last + 1;
        }

        CallSlots::direct_target(call).is_some()
    }

    /// 被调方的机器码证明它把入口 x0 原样交回的调用：交进去的那颗值。
    pub(crate) fn returned_argument(&self, call: &SsaOperation) -> Option<SsaValueId> {
        let runtime = self.runtime.as_ref()?;
        let site = OriginFacts::call_address(call)?;
        if !runtime.call_returns_first_argument(site) {
            return None;
        }
        let slots = self.slots_of(call)?;
        let first = slots.iter().position(|slot| slot.as_ref() == "x0")?;
        if first < call.inputs.len() {
            Some(call.inputs[first])
        } else {
            None
        }
    }

    fn indirect_dispatch_signature(
        &self,
        call: &SsaOperation,
    ) -> Option<(MethodKey, bool, TypeConstraint, Arc<[TypeConstraint]>)> {
        // lookup must also be an IMethodReturnTypeLookup (same adapter in C#);
        // in Rust those methods live on IInstanceFieldLookup directly.
        let (invoked, is_static, method_register): (MethodKey, bool, Option<i32>) =
            if let Some(virtual_method) = self.called_through_invoke_data(call) {
                (virtual_method, false, None)
            } else if let Some((pointed, passed_register)) = self.called_method_pointer(call)
                && passed_register.is_some()
                && let Some(declared_static) = self.lookup.method_is_static(&pointed)
            {
                (pointed, declared_static, passed_register)
            } else if let Some((direct, direct_register)) =
                self.called_direct_with_method_info(call)
                && let Some(direct_static) = self.lookup.method_is_static(&direct)
            {
                (direct, direct_static, Some(direct_register))
            } else {
                return None;
            };

        let return_type = self.method_return_type(&invoked)?;
        if FullySharedGenericAbi::is_fully_shared_generic_method(&invoked)
            || matches!(
                return_type,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            )
        {
            return None;
        }
        let parameters = self.method_parameter_types(&invoked)?;
        if parameters.iter().any(|ty| {
            matches!(
                ty,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            )
        }) {
            return None;
        }

        if let Some(observed_method_register) = method_register {
            let return_varies = matches!(&return_type, TypeConstraint::ManagedValue { ty, .. } if FullySharedGenericAbi::layout_varies_with_shared_lookup(ty, Some(self.lookup.as_ref()), Some(&self.context)));
            let params_vary = parameters.iter().any(|ty| {
                matches!(ty, TypeConstraint::ManagedValue { ty: key, .. } if FullySharedGenericAbi::layout_varies_with_shared_lookup(key, Some(self.lookup.as_ref()), Some(&self.context)))
            });
            if return_varies || params_vary {
                return None;
            }

            let parameter_list: Vec<(i32, String, TypeConstraint)> = parameters
                .iter()
                .enumerate()
                .map(|(index, ty)| (index as i32, format!("p{}", index), ty.clone()))
                .collect();
            let locations = IncomingStackArgumentFolding::parameter_locations(
                is_static,
                &return_type,
                &parameter_list,
                self.abi_classifier(),
            );
            if !parameters.is_empty() && locations.len() != parameters.len() {
                return None;
            }

            let mut max_general: i32 = if is_static { -1 } else { 0 };
            for (_, location) in &locations {
                for register in &location.registers {
                    if register.len() == 2
                        && register.as_bytes()[0] == b'x'
                        && (b'0'..=b'7').contains(&register.as_bytes()[1])
                    {
                        max_general =
                            std::cmp::max(max_general, (register.as_bytes()[1] - b'0') as i32);
                    }
                }
            }

            if observed_method_register != max_general + 1 {
                return None;
            }
        }

        Some((invoked, is_static, return_type, parameters))
    }

    fn indirect_dispatch_frame_effect(
        &self,
        call: &SsaOperation,
        slot: &str,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        let (method, is_static, return_type, parameters) =
            self.cached_indirect_dispatch_signature(call)?;

        if slot == "x8" {
            return match &return_type {
                TypeConstraint::ManagedValue { ty: key, .. } => self
                    .indirect_return_size(key, &return_type)
                    .map(|size| (FrameCallEffect::Defines, size)),
                _ => None,
            };
        }

        if !is_static && slot == "x0" {
            if self
                .lookup
                .is_value_type(&method.declaring_type, Some(&self.context))
                == Some(true)
                && let Some(own) = self
                    .lookup
                    .unboxed_instance_size(&method.declaring_type, Some(&self.context))
                    .filter(|size| *size > 0)
            {
                return if self.call_may_retain_by_ref_address(
                    Some(&method.declaring_type),
                    Some(&return_type),
                    &parameters,
                ) {
                    None
                } else {
                    Some((FrameCallEffect::MayWrite, own))
                };
            }

            return self.fake_box_receiver_effect(call, &method, offset);
        }

        let parameter_list: Vec<(i32, String, TypeConstraint)> = parameters
            .iter()
            .enumerate()
            .map(|(index, ty)| (index as i32, format!("p{}", index), ty.clone()))
            .collect();
        let locations = IncomingStackArgumentFolding::parameter_locations(
            is_static,
            &return_type,
            &parameter_list,
            self.abi_classifier(),
        );
        for (index, location) in &locations {
            if location.registers.is_empty()
                || !location.registers.iter().any(|register| register == slot)
            {
                continue;
            }

            return match &parameters[*index as usize] {
                TypeConstraint::ManagedValue { ty: passed, .. }
                    if (location.kind
                        == khymics_frontend::disasm::aapcs64_models::Aapcs64LocationKind::IndirectGeneralRegister
                        || (location.kind
                            == khymics_frontend::disasm::aapcs64_models::Aapcs64LocationKind::GeneralRegisters
                            && location.registers.len() == 1
                            && self.passed_by_address(&parameters[*index as usize])))
                        && self
                            .lookup
                            .is_value_type(passed, Some(&self.context))
                            .is_some() =>
                {
                    self.lookup
                        .unboxed_instance_size(passed, Some(&self.context))
                        .filter(|bytes| *bytes > 0)
                        .map(|bytes| (FrameCallEffect::Reads, bytes))
                }
                TypeConstraint::ManagedByRef { .. } => {
                    if self.call_may_retain_by_ref_address(
                        Some(&method.declaring_type),
                        Some(&return_type),
                        &parameters,
                    ) {
                        None
                    } else {
                        self.by_reference(&parameters[*index as usize])
                    }
                }
                _ => None,
            };
        }

        None
    }

    fn is_not_passed_to_indirect_dispatch(&self, call: &SsaOperation, input: i32) -> bool {
        let Some(slots) = self.slots_of(call) else {
            return false;
        };
        if input < 0 || input as usize >= slots.len() {
            return false;
        }
        let Some((_, is_static, return_type, parameters)) = self.cached_indirect_dispatch_signature(call)
        else {
            return false;
        };

        let slot = &slots[input as usize];
        if slot.as_ref() == "x8" {
            let TypeConstraint::ManagedValue { ty: key, .. } = &return_type else {
                return true;
            };
            let managed = TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: EvidenceSet::empty(),
            };
            return self
                .abi_classifier()
                .and_then(|abi| abi.try_classify_value_type_return(&managed))
                .is_some_and(|layout| !is_indirect_structure_return(Some(&layout)));
        }

        if slot.len() != 2
            || slot.as_bytes()[0] != b'x'
            || !(b'0'..=b'7').contains(&slot.as_bytes()[1])
        {
            return false;
        }

        if parameters.iter().any(|ty| {
            matches!(ty, TypeConstraint::ManagedValue { ty: key, .. } if FullySharedGenericAbi::layout_varies_with_shared_lookup(key, Some(self.lookup.as_ref()), Some(&self.context)))
        }) {
            return false;
        }

        let parameter_list: Vec<(i32, String, TypeConstraint)> = parameters
            .iter()
            .enumerate()
            .map(|(index, ty)| (index as i32, format!("p{}", index), ty.clone()))
            .collect();
        let locations = IncomingStackArgumentFolding::parameter_locations(
            is_static,
            &return_type,
            &parameter_list,
            self.abi_classifier(),
        );
        if !parameters.is_empty() && locations.len() != parameters.len() {
            return false;
        }

        // 实例方法 x0 是 this；各形参占用的通用寄存器之后紧接一个隐藏的 MethodInfo* 实参寄存器。
        let mut max_general: i32 = if is_static { -1 } else { 0 };
        for (_, location) in &locations {
            for register in &location.registers {
                if register.len() == 2
                    && register.as_bytes()[0] == b'x'
                    && (b'0'..=b'7').contains(&register.as_bytes()[1])
                {
                    max_general =
                        std::cmp::max(max_general, (register.as_bytes()[1] - b'0') as i32);
                }
            }
        }

        (slot.as_bytes()[1] - b'0') as i32 > max_general + 1
    }

    /// il2cpp 在栈上构造 `Il2CppFakeBox<T>` 直接调用 System.Enum / ValueType / Object 的非虚检查方法。
    fn fake_box_receiver_effect(
        &self,
        call: &SsaOperation,
        method: &MethodKey,
        offset: i64,
    ) -> Option<(FrameCallEffect, i32)> {
        let declaring = &method.declaring_type;
        if declaring.namespace.as_ref() != "System"
            || !matches!(declaring.name.as_ref(), "Enum" | "ValueType" | "Object")
            || !matches!(
                method.name.as_ref(),
                "ToString"
                    | "GetHashCode"
                    | "GetType"
                    | "GetTypeCode"
                    | "HasFlag"
                    | "Equals"
                    | "CompareTo"
            )
        {
            return None;
        }

        if let Some(header) = self
            .runtime
            .as_ref()
            .and_then(|runtime| runtime.runtime_layout())
            .and_then(|layout| layout.object_header_size)
            .filter(|header| *header > 0)
            && let Some(boxed) = self.fake_box_type_at(call, offset)
            && let Some(payload) = self
                .lookup
                .unboxed_instance_size(&boxed, Some(&self.context))
                .filter(|size| *size > 0)
        {
            return Some((FrameCallEffect::Reads, (header + payload as i64) as i32));
        }

        Some((
            FrameCallEffect::Reads,
            super::frame_contents::UNKNOWN_EXTENT,
        ))
    }

    fn fake_box_type_at(&self, call: &SsaOperation, offset: i64) -> Option<TypeKey> {
        let resolver = self.state.borrow().resolver.clone();
        if let Some(resolver) = resolver
            && resolver.is_usable
        {
            let reaching = resolver.reaching_at(call, offset, offset + 8);
            let mut agreed: Option<TypeKey> = None;
            if !reaching.is_empty() {
                for definition in &reaching {
                    let stored_ok = definition.kind
                        == super::frame_contents::FrameDefinitionKind::Store
                        && definition.start == offset
                        && definition.end == offset + 8
                        && definition.value.is_some();
                    if !stored_ok {
                        agreed = None;
                        break;
                    }
                    let stored = definition.value.unwrap();
                    let form = self.through(&self.facts.form_of(stored));
                    let Some((root, disp)) = form.try_single_root() else {
                        agreed = None;
                        break;
                    };
                    if disp != 0 {
                        agreed = None;
                        break;
                    }
                    let root_type = self.type_of(root);
                    if root_type.runtime != Some(RuntimeKind::Klass) {
                        agreed = None;
                        break;
                    }
                    let Some(klass) = root_type.subject.clone() else {
                        agreed = None;
                        break;
                    };
                    if agreed.is_some_and(|prior| prior != klass) {
                        agreed = None;
                        break;
                    }
                    agreed = Some(klass);
                }

                if agreed.is_some() {
                    return agreed;
                }
            }
        }

        let block_id = self.facts.block_of(call)?;
        let block = self.facts.method().blocks.get(&block_id)?;
        let index = block
            .operations
            .iter()
            .position(|operation| operation_key(operation) == operation_key(call))?;
        for i in (0..index).rev() {
            let op = &block.operations[i];
            if op.opcode != MachineOpcode::Store {
                continue;
            }
            let Some(site) = self.facts.site_of_operation(op) else {
                continue;
            };
            if site.values.is_empty() {
                continue;
            }
            let classified = self.facts.classify(&site.address);
            if classified.kind == AddressKind::Frame
                && classified.offset == offset
                && let Some((root, disp)) = self
                    .through(&self.facts.form_of(site.values[0]))
                    .try_single_root()
                && disp == 0
            {
                let root_type = self.type_of(root);
                if root_type.runtime == Some(RuntimeKind::Klass) {
                    return root_type.subject.clone();
                }
            }
        }

        None
    }

    /// 读自只读运行时结构或元数据 usage 槽的 64 位值绝不是当前栈帧地址。
    pub(crate) fn load_is_not_a_frame_address(
        &self,
        _load: &SsaOperation,
        site: &MemorySite,
    ) -> bool {
        if self.reads_runtime_structure(site) {
            return true;
        }

        let classified = self.classify(&site.address);
        classified.kind == AddressKind::Image && {
            let cell = self.image_cell(classified.offset as u64);
            cell.runtime.is_some()
                || matches!(cell.ty, Some(TypeConstraint::ManagedReference { .. }))
        }
    }
}
