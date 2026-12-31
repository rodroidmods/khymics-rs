//! Port of `Khymics.Decompiler/Semantics/SemanticResolvers.cs`
//! (models and resolver interfaces; implementations are the Semantics wave).

use std::sync::Arc;

use khymics_core::evidence::{EvidenceSet, ProvenFact};
use khymics_core::ir::{
    CallDispatch, MachineOperation, SsaMethod, SsaOperation, SsaValue, SsaValueId, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};
use khymics_frontend::disasm::aapcs64_models::Aapcs64Type;
use khymics_frontend::disasm::instruction_substitution::InvokedCallLayout;

#[derive(Clone, Debug)]
pub struct SemanticParameterModel {
    pub index: i32,
    pub name: Arc<str>,
    pub ty: TypeConstraint,
    pub source_value: Option<SsaValueId>,
    /// 该参数占用的全部入口寄存器对应的 SSA 值。标量参数只有一个（等于 `SourceValue`）；
    /// struct/HFA 参数散在多个寄存器上（`Color` 占 v0-v3）。
    pub component_values: Arc<[SsaValueId]>,
}

impl SemanticParameterModel {
    pub fn new(
        index: i32,
        name: impl Into<Arc<str>>,
        ty: TypeConstraint,
        source_value: Option<SsaValueId>,
    ) -> Self {
        Self {
            index,
            name: name.into(),
            ty,
            source_value,
            component_values: Arc::from(Vec::<SsaValueId>::new()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SemanticMethodModel {
    pub is_static: bool,
    pub return_type: TypeConstraint,
    pub parameters: Arc<[SemanticParameterModel]>,
    pub receiver_value: Option<SsaValueId>,
    /// il2cpp 每个托管方法最后那个隐藏的 `const MethodInfo* method`（不是 C# 形参）。
    pub runtime_method_value: Option<SsaValueId>,
    /// 完整泛型共享返回 `T` 时，紧挨 `MethodInfo*` 前面那个 `void* il2cppRetVal`。
    pub shared_generic_return_value: Option<SsaValueId>,
    /// AAPCS64 大于 16 字节非 HFA 值类型返回的隐藏入口 `x8`。
    pub structure_return_value: Option<SsaValueId>,
    /// 隐藏的 `MethodInfo*` 落在入口栈上时相对入口 sp 的位移。
    pub runtime_method_stack_offset: Option<i64>,
    pub shared_generic_return_stack_offset: Option<i64>,
}

impl SemanticMethodModel {
    /// 完全共享返回 T：结果写进调用方给的 `il2cppRetVal`（寄存器里或入口栈上都一样），`ret` 不交值。
    pub fn returns_through_shared_buffer(&self) -> bool {
        self.shared_generic_return_value.is_some()
            || self.shared_generic_return_stack_offset.is_some()
    }
}

/// Closed replacement for C#'s `object?` constant payload (§5.3: no `dyn Any`).
#[derive(Clone, Debug, PartialEq)]
pub enum SemanticConstantValue {
    None,
    Bool(bool),
    Int32(i32),
    Int64(i64),
    UInt64(u64),
    Float32(f32),
    Float64(f64),
    Text(Arc<str>),
}

#[derive(Clone, Debug)]
pub struct SemanticConstant {
    pub value: SemanticConstantValue,
    pub ty: TypeConstraint,
}

/// lowering 只依赖此最小类型视图，不要求具体 TypeModel 实现。
pub trait ISemanticTypeModel {
    fn describe_method(&self, method: &SsaMethod) -> SemanticMethodModel;
    fn resolve_constant(
        &self,
        method: &SsaMethod,
        value: &SsaValue,
    ) -> Option<ProvenFact<SemanticConstant>>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetadataUsageKind {
    Type,
    Method,
    Field,
    StringLiteral,
    RuntimeGenericContext,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct MetadataUsageBinding {
    pub kind: MetadataUsageKind,
    pub display_name: Arc<str>,
    pub ty: Option<TypeKey>,
    pub method: Option<MethodKey>,
    pub field: Option<FieldKey>,
    pub constant: SemanticConstantValue,
    /// 这次访存得到的是 usage 槽的地址而不是槽里的值。
    pub is_slot_address: bool,
    /// 来自 RGCTX 的约束调用项（`IL2CPP_RGCTX_DATA_CONSTRAINED`）。
    pub constrained_call: bool,
}

impl MetadataUsageBinding {
    pub fn new(
        kind: MetadataUsageKind,
        display_name: impl Into<Arc<str>>,
        ty: Option<TypeKey>,
        method: Option<MethodKey>,
        field: Option<FieldKey>,
        constant: SemanticConstantValue,
    ) -> Self {
        Self {
            kind,
            display_name: display_name.into(),
            ty,
            method,
            field,
            constant,
            is_slot_address: false,
            constrained_call: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GotBinding {
    pub slot_address: u64,
    pub target_address: Option<u64>,
    pub display_name: Arc<str>,
}

#[derive(Clone, Debug)]
pub struct FieldOffsetBinding {
    pub field: FieldKey,
    pub offset: i64,
    pub is_static: bool,
    pub receiver_input_index: Option<i32>,
    pub value_input_index: Option<i32>,
    pub field_type: Option<TypeConstraint>,
    /// 分解地址链之后的真宿主值。
    pub base_receiver: Option<SsaValueId>,
    /// 字段的元数据存储宽度（字节），0 表示取不到。
    pub stored_width: i32,
}

/// 经 `invoker_method` 调一个已知方法时，那个方法按标准调用约定的摆法。
pub trait IInvokedCallPlanner {
    fn plan_invoked_call(
        &self,
        method: &MethodKey,
        via_virtual_slot: bool,
    ) -> Option<InvokedCallLayout>;

    /// 在 `receiverType` 的基类链上找到的方法（键上的声明类型是泛型定义）换成接收者类型看到的那个实例化。
    fn instantiate_on(&self, _receiver_type: &TypeKey, method: &MethodKey) -> MethodKey {
        method.clone()
    }
}

#[derive(Clone, Debug)]
pub struct CallTargetBinding {
    pub method: Option<MethodKey>,
    pub display_name: Arc<str>,
    pub dispatch: CallDispatch,
    pub receiver_input_index: Option<i32>,
    pub argument_input_indices: Arc<[i32]>,
    pub return_type: Option<TypeConstraint>,
    pub parameter_types: Arc<[TypeConstraint]>,
    /// 被调方隐藏的 `MethodInfo*` 按 AAPCS64 落在栈上时的位移（相对调用时的 sp）。
    pub runtime_method_stack_offset: Option<i64>,
    /// `void* il2cppRetVal` 落在哪个通用寄存器输入下标（x0–x7）。
    pub shared_generic_return_input_index: Option<i32>,
    /// 同上，完全共享的 `il2cppRetVal` 落在调用出参区栈上时的位移。
    pub shared_generic_return_stack_offset: Option<i64>,
    /// 原生被调入口是完全泛型共享实现。
    pub is_fully_shared_callee: bool,
    /// 位 `i` 置 1 表示该 FGS 被调方的第 `i` 个用户形参在原生 ABI 中按 `void*` 数据指针传值。
    pub shared_generic_pointer_param_mask: u64,
}

impl CallTargetBinding {
    pub fn new(
        method: Option<MethodKey>,
        display_name: impl Into<Arc<str>>,
        dispatch: CallDispatch,
        receiver_input_index: Option<i32>,
        argument_input_indices: Arc<[i32]>,
    ) -> Self {
        Self {
            method,
            display_name: display_name.into(),
            dispatch,
            receiver_input_index,
            argument_input_indices,
            return_type: None,
            parameter_types: Arc::from(Vec::new()),
            runtime_method_stack_offset: None,
            shared_generic_return_input_index: None,
            shared_generic_return_stack_offset: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        }
    }
}

pub trait IOperationAddressResolver {
    fn resolve_address(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<u64>>;
}

pub trait IMetadataUsageResolver {
    fn resolve_usage(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<MetadataUsageBinding>>;
}

pub trait IGotResolver {
    fn resolve_got(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<GotBinding>>;
}

pub trait IFieldOffsetResolver {
    fn resolve_field(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<FieldOffsetBinding>>;

    /// 按 (聚合类型, 偏移) 找实例字段。默认实现返回 null。
    fn find_instance_field(
        &self,
        _owner: &TypeKey,
        _offset: i64,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        None
    }

    /// 这颗 SSA 值装的是 `Il2CppClass*`。
    fn is_runtime_class_pointer(&self, _method: &SsaMethod, _value: SsaValueId) -> bool {
        false
    }

    /// 这颗 SSA 值是从 metadata usage 槽（或 RGCTX 表项）里读出来的运行时结构指针。
    fn is_runtime_metadata_pointer(&self, _method: &SsaMethod, _value: SsaValueId) -> bool {
        false
    }

    /// 尝试把可能带非零常量偏移的内部地址拆回真正宿主与累计偏移。
    fn try_decompose_address(
        &self,
        _method: &SsaMethod,
        _address: SsaValueId,
        _offset: i32,
    ) -> Option<(SsaValueId, i32, Option<TypeKey>)> {
        None
    }

    /// 判定 SSA 值是否明确为带非零位移的内部指针。
    fn is_interior_address(&self, _method: &SsaMethod, _value: SsaValueId) -> bool {
        false
    }
}

pub trait ICallTargetResolver: Send + Sync {
    fn resolve_call(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<CallTargetBinding>>;
}

/// 被调函数入口上哪几个 AAPCS64 传参寄存器的值会被用到。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntryRegisterUse {
    /// 位 i = xi（x0–x8，x8 是间接结果寄存器）。
    pub general: u32,
    /// 位 i = vi（v0–v7）。
    pub vector: u32,
    /// 没被读、但可能原样留到返回的返回寄存器（x0 / x1）。
    pub returned_general: u32,
    pub returned_vector: u32,
    /// 某条路上返回前被被调方写过的返回寄存器（x0 / x1）。
    pub written_general: u32,
    pub written_vector: u32,
}

impl EntryRegisterUse {
    /// 间接结果寄存器。
    pub const INDIRECT_RESULT: i32 = 8;

    pub fn new(general: u32, vector: u32, returned_general: u32, returned_vector: u32) -> Self {
        Self {
            general,
            vector,
            returned_general,
            returned_vector,
            written_general: 0,
            written_vector: 0,
        }
    }

    fn bit(register: &str, general: u32, vector: u32) -> bool {
        if register.len() != 2 {
            return true;
        }
        let bytes = register.as_bytes();
        let digit = bytes[1];
        if !(b'0'..=b'8').contains(&digit) {
            return true;
        }
        match bytes[0] {
            b'x' => (general & (1u32 << (digit - b'0'))) != 0,
            b'v' if digit != b'8' => (vector & (1u32 << (digit - b'0'))) != 0,
            _ => true,
        }
    }

    /// 传参寄存器名上的那颗值被调方读不读；别的名字不归这里管，算读。
    pub fn reads(&self, register: &str) -> bool {
        Self::bit(register, self.general, self.vector)
    }

    /// 这颗寄存器被调方没读，但可能原样带回。
    pub fn returns(&self, register: &str) -> bool {
        Self::bit(register, self.returned_general, self.returned_vector) && !self.reads(register)
    }

    /// 原样带回、却只是没碰：被调方的结果算在另一类返回寄存器里。
    pub fn only_preserves(&self, register: &str) -> bool {
        self.returns(register)
            && register.len() == 2
            && if register.as_bytes()[0] == b'v' {
                (self.written_general & 1) != 0
            } else {
                register.as_bytes()[0] == b'x' && (self.written_vector & 1) != 0
            }
    }
}

pub trait IEntryRegisterUse {
    fn entry_use(&self, target: u64) -> Option<EntryRegisterUse>;
}

pub trait IEntryStackArgumentUse {
    /// false：哪条路（含异常落地点）都不读这一段；true：读了或可能读；判不出也是 true。
    fn reads_incoming(&self, target: u64, offset: i32, size: i32) -> bool;
}

#[derive(Clone)]
pub struct SemanticResolverSet {
    pub addresses: Option<Arc<dyn IOperationAddressResolver>>,
    pub metadata_usages: Option<Arc<dyn IMetadataUsageResolver>>,
    pub got: Option<Arc<dyn IGotResolver>>,
    pub fields: Option<Arc<dyn IFieldOffsetResolver>>,
    pub calls: Option<Arc<dyn ICallTargetResolver>>,
    pub abi: Option<Arc<dyn AbiLayoutClassifier>>,
    pub constants: Option<Arc<dyn IConstantMemoryReader>>,
    pub imported_symbols: Option<Arc<dyn IImportedSymbolResolver>>,
    pub entry_uses: Option<Arc<dyn IEntryRegisterUse>>,
    pub entry_stack_arguments: Option<Arc<dyn IEntryStackArgumentUse>>,
    /// NOTE(port): C# does `_resolvers.Fields is FactDbSemanticAdapters` downcasts
    /// for the value-type hint snapshot/install/restore cycle. Rust trait objects
    /// cannot downcast, so the session takes this adapter slot instead; the
    /// pipeline wiring fills it from the concrete FactDbSemanticAdapters Arc.
    pub value_type_hints: Option<Arc<dyn ValueTypeHintsAdapter>>,
    /// NOTE(port): C# does `_resolvers.Fields is IInstanceFieldLookup` downcasts;
    /// Rust cannot downcast trait objects, so the pipeline wiring fills this slot
    /// with the same concrete adapter Arc it puts in `fields` (when it implements
    /// both). Session passes call `fields_adapter()` for the C# cast sites.
    pub instance_fields: Option<Arc<dyn IInstanceFieldLookup>>,
    /// NOTE(port): 同上，C# 的 `_resolvers.Fields is IStaticFieldLookup` /
    /// `is IMethodReturnTypeLookup` 降级槽；管道装配时由具体适配器填入。
    pub static_fields: Option<Arc<dyn IStaticFieldLookup>>,
    pub method_returns: Option<Arc<dyn IMethodReturnTypeLookup>>,
    /// NOTE(port): 同上，C# 的 `_resolvers.Fields as IRuntimeStructureFacts` 降级槽。
    pub runtime_structure_facts:
        Option<Arc<dyn super::runtime_structure_facts::IRuntimeStructureFacts>>,
    /// NOTE(port): C# 的 `_resolvers.Fields as FactDbSemanticAdapters` 降级槽
    /// （`NativeReturnFloatLanes` 等固有方法）。管道装配时填入具体适配器 Arc。
    pub fact_db_adapters: Option<Arc<dyn FactDbAdaptersLookup>>,
}

impl SemanticResolverSet {
    pub fn fields_adapter(&self) -> Option<Arc<dyn IInstanceFieldLookup>> {
        self.instance_fields.clone()
    }

    pub fn static_fields_adapter(&self) -> Option<Arc<dyn IStaticFieldLookup>> {
        self.static_fields.clone()
    }

    pub fn method_return_adapter(&self) -> Option<Arc<dyn IMethodReturnTypeLookup>> {
        self.method_returns.clone()
    }

    pub fn runtime_structure_facts_adapter(
        &self,
    ) -> Option<Arc<dyn super::runtime_structure_facts::IRuntimeStructureFacts>> {
        self.runtime_structure_facts.clone()
    }

    pub fn fact_db_adapters_adapter(&self) -> Option<Arc<dyn FactDbAdaptersLookup>> {
        self.fact_db_adapters.clone()
    }
}

/// C# `_resolvers.Fields as FactDbSemanticAdapters` 的降级面（固有方法）。
pub trait FactDbAdaptersLookup: Send + Sync {
    /// 原生地址上的声明浮点返回 lane 数（`NativeReturnFloatLanes`）。
    fn native_return_float_lanes(&self, address: Option<u64>) -> Option<i32>;
}

/// 值类型提示的快照/安装/恢复（C# `FactDbSemanticAdapters` 的三个固有方法）。
pub trait ValueTypeHintsAdapter: Send + Sync {
    fn snapshot(&self) -> Option<(MethodKey, indexmap::IndexMap<SsaValueId, TypeConstraint>)>;
    fn install(&self, method: &SsaMethod, hints: &indexmap::IndexMap<SsaValueId, TypeConstraint>);
    fn restore(
        &self,
        method: &SsaMethod,
        previous: Option<&(MethodKey, indexmap::IndexMap<SsaValueId, TypeConstraint>)>,
    );
}

impl Default for SemanticResolverSet {
    fn default() -> Self {
        Self {
            addresses: None,
            metadata_usages: None,
            got: None,
            fields: None,
            calls: None,
            abi: None,
            constants: None,
            imported_symbols: None,
            entry_uses: None,
            entry_stack_arguments: None,
            value_type_hints: None,
            instance_fields: None,
            static_fields: None,
            method_returns: None,
            runtime_structure_facts: None,
            fact_db_adapters: None,
        }
    }
}

/// 按 `.plt` 桩地址查导入函数名。
pub trait IImportedSymbolResolver {
    fn try_get_name(&self, address: u64) -> Option<Arc<str>>;
}

/// 从镜像里按虚拟地址读只读常量。
pub trait IConstantMemoryReader {
    fn try_read(&self, address: u64, size: i32) -> Option<Vec<u8>>;

    /// 读一个 4 字节小端字；默认走 `try_read`，实现方可覆盖成零分配的直读。
    fn try_read_u32(&self, address: u64) -> Option<u32> {
        let bytes = self.try_read(address, 4)?;
        if bytes.len() < 4 {
            return None;
        }
        Some(u32::from_le_bytes(bytes[..4].try_into().ok()?))
    }

    /// 读一个 8 字节指针格，按加载时的重定位算出它的值。
    fn try_read_pointer(&self, address: u64) -> Option<u64> {
        let bytes = self.try_read(address, 8)?;
        if bytes.len() < 8 {
            return None;
        }
        Some(u64::from_le_bytes(bytes[..8].try_into().ok()?))
    }

    /// `[address, address+size)` 整段落在不可写的加载段里。
    fn is_read_only(&self, _address: u64, _size: i32) -> bool {
        false
    }
}

/// 把被 il2cpp 内联掉的无参实例 getter 找回来。
pub trait IInlinedGetterLookup {
    fn find_getter(&self, owner: &TypeKey, field_name: &str) -> Option<MethodKey>;

    /// 对称的单实参 setter。
    fn find_setter(&self, _owner: &TypeKey, _field_name: &str) -> Option<MethodKey> {
        None
    }

    /// `wrapper` 是只有一个引用字段的值类型时，owner 的实例能放进那个字段的唯一无参实例取值器。
    fn find_wrapping_getter(&self, _owner: &TypeKey, _wrapper: &TypeKey) -> Option<MethodKey> {
        None
    }
}

/// 把语义类型收成 AAPCS64 传递形状。值类型能否走 HFA，只能由字段事实判定。
pub trait AbiLayoutClassifier {
    fn classify(&self, ty: &TypeConstraint) -> Aapcs64Type;

    /// 值类型返回的已验收布局。事实不足时必须返回 null。
    fn try_classify_value_type_return(&self, ty: &TypeConstraint) -> Option<Aapcs64Type> {
        let layout = self.classify(ty);
        if layout.is_homogeneous_floating_aggregate() {
            Some(layout)
        } else {
            None
        }
    }

    /// 按值传的实参在 AAPCS64 里的形状（B.3 / C.10）。
    fn classify_parameter(&self, ty: &TypeConstraint) -> Aapcs64Type {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && AbiTypeKeys::is_fully_bound(key)
            && let Some(by_value) = self.try_classify_value_type_return(ty)
            && is_two_register_aggregate(Some(&by_value))
        {
            return by_value;
        }

        self.classify(ty)
    }
}

/// 非 HFA/HVA、9–16 字节：返回值摊在 `x0` 与 `x1` 两个 lane 上。
/// (`Metadata.ValueTypeAbiLayout.IsTwoRegisterAggregate`)
pub fn is_two_register_aggregate(ty: Option<&Aapcs64Type>) -> bool {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::value_type_abi_layout::is_two_register_aggregate(ty)
}

/// ABI 分类用到的类型键判断。
pub struct AbiTypeKeys;

impl AbiTypeKeys {
    /// 类型（连同各级类型实参）都已绑定：没有类型形参（键里不带程序集的 `T`），
    /// 也不是完整泛型共享的占位（`__Il2CppFullySharedGeneric…`）。
    pub fn is_fully_bound(key: &TypeKey) -> bool {
        !key.assembly.is_empty()
            && !key.name.starts_with("__Il2CppFullyShared")
            && key.generic_arguments.iter().all(Self::is_fully_bound)
    }
}

/// 被虚/接口分发折叠还原出的目标方法。
#[derive(Clone, Debug)]
pub struct DispatchMethodInfo {
    pub method: MethodKey,
    pub name: Arc<str>,
    pub parameter_count: i32,
    pub returns_void: bool,
    pub parameter_types: Arc<[TypeConstraint]>,
    pub is_static: Option<bool>,
    pub return_type: Option<TypeConstraint>,
}

/// 接口派发要用的运行时布局事实（来自画像 compiled_layouts）。
#[derive(Clone, Copy, Debug)]
pub struct InterfaceDispatchFacts {
    pub interface_offsets_count: i64,
    pub interface_offsets: i64,
    pub vtable: i64,
    pub interface_offset_pair_size: i64,
}

/// 委托 `Invoke` 内联调用要用的运行时布局事实。
#[derive(Clone, Copy, Debug)]
pub struct DelegateInvokeFacts {
    pub invoke_impl: i64,
    pub method: i64,
    pub invoke_impl_this: Option<i64>,
    pub method_ptr: Option<i64>,
    pub target: Option<i64>,
}

/// 把「接口类型 + interface slot」解析成具体方法。
pub trait IVirtualDispatchResolver {
    fn resolve_interface_method(
        &self,
        interface_full_name: &str,
        slot: i32,
    ) -> Option<DispatchMethodInfo>;

    /// 接口 `interfaceType` 自己的第 `slot` 个方法。
    fn resolve_interface_method_typed(
        &self,
        _interface_type: &TypeKey,
        _slot: i32,
    ) -> Option<DispatchMethodInfo> {
        None
    }

    /// 嵌套接口按外层类型消歧。
    fn resolve_interface_method_ctx(
        &self,
        interface_full_name: &str,
        slot: i32,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<DispatchMethodInfo> {
        self.resolve_interface_method(interface_full_name, slot)
    }

    /// usage 槽带程序集时只认那一个 image。
    fn resolve_interface_method_assembly(
        &self,
        interface_full_name: &str,
        slot: i32,
        context_declaring_type: Option<&TypeKey>,
        _assembly: Option<&str>,
    ) -> Option<DispatchMethodInfo> {
        self.resolve_interface_method_ctx(interface_full_name, slot, context_declaring_type)
    }

    /// 接口派发快路径所需的运行时布局事实。
    fn dispatch_layout(&self) -> Option<InterfaceDispatchFacts> {
        None
    }

    /// 委托 Invoke 内联所需的运行时布局事实。
    fn delegate_layout(&self) -> Option<DelegateInvokeFacts> {
        None
    }

    /// 显示类捕获字段的类型查询。
    fn instance_fields(&self) -> Option<Arc<dyn IInstanceFieldLookup>> {
        None
    }

    /// NOTE(port): C# `resolver.InstanceFields is IStaticFieldLookup` 的等价面
    /// （trait 对象无法向下转型）。实现方若同一对象还实现静态字段查询则返回
    /// 自身；`HierarchyLayout` 用它取类型层级表位移。
    /// NOTE(wiring-audit T3): 默认 `None` 与 C# 转型失败一致，但兼实现静态字段查询的
    /// 实现方若忘了覆盖此面会静默丢层级表位移——必须在实现里返回自身（现有唯一实现方
    /// `DispatchResolverAdapter` 已覆盖）。
    fn static_fields(&self) -> Option<&dyn IStaticFieldLookup> {
        None
    }

    /// NOTE(port): C# `resolver is INamedMethodResolver` 的等价面。实现方若
    /// 同一对象还实现具名方法解析则返回自身。
    /// NOTE(wiring-audit T3): 同上，默认 `None` 与 C# 转型失败一致；兼实现具名解析的
    /// 实现方必须覆盖此面返回自身，否则 `resolver as INamedMethodResolver` 的调用点静默无解
    /// （现有唯一实现方 `DispatchResolverAdapter` 已覆盖）。
    fn named_resolver(&self) -> Option<&dyn INamedMethodResolver> {
        None
    }

    /// 按接收者的静态类型 + 类 vtable 槽定位虚方法。
    fn resolve_virtual_method(
        &self,
        _receiver_type: &TypeKey,
        _vtable_slot: i32,
    ) -> Option<DispatchMethodInfo> {
        None
    }

    /// 只沿 `receiverType` 的基类链找这个槽。
    fn resolve_virtual_method_along_chain(
        &self,
        receiver_type: &TypeKey,
        vtable_slot: i32,
    ) -> Option<DispatchMethodInfo> {
        self.resolve_virtual_method(receiver_type, vtable_slot)
    }

    /// 静态类型确切时，只沿它自己的基类链定槽。
    fn resolve_virtual_method_on_own_chain(
        &self,
        receiver_type: &TypeKey,
        vtable_slot: i32,
    ) -> Option<DispatchMethodInfo> {
        self.resolve_virtual_method_along_chain(receiver_type, vtable_slot)
    }

    /// 当前类型是否自己声明了这个实例方法（不含从基类继承的）。
    fn type_declares_instance_method(&self, _ty: &TypeKey, _name: &str) -> bool {
        false
    }

    /// `type` 自身是否声明了名为 `name` 的虚实例方法。
    fn is_virtual_instance_method(&self, _ty: &TypeKey, _name: &str) -> bool {
        false
    }
}

/// 把 `metadata.method::Type::Name` 这种 usage 名解析成方法事实。
pub trait INamedMethodResolver {
    fn resolve_named_methods(&self, metadata_method_name: &str) -> Vec<DispatchMethodInfo>;

    /// 按类型简单名和方法名查找。
    fn resolve_simple(&self, _type_name: &str, _method_name: &str) -> Vec<DispatchMethodInfo> {
        Vec::new()
    }

    /// 按原生入口地址取唯一方法。
    fn method_at(&self, _native_address: u64) -> Option<DispatchMethodInfo> {
        None
    }

    /// C# `resolver as IVirtualDispatchResolver` 的借用面（同一适配器兼实现两者）。
    fn virtual_dispatch_resolver(&self) -> Option<Arc<dyn IVirtualDispatchResolver>> {
        None
    }
}

/// 闭包方法的方法体。
pub trait IClosureMethodResolver {
    fn resolve_closure(
        &self,
        metadata_method_usage: &str,
        enclosing_type: &TypeKey,
    ) -> Option<khymics_core::ir::SemanticMethod>;

    /// 按声明类型和方法名取唯一方法体。
    fn resolve_exact_method(
        &self,
        _owner: &TypeKey,
        _name: &str,
    ) -> Option<khymics_core::ir::SemanticMethod> {
        None
    }

    /// 不在 metadata 里的小原生函数的语义 IR；拿不到返回 null。
    fn resolve_native_function(&self, _address: u64) -> Option<khymics_core::ir::SemanticMethod> {
        None
    }

    /// 同上，返回值按 `returnType` 的 ABI 寄存器取。
    fn resolve_native_function_typed(
        &self,
        address: u64,
        return_type: Option<&TypeConstraint>,
    ) -> Option<khymics_core::ir::SemanticMethod> {
        if return_type.is_none() {
            self.resolve_native_function(address)
        } else {
            None
        }
    }

    /// 同上，按 `laneCount` 条浮点返回值寄存器提升纯数学叶子函数。
    fn resolve_native_float_lanes(
        &self,
        _address: u64,
        _lane_count: i32,
    ) -> Option<khymics_core::ir::SemanticMethod> {
        None
    }
}

pub trait IDeclaredFieldAccessibility {
    /// 低 3 位访问掩码；字段不在表里时返回 `null`。
    fn field_access_mask(&self, owner: &TypeKey, field_name: &str) -> Option<i32>;
}

/// 字段是不是 `readonly`（`FieldAttributes.InitOnly`）。
pub trait IInitOnlyFieldLookup {
    fn is_init_only(&self, field: &FieldKey) -> Option<bool>;

    /// 还没解析成字段的读碰到的实例字段全是 readonly 时为 true。
    fn is_init_only_range(&self, _owner: &TypeKey, _offset: i64, _width: i32) -> Option<bool> {
        None
    }
}

/// 按委托类型查它 `Invoke` 的形参类型。
pub trait IDelegateSignatureLookup {
    fn invoke_parameter_types(&self, delegate_type: &TypeKey) -> Arc<[TypeConstraint]>;

    /// 委托 `Invoke` 的返回类型；说不清或是 void 时为空。
    fn invoke_return_type(&self, _delegate_type: &TypeKey) -> Option<TypeConstraint> {
        None
    }

    /// 委托 `Invoke` 的形参个数（不含 this）。
    fn invoke_arity(&self, _delegate_type: &TypeKey) -> Option<i32> {
        None
    }
}

/// 按「宿主类型 + 实例字段偏移」找回字段。
/// (Supertraits: the C# adapter class implements both interfaces, and callers
/// cast `lookup as IAbiLayoutClassifier` / `as IMethodReturnTypeLookup`.
/// `AbiLayoutClassifier` was already a supertrait; `IMethodReturnTypeLookup`
/// is now one too (R1), so the merged-face duplicate declarations that used
/// to live here are gone — those methods resolve through the supertrait.)
pub trait IInstanceFieldLookup: AbiLayoutClassifier + IMethodReturnTypeLookup {
    fn find_instance_field(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding>;

    /// 同一宿主的静态字段查询面（`FactDbSemanticAdapters` 同时实现 `IStaticFieldLookup`）。
    fn static_fields_lookup(&self) -> Option<&(dyn IStaticFieldLookup + Send + Sync)> {
        None
    }

    /// C# `lookup is IUsageAddressLookup` 的借用面。
    fn usage_address_lookup(&self) -> Option<&(dyn IUsageAddressLookup + Send + Sync)> {
        None
    }

    /// C# `lookup as IMethodReturnTypeLookup` 的借用面。
    fn method_return_type_lookup(
        &self,
    ) -> Option<&(dyn IMethodReturnTypeLookup + Send + Sync)> {
        None
    }

    /// C# `lookup is IRuntimeDelegateLookup` 的借用面。
    fn runtime_delegate_lookup(
        &self,
    ) -> Option<&(dyn super::delegate_types::IRuntimeDelegateLookup + Send + Sync)> {
        None
    }

    /// C# `lookup as IOperatorDeclarationLookup` 的借用面。
    fn operator_declarations_lookup(
        &self,
    ) -> Option<&(dyn super::operator_declarations::IOperatorDeclarationLookup + Send + Sync)>
    {
        None
    }

    /// C# `lookup as ITrivialConstructorLookup` 的借用面。
    fn trivial_constructor_lookup(
        &self,
    ) -> Option<&(dyn ITrivialConstructorLookup + Send + Sync)> {
        None
    }

    /// 同一偏移上的全部实例字段。
    fn instance_fields_at(
        &self,
        _owner: &TypeKey,
        _offset: i64,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Vec<InstanceFieldBinding> {
        Vec::new()
    }

    /// 方法作用域内的类约束（`where T : SomeClass` 的约束类），
    /// 供共享实现里擦成 `object` 的 `T` 按约束类布局解析字段。
    fn class_constraints_in_scope(&self, _method: &MethodKey) -> Vec<TypeKey> {
        Vec::new()
    }

    /// 反查：非泛型引用类型上一个实例字段在对象里的位移。
    fn instance_field_offset(&self, _field: &FieldKey) -> Option<i64> {
        None
    }

    /// 按宿主实例化类型反查引用类型实例字段在对象里的位移。
    fn instance_field_offset_for(
        &self,
        _owner: &TypeKey,
        field: &FieldKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<i64> {
        self.instance_field_offset(field)
    }

    /// 同一类型上，按布局顺序相对 `fieldName` 再偏 `delta` 个实例字段。
    fn find_adjacent_instance_field(
        &self,
        _owner: &TypeKey,
        _field_name: &str,
        _delta: i32,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        None
    }

    /// 容器字段的元素类型（镜像级事实）。
    /// C# `IContainerElementSink.ObserveContainerElement`：镜像级登记容器写入的元素类型。
    fn observe_container_element(&self, _container: &FieldKey, _element: &TypeConstraint) {}

    /// C# `FactDbSemanticAdapters.DescribeKey`（诊断用：匹配/定义/同名候选摘要）。
    fn describe_key(&self, _key: &TypeKey) -> String {
        String::new()
    }

    fn container_element_type_of(&self, _container: &FieldKey) -> Option<TypeConstraint> {
        None
    }

    /// 宿主是单例包装时，就在继承该包装的类型里按「偏移 + 字段类型」找唯一字段。
    fn find_instance_field_used_as(
        &self,
        owner: &TypeKey,
        offset: i64,
        _used_as: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_instance_field(owner, offset, context_declaring_type)
    }

    /// 按字段名取声明类型。
    fn find_instance_field_by_name(
        &self,
        _owner: &TypeKey,
        _field_name: &str,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        None
    }

    /// 查询类型的直接基类。
    fn direct_base_type(&self, _ty: &TypeKey) -> Option<TypeKey> {
        None
    }

    /// `klass->fields[index]`：metadata 字段表声明顺序。
    fn find_class_field_by_index(
        &self,
        _owner: &TypeKey,
        _index: i32,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        None
    }

    /// `klass->fields[index]` 是静态字段时的绑定。
    fn find_class_static_field_by_index(
        &self,
        _owner: &TypeKey,
        _index: i32,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        None
    }

    /// 状态机 / 显示类上的 `<>4__this`。
    fn find_this_capture_field(
        &self,
        owner: &TypeKey,
        _captured_type: Option<&TypeKey>,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        for name in ["<>4__this", "4__this", "_4__this", "__4__this"] {
            if let Some(binding) =
                self.find_instance_field_by_name(owner, name, context_declaring_type)
            {
                return Some(binding);
            }
        }
        None
    }

    /// 迭代器 / async 状态机上的 `<>1__state`。
    fn find_state_field(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        for name in ["<>1__state", "1__state", "_1__state", "__1__state"] {
            if let Some(binding) =
                self.find_instance_field_by_name(owner, name, context_declaring_type)
            {
                return Some(binding);
            }
        }

        if let Some(first) = self.find_class_field_by_index(owner, 0, context_declaring_type)
            && is_state_machine_field(Some(&first.key.name))
            && first.key.name.contains("1__state")
        {
            return Some(first);
        }

        None
    }

    /// 值类型的全部实例字段。表不完整时返回 null。
    fn complete_unboxed_instance_fields(
        &self,
        _owner: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<Vec<(i64, InstanceFieldBinding)>> {
        None
    }

    /// 类型是不是不含任何实例字段的空结构体。
    fn is_empty_value_type(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> bool {
        self.is_value_type(owner, context_declaring_type) == Some(true)
            && self
                .complete_unboxed_instance_fields(owner, context_declaring_type)
                .is_some_and(|fields| fields.is_empty())
    }

    /// 值类型未装箱体积（已把对象头减掉）。
    fn unboxed_instance_size(
        &self,
        _owner: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<i32> {
        None
    }

    /// 类型是不是值类型。事实不足返回 `null`。
    fn is_value_type(
        &self,
        _owner: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        None
    }

    /// 值类型的全部实例字段（按布局顺序）。
    fn value_type_instance_fields(
        &self,
        _owner: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<Arc<[ValueTypeField]>> {
        None
    }

    /// `type` 的实例能不能当 `target` 用。
    fn is_assignable_to(
        &self,
        _ty: &TypeKey,
        _target: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        None
    }

    /// 几个引用类型的最小公共超类型（不是 `object` 的那个）。
    fn common_supertype(
        &self,
        _types: &[TypeKey],
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<TypeKey> {
        None
    }

    /// 类型形参 `parameter` 的类约束。
    fn constraint_class_of(&self, _parameter: &TypeKey) -> Option<TypeKey> {
        None
    }

    /// 类型形参的实参是不是只能是值类型。
    fn has_value_type_constraint(&self, _parameter: &TypeKey) -> bool {
        false
    }

    /// metadata 的类型标志里是不是接口。
    fn is_interface(
        &self,
        _ty: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        None
    }

    /// 按 metadata 实例字段图判断值类型布局是否随开放/完全共享泛型参数变化。
    fn layout_varies_with_generic_parameter(
        &self,
        _ty: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<bool> {
        None
    }

    /// 类型是不是 byref-like（Span<T> 一类只能活在栈上的类型）。适配器按 metadata 事实回答。
    fn is_by_ref_like(&self, _key: &TypeKey) -> Option<bool> {
        None
    }

    /// 偏移落在某个值类型字段的体积之内时，返回包住它的那个字段，并给出该字段自己的起点。
    fn find_enclosing_value_field(
        &self,
        owner: &TypeKey,
        offset: i64,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<(InstanceFieldBinding, i64)> {
        if let Some(fields) = self.value_type_instance_fields(owner, context_declaring_type)
            && !fields.is_empty()
        {
            for field in fields.iter().rev() {
                if (field.offset as i64) <= offset
                    && let TypeConstraint::ManagedValue { ty: inner, .. } = &field.ty
                    && let Some(size) = self.unboxed_instance_size(inner, context_declaring_type)
                    && size > 0
                    && offset < field.offset as i64 + size as i64
                {
                    return Some((
                        InstanceFieldBinding {
                            key: field.key.clone(),
                            ty: field.ty.clone(),
                        },
                        field.offset as i64,
                    ));
                }
            }
        }

        None
    }

    /// C# `lookup is IRuntimeStructureFacts` 的借用面（同一适配器的运行时结构面）。
    fn runtime_structure_facts_lookup(
        &self,
    ) -> Option<&(dyn super::runtime_structure_facts::IRuntimeStructureFacts + Send + Sync)> {
        None
    }

    /// C# `lookup is IValueTypePartLookup` 的借用面。
    fn value_type_parts_lookup(&self) -> Option<&(dyn IValueTypePartLookup + Send + Sync)> {
        None
    }

    /// C# `lookup as IConstructorSignatureLookup` 的借用面。
    fn constructor_signatures_lookup(
        &self,
    ) -> Option<&(dyn IConstructorSignatureLookup + Send + Sync)> {
        None
    }

    /// C# `lookup is IInlinedGetterLookup` 的借用面。
    fn inlined_getters_lookup(&self) -> Option<&(dyn IInlinedGetterLookup + Send + Sync)> {
        None
    }

    /// 同一适配器的静态字段面（共享所有权；`AccessPathResolver` 等结构的注入槽用）。
    fn static_fields_shared(&self) -> Option<Arc<dyn IStaticFieldLookup>> {
        None
    }

    /// 同一适配器的运行时结构面（共享所有权）。
    fn runtime_structure_facts_shared(
        &self,
    ) -> Option<Arc<dyn super::runtime_structure_facts::IRuntimeStructureFacts>> {
        None
    }

    /// 同一适配器的值类型字段面（共享所有权）。
    fn value_type_parts_shared(&self) -> Option<Arc<dyn IValueTypePartLookup>> {
        None
    }

    /// 同一适配器的构造器签名面（共享所有权）。
    fn constructor_signatures_shared(&self) -> Option<Arc<dyn IConstructorSignatureLookup>> {
        None
    }

    /// 同一适配器的内联 getter 面（共享所有权）。
    fn inlined_getters_shared(&self) -> Option<Arc<dyn IInlinedGetterLookup>> {
        None
    }

    /// 自身共享句柄（管线绑定时由适配器提供；供需要 `Arc<dyn IInstanceFieldLookup>`
    /// 构造 `AccessPathResolver` 的调用点使用，等价 C# 直接传同一个 lookup 对象）。
    fn self_arc(&self) -> Option<Arc<dyn IInstanceFieldLookup>> {
        None
    }
}

/// 基元值类型（`FactDbSemanticAdapters.IsPrimitiveValueType`）。`Object` 与 `String` 不算。
pub fn is_primitive_value_type(ty: &TypeKey) -> bool {
    ty.namespace.as_ref() == "System"
        && matches!(
            ty.name.as_ref(),
            "Boolean"
                | "Byte"
                | "SByte"
                | "Char"
                | "Int16"
                | "UInt16"
                | "Int32"
                | "UInt32"
                | "Int64"
                | "UInt64"
                | "Single"
                | "Double"
                | "IntPtr"
                | "UIntPtr"
        )
}

pub fn is_state_machine_field(name: Option<&str>) -> bool {
    let Some(name) = name.filter(|name| !name.is_empty()) else {
        return false;
    };

    let simple = match name.rfind('.') {
        Some(index) => &name[index + 1..],
        None => name,
    };
    simple.contains("1__state")
        || simple.contains("4__this")
        || simple.contains("t__builder")
        || simple.contains("u__")
        || simple.contains("t__stack")
        || simple.contains("v__promiseOfValueOrEnd")
        || simple.contains("w__disposeMode")
        || simple.contains("l__initialThreadId")
        || simple.contains("x__combinedTokens")
}

/// 按方法键取 metadata 里的返回类型，并把声明类型的类型形参换成键上带的实参。
pub trait IMethodReturnTypeLookup {
    fn method_return_type(&self, method: &MethodKey) -> Option<TypeConstraint>;

    /// 同 `method_return_type`，实参可以是调用方自己的类型形参。
    fn method_return_type_in_scope(&self, _method: &MethodKey) -> Option<TypeConstraint> {
        None
    }

    /// 把接收者上的泛型实参代进返回类型。
    fn method_return_type_exact(
        &self,
        _method: &MethodKey,
        _receiver: &TypeKey,
    ) -> Option<TypeConstraint> {
        None
    }

    /// `type` 的超类型闭包里 `definition` 那个泛型定义的闭合实例。
    fn closed_supertype(&self, _ty: &TypeKey, _definition: &TypeKey) -> Option<TypeKey> {
        None
    }

    /// 返回类型的定义（GENERICINST 取泛型定义，不代换实参）。
    fn method_return_type_definition(&self, _method: &MethodKey) -> Option<TypeKey> {
        None
    }

    /// 声明的返回类型里用到了声明类型的类型形参。
    fn return_type_varies_with_instance(&self, _method: &MethodKey) -> bool {
        false
    }

    /// 声明的返回类型里没有任何类型形参时，就是那个类型。
    fn fixed_return_type(&self, _method: &MethodKey) -> Option<TypeConstraint> {
        None
    }

    /// 形参类型，类型形参按 `method` 的声明类型 / 方法类型实参代换。
    fn method_parameter_types(&self, _method: &MethodKey) -> Option<Arc<[TypeConstraint]>> {
        None
    }

    /// 同 `method_parameter_types`，实参可以是调用方自己的类型形参。
    fn method_parameter_types_in_scope(
        &self,
        _method: &MethodKey,
    ) -> Option<Arc<[TypeConstraint]>> {
        None
    }

    /// 元数据里方法是不是静态方法；找不到唯一方法时为空。
    fn method_is_static(&self, _method: &MethodKey) -> Option<bool> {
        None
    }
}

/// 按声明类型 + 用户实参个数取唯一实例 `.ctor` 的形参类型。
pub trait IConstructorSignatureLookup {
    fn constructor_parameter_types(
        &self,
        owner: &TypeKey,
        argument_count: i32,
    ) -> Option<Arc<[TypeConstraint]>>;

    /// 有没有 `argumentCount` 个用户形参的实例 `.ctor`。
    fn has_instance_constructor(&self, _owner: &TypeKey, _argument_count: i32) -> Option<bool> {
        None
    }

    /// `from` 到 `to` 有用户定义的转换运算符。
    fn has_conversion_operator(&self, _from: &TypeKey, _to: &TypeKey) -> bool {
        false
    }
}

/// 值类型的平凡构造器：给出每个形参写进的字段（按形参位置）。
pub trait ITrivialConstructorLookup {
    fn trivial_constructor_fields(&self, owner: &TypeKey, arity: i32) -> Option<Arc<[FieldKey]>>;
}

/// 值类型按字段声明顺序取第 N 个实例字段。
pub trait IValueTypePartLookup {
    fn find_instance_field_by_layout_index(
        &self,
        owner: &TypeKey,
        index: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding>;

    /// C# `parts as IInstanceFieldLookup` 的借用面。
    fn instance_fields_lookup(&self) -> Option<&(dyn IInstanceFieldLookup + Send + Sync)> {
        None
    }

    /// C# `parts as IOperatorDeclarationLookup` 的借用面。
    fn operator_declarations_lookup(
        &self,
    ) -> Option<&(dyn super::operator_declarations::IOperatorDeclarationLookup + Send + Sync)>
    {
        None
    }

    /// C# `parts as IMethodReturnTypeLookup` 的借用面。
    fn method_return_type_lookup(
        &self,
    ) -> Option<&(dyn IMethodReturnTypeLookup + Send + Sync)> {
        None
    }

    /// C# `parts as ITrivialConstructorLookup` 的借用面。
    fn trivial_constructor_lookup(
        &self,
    ) -> Option<&(dyn ITrivialConstructorLookup + Send + Sync)> {
        None
    }
}

/// 按「宿主类型 + 静态存储偏移」找回字段（画像位移一组）。
pub trait IStaticFieldLookup {
    /// C# `lookup as IMethodReturnTypeLookup` 的借用面（同一适配器的方法签名面）。
    fn method_return_type_lookup(&self) -> Option<&(dyn IMethodReturnTypeLookup + Send + Sync)> {
        None
    }

    /// C# `lookup is IInstanceFieldLookup` 的借用面（同一适配器的字段面）。
    fn instance_fields_lookup(&self) -> Option<&(dyn IInstanceFieldLookup + Send + Sync)> {
        None
    }

    /// C# `lookup as IOperatorDeclarationLookup` 的借用面。
    fn operator_declarations_lookup(
        &self,
    ) -> Option<&(dyn super::operator_declarations::IOperatorDeclarationLookup + Send + Sync)>
    {
        None
    }

    /// C# `lookup as ITrivialConstructorLookup` 的借用面。
    fn trivial_constructor_lookup(
        &self,
    ) -> Option<&(dyn ITrivialConstructorLookup + Send + Sync)> {
        None
    }

    /// 画像量出的 `Il2CppClass.static_fields` 位移。
    fn static_fields_displacement(&self) -> Option<i64>;

    /// 画像量出的 `Il2CppDefaults.string_class`。
    fn defaults_string_class_displacement(&self) -> Option<i64> {
        None
    }

    /// `Il2CppDefaults` 上某个 `*_class` 槽对应的密封类型。
    fn defaults_class_at(&self, _offset: i64) -> Option<TypeKey> {
        None
    }

    fn cast_class_displacement(&self) -> Option<i64> {
        None
    }

    fn type_hierarchy_displacement(&self) -> Option<i64> {
        None
    }

    fn type_hierarchy_depth_displacement(&self) -> Option<i64> {
        None
    }

    fn method_info_klass_displacement(&self) -> Option<i64> {
        None
    }

    fn class_rgctx_data_displacement(&self) -> Option<i64> {
        None
    }

    fn method_info_rgctx_data_displacement(&self) -> Option<i64> {
        None
    }

    fn method_info_method_pointer_displacement(&self) -> Option<i64> {
        None
    }

    fn method_info_invoker_method_displacement(&self) -> Option<i64> {
        None
    }

    fn method_info_virtual_method_pointer_displacement(&self) -> Option<i64> {
        None
    }

    /// 目标 Unity 版本的 InvokerMethod 协议是否带独立 `void* returnValue` 指针。
    fn method_info_invoker_has_return_pointer(&self) -> Option<bool> {
        None
    }

    fn pointer_size(&self) -> Option<i64> {
        None
    }

    fn interface_offsets_count_displacement(&self) -> Option<i64> {
        None
    }

    fn interface_offsets_displacement(&self) -> Option<i64> {
        None
    }

    fn vtable_displacement(&self) -> Option<i64> {
        None
    }

    fn class_stack_slot_size_displacement(&self) -> Option<i64> {
        None
    }

    fn class_instance_size_displacement(&self) -> Option<i64> {
        None
    }

    fn class_fields_displacement(&self) -> Option<i64> {
        None
    }

    fn class_parent_displacement(&self) -> Option<i64> {
        None
    }

    fn class_name_displacement(&self) -> Option<i64> {
        None
    }

    fn class_namespace_displacement(&self) -> Option<i64> {
        None
    }

    fn class_element_class_displacement(&self) -> Option<i64> {
        None
    }

    fn class_element_size_displacement(&self) -> Option<i64> {
        None
    }

    /// 声明类型上恰好一个 const 字段，类型和 `valueType` 对得上。
    fn unique_literal_field(
        &self,
        _owner: &TypeKey,
        _value_type: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        None
    }

    /// 画像量出的 `sizeof(FieldInfo)`。
    fn field_info_size(&self) -> Option<i64> {
        None
    }

    fn field_info_offset_displacement(&self) -> Option<i64> {
        None
    }

    fn field_info_parent_displacement(&self) -> Option<i64> {
        None
    }

    fn class_byval_arg_displacement(&self) -> Option<i64> {
        None
    }

    fn type_valuetype_displacement(&self) -> Option<i64> {
        None
    }

    /// `klass->byval_arg.valuetype` 所在字相对 klass 的位移。
    fn class_value_type_word_displacement(&self) -> Option<i64> {
        match (
            self.class_byval_arg_displacement(),
            self.type_valuetype_displacement(),
        ) {
            (Some(byval), Some(valuetype)) => Some(byval + valuetype),
            _ => None,
        }
    }

    fn delegate_target_displacement(&self) -> Option<i64> {
        None
    }

    /// 当前方法 CodeGenModule RGCTX 表的第 `slotIndex` 项。
    fn find_rgctx_slot(
        &self,
        _method: &MethodKey,
        _slot_index: i32,
    ) -> Option<MetadataUsageBinding> {
        None
    }

    fn rgctx_slot_count(&self, _method: &MethodKey) -> i32 {
        64
    }

    /// 当前类型 CodeGenModule RGCTX 表的第 `slotIndex` 项。
    fn find_class_rgctx_slot(
        &self,
        _owner: &TypeKey,
        _slot_index: i32,
    ) -> Option<MetadataUsageBinding> {
        None
    }

    fn class_rgctx_slot_count(&self, _owner: &TypeKey) -> i32 {
        64
    }

    /// 画像量出的 `Il2CppObject` 体积。
    fn object_header_size(&self) -> Option<i64> {
        None
    }

    fn find_static_field(&self, owner: &TypeKey, offset: i64) -> Option<InstanceFieldBinding>;

    /// 静态字段在 `klass->static_fields` 里的偏移。
    fn static_field_offset(&self, _field: &FieldKey) -> Option<i64> {
        None
    }

    /// 宿主类型静态存储里的全部字段。
    fn complete_static_fields(&self, _owner: &TypeKey) -> Option<Arc<[ValueTypeField]>> {
        None
    }

    /// 嵌套编译器类型会撞名。宿主方法的声明类型能唯一钉住外层时再查一次。
    fn find_static_field_ctx(
        &self,
        owner: &TypeKey,
        offset: i64,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        self.find_static_field(owner, offset)
    }

    /// ThreadStatic 字段的存储不在 `klass->static_fields`。
    fn find_thread_static_field(
        &self,
        _owner: &TypeKey,
        _offset: i64,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        None
    }

    /// 该类型是否声明了 ThreadStatic 字段。
    fn has_thread_static_fields(
        &self,
        _owner: &TypeKey,
        _context_declaring_type: Option<&TypeKey>,
    ) -> bool {
        false
    }

    /// `klass->static_fields` 上相对 `fieldName` 再偏 `delta` 个静态字段。
    fn find_adjacent_static_field(
        &self,
        _owner: &TypeKey,
        _field_name: &str,
        _delta: i32,
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        None
    }
}

/// 按运行时槽地址找回 usage。
pub trait IUsageAddressLookup {
    fn find_usage_at(&self, address: u64) -> Option<MetadataUsageBinding>;
}

/// `fieldRefs[index]` 指向的字段 RVA 初值。长度必须正好是调用方要的字节数。
pub trait IFieldInitializerData: Send + Sync {
    fn try_get(&self, field_ref_index: i32, byte_count: i32) -> Option<Vec<u8>>;

    /// C# `FieldRvaTable.TryRef`：`fieldRefs[fieldRefIndex]` → `(typeIndex, fieldIndex)`。
    fn try_ref(&self, _field_ref_index: i32) -> Option<(i32, i32)> {
        None
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceFieldBinding {
    pub key: FieldKey,
    pub ty: TypeConstraint,
}

/// 值类型的一个实例字段：键、相对值起点的位移、类型。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueTypeField {
    pub key: FieldKey,
    pub offset: i32,
    pub ty: TypeConstraint,
}

// MachineOperation is re-exported for resolver signatures in downstream waves.
#[allow(dead_code)]
fn _machine_operation_marker(_: &MachineOperation) {}

#[allow(dead_code)]
fn _evidence_marker(_: &EvidenceSet) {}
