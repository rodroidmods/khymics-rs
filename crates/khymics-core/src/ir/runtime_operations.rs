//! Port of `Khymics.Decompiler/Semantics/RuntimeOperations.cs`
//! (the parts Analysis depends on: `RuntimeOperation`, `HelperEffect`,
//! `HelperIdentity`, `HelperAddressBindingTable`).

use std::sync::Arc;

use indexmap::IndexMap;
use crate::evidence::{EvidenceConfidence, EvidenceSet};
use super::type_constraints::TypeConstraint;
use crate::model::TypeKey;

/// IL2CPP 运行时调用的规范化语义名称。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuntimeOperation {
    ClassInit,
    TypeInit,
    ObjectNew,
    ArrayNew,
    Box,
    Unbox,
    IsInst,
    CastClass,
    WriteBarrier,
    Throw,
    Rgctx,
    MetadataInit,
    FieldData,
    Virtual,
    Interface,
    Delegate,
    /// 造一个运行时异常对象（`Exception::FromNameMsg` 一族）：结果是新对象，类型在 `HelperIdentity.ManagedType`。
    ExceptionNew,
    /// `Class::IsAssignableFrom(klass, oklass)`。
    IsAssignableFrom,
    /// C++ 异常机制的兜底（`__clang_call_terminate`），不返回。
    Terminate,
    /// `il2cpp_codegen_atomic_compare_exchange_pointer(dest, exchange, comparand)`。
    CompareExchange,
    /// `Interlocked::ExchangePointer(location, value)`。
    Exchange,
    /// `il2cpp_codegen_memory_barrier()`：全屏障，语句直接删。
    MemoryBarrier,
    /// libunwind 的 `_Unwind_Resume(exc)`：不返回。
    UnwindResume,
    /// clang 描出的 16×float / 64 字节矩阵乘法叶子。
    FloatAggregateMultiply,
    /// il2cpp 的 `NullCheck(p)` 被描成了函数。
    NullCheck,
    /// il2cpp 的 `ArrayElementTypeCheck(array, value)` 被描成了函数。
    ArrayStoreCheck,
    /// clang `-moutline` 描出的数组带越界检查元素读取 helper。
    ArrayElementLoad,
    /// `il2cpp_codegen_get_executing_assembly(const RuntimeMethod* method)`。
    GetExecutingAssembly,
    /// `il2cpp_codegen_runtime_constrained_call(...)`：6 参 void 受限调用助手。
    ConstrainedCall,
    /// `il2cpp_codegen_get_runtime_constrained_call_data(...)`：5 参受限调用数据解析助手。
    ConstrainedCallData,
    /// `il2cpp_codegen_get_runtime_static_constrained_call_data(...)`：3 参静态受限调用解析助手。
    StaticConstrainedCallData,
    /// `il2cpp_codegen_box_unbox[_change_class](...)`：5 参搬运与装箱转换助手。
    BoxUnbox,
    /// `il2cpp_codegen_isinst_runtime[_check][_class|_sealed](...)`：3 参运行时类型检查助手。
    IsInstRuntime,
    /// `il2cpp_codegen_read_memory_barrier()`：Acquire 读内存屏障。
    ReadMemoryBarrier,
    /// `il2cpp_codegen_delegate_invoke_*(...)`：5 参外联委托分派助手。
    DelegateInvoke,
    /// `il2cpp_codegen_runtime_helpers_initialize_array(array, rvaData)`。
    InitializeArray,
}

pub const RUNTIME_OPERATIONS: &[RuntimeOperation] = &[
    RuntimeOperation::ClassInit,
    RuntimeOperation::TypeInit,
    RuntimeOperation::ObjectNew,
    RuntimeOperation::ArrayNew,
    RuntimeOperation::Box,
    RuntimeOperation::Unbox,
    RuntimeOperation::IsInst,
    RuntimeOperation::CastClass,
    RuntimeOperation::WriteBarrier,
    RuntimeOperation::Throw,
    RuntimeOperation::Rgctx,
    RuntimeOperation::MetadataInit,
    RuntimeOperation::FieldData,
    RuntimeOperation::Virtual,
    RuntimeOperation::Interface,
    RuntimeOperation::Delegate,
    RuntimeOperation::ExceptionNew,
    RuntimeOperation::IsAssignableFrom,
    RuntimeOperation::Terminate,
    RuntimeOperation::CompareExchange,
    RuntimeOperation::Exchange,
    RuntimeOperation::MemoryBarrier,
    RuntimeOperation::UnwindResume,
    RuntimeOperation::FloatAggregateMultiply,
    RuntimeOperation::NullCheck,
    RuntimeOperation::ArrayStoreCheck,
    RuntimeOperation::ArrayElementLoad,
    RuntimeOperation::GetExecutingAssembly,
    RuntimeOperation::ConstrainedCall,
    RuntimeOperation::ConstrainedCallData,
    RuntimeOperation::StaticConstrainedCallData,
    RuntimeOperation::BoxUnbox,
    RuntimeOperation::IsInstRuntime,
    RuntimeOperation::ReadMemoryBarrier,
    RuntimeOperation::DelegateInvoke,
    RuntimeOperation::InitializeArray,
];

impl RuntimeOperation {
    pub fn canonical_name(self) -> &'static str {
        match self {
            RuntimeOperation::ClassInit => "class_init",
            RuntimeOperation::TypeInit => "type_init",
            RuntimeOperation::ObjectNew => "object_new",
            RuntimeOperation::ArrayNew => "array_new",
            RuntimeOperation::Box => "box",
            RuntimeOperation::Unbox => "unbox",
            RuntimeOperation::IsInst => "isinst",
            RuntimeOperation::CastClass => "castclass",
            RuntimeOperation::WriteBarrier => "write_barrier",
            RuntimeOperation::Throw => "throw",
            RuntimeOperation::Rgctx => "rgctx",
            RuntimeOperation::MetadataInit => "metadata_init",
            RuntimeOperation::FieldData => "field_data",
            RuntimeOperation::Virtual => "virtual",
            RuntimeOperation::Interface => "interface",
            RuntimeOperation::Delegate => "delegate",
            RuntimeOperation::ExceptionNew => "exception_new",
            RuntimeOperation::IsAssignableFrom => "is_assignable_from",
            RuntimeOperation::Terminate => "terminate",
            RuntimeOperation::CompareExchange => "compare_exchange",
            RuntimeOperation::Exchange => "exchange",
            RuntimeOperation::MemoryBarrier => "memory_barrier",
            RuntimeOperation::UnwindResume => "unwind_resume",
            RuntimeOperation::FloatAggregateMultiply => "float_aggregate_multiply",
            RuntimeOperation::NullCheck => "null_check",
            RuntimeOperation::ArrayStoreCheck => "array_store_check",
            RuntimeOperation::ArrayElementLoad => "array_element_load",
            RuntimeOperation::GetExecutingAssembly => "get_executing_assembly",
            RuntimeOperation::ConstrainedCall => "constrained_call",
            RuntimeOperation::ConstrainedCallData => "constrained_call_data",
            RuntimeOperation::StaticConstrainedCallData => "static_constrained_call_data",
            RuntimeOperation::BoxUnbox => "box_unbox",
            RuntimeOperation::IsInstRuntime => "isinst_runtime",
            RuntimeOperation::ReadMemoryBarrier => "read_memory_barrier",
            RuntimeOperation::DelegateInvoke => "delegate_invoke",
            RuntimeOperation::InitializeArray => "initialize_array",
        }
    }

    pub fn intrinsic_name(self) -> String {
        format!("il2cpp.{}", self.canonical_name())
    }

    pub fn try_parse_intrinsic(name: &str) -> Option<Self> {
        let canonical = name.strip_prefix("il2cpp.")?;
        RUNTIME_OPERATIONS
            .iter()
            .copied()
            .find(|candidate| candidate.canonical_name() == canonical)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HelperEffect(pub u32);

impl HelperEffect {
    pub const NONE: HelperEffect = HelperEffect(0);
    pub const READS_MEMORY: HelperEffect = HelperEffect(1 << 0);
    pub const WRITES_MEMORY: HelperEffect = HelperEffect(1 << 1);
    pub const ALLOCATES: HelperEffect = HelperEffect(1 << 2);
    pub const MAY_THROW: HelperEffect = HelperEffect(1 << 3);
    pub const NO_RETURN: HelperEffect = HelperEffect(1 << 4);
    pub const INITIALIZES_RUNTIME: HelperEffect = HelperEffect(1 << 5);
    pub const USES_METADATA: HelperEffect = HelperEffect(1 << 6);
    pub const DISPATCHES_CALL: HelperEffect = HelperEffect(1 << 7);
    pub const INVOKES_MANAGED_CODE: HelperEffect = HelperEffect(1 << 8);

    pub fn contains(self, other: HelperEffect) -> bool {
        self.0 & other.0 == other.0
    }

    pub fn union(self, other: HelperEffect) -> HelperEffect {
        HelperEffect(self.0 | other.0)
    }
}

impl std::ops::BitOr for HelperEffect {
    type Output = HelperEffect;

    fn bitor(self, rhs: HelperEffect) -> HelperEffect {
        self.union(rhs)
    }
}

impl std::ops::BitOrAssign for HelperEffect {
    fn bitor_assign(&mut self, rhs: HelperEffect) {
        self.0 |= rhs.0;
    }
}

/// 一个 il2cpp codegen helper 的身份：规范操作、名字、副作用与实参映射。
/// `ArgumentMap`：操作的规范实参各来自调用点的第几个实参；-1 表示不知道（顺延补）；空表示恒等。
/// `Message`：造异常 / 抛异常的 helper 里写死的消息串。
#[derive(Clone, Debug)]
pub struct HelperIdentity {
    pub operation: RuntimeOperation,
    pub name: Arc<str>,
    pub effects: HelperEffect,
    pub argument_count: Option<i32>,
    pub return_type: Option<TypeConstraint>,
    pub managed_type: Option<TypeKey>,
    pub argument_map: Arc<[i32]>,
    pub message: Option<Arc<str>>,
}

impl HelperIdentity {
    pub fn display_name(&self) -> &str {
        if self.name.trim().is_empty() {
            self.operation.canonical_name()
        } else {
            &self.name
        }
    }

    /// 按 `ArgumentMap` 从调用点实参里挑出操作的规范实参。
    pub fn map_arguments<T: Clone>(&self, call_site_arguments: &[T]) -> Vec<T> {
        if self.argument_map.is_empty() {
            return match self.argument_count {
                Some(count) => call_site_arguments
                    .iter()
                    .take(std::cmp::max(0, count) as usize)
                    .cloned()
                    .collect(),
                None => call_site_arguments.to_vec(),
            };
        }

        let mut result: Vec<T> = Vec::with_capacity(self.argument_map.len());
        let mut next = self
            .argument_map
            .iter()
            .copied()
            .filter(|index| *index >= 0)
            .max()
            .unwrap_or(-1)
            + 1;
        for index in self.argument_map.iter() {
            let mut source = *index;
            if source < 0 {
                source = next;
                next += 1;
            }

            if source as usize >= call_site_arguments.len() {
                break;
            }

            result.push(call_site_arguments[source as usize].clone());
        }

        result
    }
}

impl PartialEq for HelperIdentity {
    fn eq(&self, other: &Self) -> bool {
        self.operation == other.operation
            && self.name == other.name
            && self.effects == other.effects
            && self.argument_count == other.argument_count
            && self.return_type == other.return_type
            && self.managed_type == other.managed_type
            && self.argument_map == other.argument_map
            && self.message == other.message
    }
}

impl Eq for HelperIdentity {}

#[derive(Clone, Debug)]
pub struct HelperAddressBinding {
    pub address: u64,
    pub identity: HelperIdentity,
    pub confidence: EvidenceConfidence,
    pub evidence: EvidenceSet,
}

impl HelperAddressBinding {
    pub fn can_rewrite(&self) -> bool {
        self.confidence == EvidenceConfidence::Fact
            && self.evidence.confidence() == EvidenceConfidence::Fact
    }
}

/// 地址可能因版本或注册方式产生冲突；冲突的 Fact 会保守地拒绝改写。
/// Candidate 仅供显示名称使用，绝不从本表取得数据流语义。
#[derive(Clone, Debug, Default)]
pub struct HelperAddressBindingTable {
    bindings: IndexMap<u64, Vec<HelperAddressBinding>>,
}

impl HelperAddressBindingTable {
    pub fn new(bindings: Vec<HelperAddressBinding>) -> Self {
        let mut grouped: IndexMap<u64, Vec<HelperAddressBinding>> = IndexMap::new();
        for binding in bindings {
            grouped.entry(binding.address).or_default().push(binding);
        }
        for group in grouped.values_mut() {
            group.sort_by(|left, right| {
                right.confidence.cmp(&left.confidence).then_with(|| {
                    left.identity
                        .display_name()
                        .cmp(right.identity.display_name())
                })
            });
        }
        Self { bindings: grouped }
    }

    pub fn get_bindings(&self, address: u64) -> &[HelperAddressBinding] {
        self.bindings
            .get(&address)
            .map(|bindings| bindings.as_slice())
            .unwrap_or(&[])
    }

    pub fn addresses(&self) -> impl Iterator<Item = u64> + '_ {
        self.bindings.keys().copied()
    }

    pub fn try_get_display_name(&self, address: u64) -> Option<(Arc<str>, EvidenceSet)> {
        let bindings = self.bindings.get(&address)?;
        // Distinct display names by value.
        let mut distinct: Vec<String> = Vec::new();
        for binding in bindings
            .iter()
            .filter(|binding| binding.confidence != EvidenceConfidence::Unknown)
        {
            let name = binding.identity.display_name().to_string();
            if !distinct.contains(&name) {
                distinct.push(name);
            }
        }
        if distinct.len() != 1 {
            return None;
        }
        let resolved = distinct[0].clone();
        let evidence = bindings
            .iter()
            .filter(|binding| {
                binding.confidence != EvidenceConfidence::Unknown
                    && binding.identity.display_name() == resolved
            })
            .fold(EvidenceSet::empty(), |current, binding| {
                current.union(&binding.evidence)
            });
        Some((Arc::from(resolved.as_str()), evidence))
    }

    pub fn try_get_fact(&self, address: u64) -> Option<(HelperIdentity, EvidenceSet)> {
        let bindings = self.bindings.get(&address)?;
        let facts: Vec<&HelperAddressBinding> = bindings
            .iter()
            .filter(|binding| binding.can_rewrite())
            .collect();
        let mut identities: Vec<&HelperIdentity> = Vec::new();
        for binding in &facts {
            if !identities.contains(&&binding.identity) {
                identities.push(&binding.identity);
            }
        }
        if identities.len() != 1 {
            return None;
        }
        let evidence = facts.iter().fold(EvidenceSet::empty(), |current, binding| {
            current.union(&binding.evidence)
        });
        Some((identities[0].clone(), evidence))
    }
}
