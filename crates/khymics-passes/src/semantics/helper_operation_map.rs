//! Port of `Khymics.Decompiler/Semantics/HelperOperationMap.cs`.

use indexmap::IndexSet;

use super::runtime_operations::{HelperEffect, RuntimeOperation};

/// 把 codegen helper / C API 名字折成 `RuntimeOperation`。
pub struct HelperOperationMap;

impl HelperOperationMap {
    pub fn from_name(name: Option<&str>) -> Option<RuntimeOperation> {
        let name = name.filter(|name| !name.trim().is_empty())?;
        // Itanium 改名的 C++ 符号不是 il2cpp 的 C API / codegen helper。
        if name.starts_with("_Z") {
            return None;
        }
        let n = name.to_lowercase();
        let contains = |needle: &str| n.contains(needle);
        // 精确/高优先级跨版本助手分类（优先于宽泛后缀/子串规则）。
        if n == "il2cpp_codegen_runtime_constrained_call"
            || n.ends_with("_runtime_constrained_call")
        {
            return Some(RuntimeOperation::ConstrainedCall);
        }
        if n == "il2cpp_codegen_get_runtime_constrained_call_data"
            || n.ends_with("_get_runtime_constrained_call_data")
        {
            return Some(RuntimeOperation::ConstrainedCallData);
        }
        if n == "il2cpp_codegen_get_runtime_static_constrained_call_data"
            || n.ends_with("_get_runtime_static_constrained_call_data")
        {
            return Some(RuntimeOperation::StaticConstrainedCallData);
        }
        if contains("box_unbox") {
            return Some(RuntimeOperation::BoxUnbox);
        }
        if contains("is_fake_boxed_object")
            || contains("box_constrained_this")
            || contains("check_ldftn_constrained")
            || contains("object_get_class_constrained")
        {
            return None;
        }
        if contains("isinst_runtime") {
            return Some(RuntimeOperation::IsInstRuntime);
        }
        if contains("read_memory_barrier") {
            return Some(RuntimeOperation::ReadMemoryBarrier);
        }
        if contains("delegate_invoke_") {
            return Some(RuntimeOperation::DelegateInvoke);
        }
        if contains("runtime_helpers_initialize_array") {
            return Some(RuntimeOperation::InitializeArray);
        }
        if contains("is_assignable_from") || contains("isassignablefrom") {
            return Some(RuntimeOperation::IsAssignableFrom);
        }
        // `il2cpp_exception_from_name_msg` 等：造异常对象，不抛。
        if contains("exception_from_name")
            || (contains("get_") && n.ends_with("exception"))
            || contains("get_exception_")
        {
            return Some(RuntimeOperation::ExceptionNew);
        }
        if contains("compare_exchange") {
            return Some(RuntimeOperation::CompareExchange);
        }
        if contains("exchange_pointer") || contains("atomic_exchange") {
            return Some(RuntimeOperation::Exchange);
        }
        if n == "szarraynew" || n == "genarraynew" || contains("array_new") || contains("arraynew")
        {
            return Some(RuntimeOperation::ArrayNew);
        }
        if contains("object_new") || contains("objectnew") {
            return Some(RuntimeOperation::ObjectNew);
        }
        if contains("runtime_class_init") || contains("class_init") || contains("classinit") {
            return Some(RuntimeOperation::ClassInit);
        }
        if contains("unbox") {
            return Some(RuntimeOperation::Unbox);
        }
        if n == "box"
            || n.ends_with("_box")
            || contains("value_box")
            || contains("object_box")
            || contains("codegen_box")
        {
            return Some(RuntimeOperation::Box);
        }
        if contains("isinst") {
            return Some(RuntimeOperation::IsInst);
        }
        if contains("castclass") {
            return Some(RuntimeOperation::CastClass);
        }
        // `il2cpp_gc_has_strict_wbarriers` 等只是查询 / 配置，不是屏障本身。
        if contains("write_barrier") || contains("wbarrier_set") || contains("writebarrier") {
            return Some(RuntimeOperation::WriteBarrier);
        }
        if contains("memory_barrier") || contains("memorybarrier") {
            return Some(RuntimeOperation::MemoryBarrier);
        }
        if contains("raise_exception")
            || (contains("raise_") && n.ends_with("_exception"))
            || n.ends_with("throw")
        {
            return Some(RuntimeOperation::Throw);
        }
        if contains("runtime_metadata") || contains("metadata_init") {
            return Some(RuntimeOperation::MetadataInit);
        }
        if contains("type_init") || contains("typeinit") {
            return Some(RuntimeOperation::TypeInit);
        }
        if contains("field_data") {
            return Some(RuntimeOperation::FieldData);
        }
        if contains("rgctx") {
            return Some(RuntimeOperation::Rgctx);
        }
        if contains("getvirtualmethod") || contains("virtual_method") {
            return Some(RuntimeOperation::Virtual);
        }
        if contains("getinterfacemethod") || contains("interface_method") {
            return Some(RuntimeOperation::Interface);
        }
        if contains("get_executing_assembly") {
            return Some(RuntimeOperation::GetExecutingAssembly);
        }
        if contains("delegate") && !contains("set_closed_delegate") {
            return Some(RuntimeOperation::Delegate);
        }
        None
    }

    /// C# `AuthorizedOperations(IEnumerable<CodegenHelperProfile>?)`.
    pub fn authorized_operations(
        helpers: Option<&[khymics_frontend::profiles::CodegenHelperProfile]>,
    ) -> IndexSet<RuntimeOperation> {
        let mut authorized = IndexSet::new();
        for helper in helpers.unwrap_or(&[]) {
            if let Some(operation) = Self::from_name(Some(&helper.name)) {
                authorized.insert(operation);
            }
        }
        authorized
    }

    pub fn default_effects(operation: RuntimeOperation) -> HelperEffect {
        match operation {
            RuntimeOperation::ObjectNew | RuntimeOperation::ArrayNew | RuntimeOperation::Box => {
                HelperEffect::ALLOCATES | HelperEffect::WRITES_MEMORY | HelperEffect::MAY_THROW
            }
            RuntimeOperation::ClassInit
            | RuntimeOperation::TypeInit
            | RuntimeOperation::MetadataInit => {
                HelperEffect::INITIALIZES_RUNTIME | HelperEffect::WRITES_MEMORY
            }
            RuntimeOperation::Unbox => HelperEffect::READS_MEMORY | HelperEffect::MAY_THROW,
            RuntimeOperation::WriteBarrier => HelperEffect::WRITES_MEMORY,
            RuntimeOperation::MemoryBarrier => {
                HelperEffect::READS_MEMORY | HelperEffect::WRITES_MEMORY
            }
            RuntimeOperation::Throw => HelperEffect::MAY_THROW | HelperEffect::NO_RETURN,
            RuntimeOperation::IsInst => HelperEffect::READS_MEMORY,
            RuntimeOperation::CastClass => HelperEffect::READS_MEMORY | HelperEffect::MAY_THROW,
            RuntimeOperation::Virtual
            | RuntimeOperation::Interface
            | RuntimeOperation::Delegate => {
                HelperEffect::DISPATCHES_CALL | HelperEffect::INVOKES_MANAGED_CODE
            }
            RuntimeOperation::Rgctx | RuntimeOperation::FieldData => {
                HelperEffect::USES_METADATA | HelperEffect::READS_MEMORY
            }
            RuntimeOperation::ExceptionNew => HelperEffect::ALLOCATES | HelperEffect::WRITES_MEMORY,
            RuntimeOperation::IsAssignableFrom => HelperEffect::READS_MEMORY,
            RuntimeOperation::Terminate | RuntimeOperation::UnwindResume => HelperEffect::NO_RETURN,
            RuntimeOperation::CompareExchange | RuntimeOperation::Exchange => {
                HelperEffect::READS_MEMORY | HelperEffect::WRITES_MEMORY
            }
            RuntimeOperation::FloatAggregateMultiply => {
                HelperEffect::READS_MEMORY | HelperEffect::WRITES_MEMORY
            }
            RuntimeOperation::NullCheck => HelperEffect::MAY_THROW,
            RuntimeOperation::ArrayStoreCheck => {
                HelperEffect::READS_MEMORY | HelperEffect::MAY_THROW
            }
            RuntimeOperation::ArrayElementLoad => {
                HelperEffect::READS_MEMORY | HelperEffect::MAY_THROW
            }
            RuntimeOperation::GetExecutingAssembly => {
                HelperEffect::USES_METADATA | HelperEffect::READS_MEMORY
            }
            RuntimeOperation::ConstrainedCall => {
                HelperEffect::DISPATCHES_CALL
                    | HelperEffect::INVOKES_MANAGED_CODE
                    | HelperEffect::READS_MEMORY
                    | HelperEffect::WRITES_MEMORY
                    | HelperEffect::ALLOCATES
                    | HelperEffect::MAY_THROW
            }
            RuntimeOperation::ConstrainedCallData => {
                HelperEffect::READS_MEMORY
                    | HelperEffect::WRITES_MEMORY
                    | HelperEffect::ALLOCATES
                    | HelperEffect::MAY_THROW
            }
            RuntimeOperation::StaticConstrainedCallData => {
                HelperEffect::READS_MEMORY | HelperEffect::WRITES_MEMORY | HelperEffect::MAY_THROW
            }
            RuntimeOperation::BoxUnbox => {
                HelperEffect::READS_MEMORY
                    | HelperEffect::WRITES_MEMORY
                    | HelperEffect::ALLOCATES
                    | HelperEffect::MAY_THROW
            }
            RuntimeOperation::IsInstRuntime => HelperEffect::READS_MEMORY,
            RuntimeOperation::ReadMemoryBarrier => HelperEffect::READS_MEMORY,
            RuntimeOperation::DelegateInvoke => {
                HelperEffect::DISPATCHES_CALL
                    | HelperEffect::INVOKES_MANAGED_CODE
                    | HelperEffect::READS_MEMORY
                    | HelperEffect::WRITES_MEMORY
                    | HelperEffect::MAY_THROW
            }
            RuntimeOperation::InitializeArray => {
                HelperEffect::READS_MEMORY | HelperEffect::WRITES_MEMORY | HelperEffect::MAY_THROW
            }
        }
    }
}
