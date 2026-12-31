//! Port of `Khymics.Decompiler/Profiles/Il2CppRuntimeLayout.cs`.
//!
//! 语义恢复要用到的 libil2cpp 运行时结构偏移。值来自画像的 `compiled_layouts`，
//! 量不到就是 `None`，对应的恢复直接不做，绝不退化成写死的数字。

use indexmap::IndexMap;
use khymics_core::model::TypeKey;

use super::compiled_layout_lookup::CompiledLayoutLookup;
use super::runtime_structure_model::RuntimeStructureModel;
use super::source_profile_models::{ClangTypeLayout, SourceProfileBundle};
use super::unity_version_comparer::UnityVersionComparer;

fn checked_long(value: u64) -> Option<i64> {
    i64::try_from(value).ok()
}

fn offset_long(layout: Option<&ClangTypeLayout>, field: &str) -> Option<i64> {
    CompiledLayoutLookup::try_offset(layout, field).and_then(checked_long)
}

/// `Il2CppClass.static_fields` 等运行时结构偏移（画像 `compiled_layouts` 量出）。
#[derive(Clone, Debug)]
pub struct Il2CppRuntimeLayout {
    pub static_fields: i64,
    pub interface_dispatch: Option<InterfaceDispatchLayout>,
    pub method_info_klass: Option<i64>,
    pub class_rgctx_data: Option<i64>,
    pub pointer_size: i64,
    pub delegate_invoke: Option<DelegateInvokeLayout>,
    pub object_header_size: Option<i64>,
    pub cast_class: Option<i64>,
    pub method_info_rgctx_data: Option<i64>,
    pub type_hierarchy: Option<i64>,
    pub type_hierarchy_depth: Option<i64>,
    pub method_info_invoke: Option<MethodInfoInvokeLayout>,
    pub stack_slot_size: Option<i64>,
    pub instance_size: Option<i64>,
    pub byval_arg: Option<i64>,
    pub type_valuetype: Option<i64>,
    pub class_fields: Option<i64>,
    pub field_info_size: Option<i64>,
    pub field_info_offset: Option<i64>,
    pub class_name: Option<i64>,
    pub class_namespace: Option<i64>,
    pub class_element_class: Option<i64>,
    pub defaults_string_class: Option<i64>,
    pub defaults_classes: Option<IndexMap<i64, TypeKey>>,
    pub defaults_corlib: Option<i64>,
    pub defaults_size: Option<i64>,
    pub class_parent: Option<i64>,
    pub class_cctor_finished: Option<i64>,
    pub class_element_size: Option<i64>,
    pub defaults_init_classes: Option<IndexMap<i64, TypeKey>>,
    pub field_info_parent: Option<i64>,
    /// 运行时结构的完整成员表（`RuntimeStructureModel`）。
    pub structures: Option<RuntimeStructureModel>,
}

impl Il2CppRuntimeLayout {
    pub fn from_profile(profile: Option<&SourceProfileBundle>) -> Option<Self> {
        let profile = profile?;
        let klass = CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "Il2CppClass");
        let static_fields = offset_long(klass, "static_fields")?;

        let method_info = CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "MethodInfo");
        let method_info_klass = offset_long(method_info, "klass");
        let method_info_rgctx = offset_long(method_info, "rgctx_data");
        let class_rgctx = offset_long(klass, "rgctx_data");

        let il2cpp_object =
            CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "Il2CppObject");
        let object_header = il2cpp_object
            .filter(|layout| layout.size > 0)
            .and_then(|layout| checked_long(layout.size));

        let field_info = CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "FieldInfo");
        let field_info_size = field_info
            .filter(|layout| layout.size > 0)
            .and_then(|layout| checked_long(layout.size));
        let field_info_offset = offset_long(field_info, "offset");
        let field_info_parent = offset_long(field_info, "parent");

        // Il2CppDefaults.string_class：2020.3 实测 136，2021–6000 实测 144。
        let defaults =
            CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "Il2CppDefaults");
        let defaults_string_class = offset_long(defaults, "string_class");
        // Il2CppDefaults.corlib 与整张表的大小：由它反推 il2cpp_defaults 的地址。
        let defaults_corlib = offset_long(defaults, "corlib");
        let defaults_size = defaults
            .filter(|layout| layout.size > 0)
            .and_then(|layout| checked_long(layout.size));

        // 类初始化守卫读的那一格：2021–6000 是 cctor_finished_or_no_cctor；2020 是 cctor_finished。
        let class_cctor_finished = offset_long(klass, "cctor_finished_or_no_cctor")
            .or_else(|| offset_long(klass, "cctor_finished"));

        let pointer_size: i64 = if crate::disasm::call_abi::is_arm32() {
            4
        } else {
            8
        };
        Some(Self {
            static_fields,
            interface_dispatch: InterfaceDispatchLayout::from_profile(profile, klass, pointer_size),
            method_info_klass,
            class_rgctx_data: class_rgctx,
            pointer_size,
            delegate_invoke: DelegateInvokeLayout::from_profile(profile),
            object_header_size: object_header,
            cast_class: offset_long(klass, "cast_class"),
            method_info_rgctx_data: method_info_rgctx,
            type_hierarchy: offset_long(klass, "typeHierarchy"),
            type_hierarchy_depth: offset_long(klass, "typeHierarchyDepth"),
            method_info_invoke: MethodInfoInvokeLayout::from_compiled(method_info, Some(profile)),
            stack_slot_size: offset_long(klass, "stack_slot_size"),
            instance_size: offset_long(klass, "instance_size"),
            byval_arg: offset_long(klass, "byval_arg"),
            type_valuetype: Self::type_valuetype_offset(profile, pointer_size),
            class_fields: offset_long(klass, "fields"),
            field_info_size,
            field_info_offset,
            class_name: offset_long(klass, "name"),
            class_namespace: offset_long(klass, "namespaze"),
            class_element_class: offset_long(klass, "element_class"),
            defaults_string_class,
            defaults_classes: Self::defaults_class_slots(defaults, DEFAULTS_CLASS_TYPES),
            defaults_corlib,
            defaults_size,
            class_parent: offset_long(klass, "parent"),
            class_cctor_finished,
            class_element_size: offset_long(klass, "element_size"),
            defaults_init_classes: Self::defaults_class_slots(defaults, DEFAULTS_INIT_TYPES),
            field_info_parent,
            structures: RuntimeStructureModel::from_profile(Some(profile), pointer_size),
        })
    }

    /// `Il2CppDefaults` 里指向密封基元 / 字符串类的槽。
    fn defaults_class_slots(
        defaults: Option<&ClangTypeLayout>,
        types: &[(&str, &str, &str)],
    ) -> Option<IndexMap<i64, TypeKey>> {
        let defaults = defaults?;
        let mut slots: IndexMap<i64, TypeKey> = IndexMap::new();
        for (field, namespace, type_name) in types {
            let Some(offset) = offset_long(Some(defaults), field) else {
                continue;
            };

            slots
                .entry(offset)
                .or_insert_with(|| TypeKey::new("mscorlib.dll", *namespace, *type_name));
        }

        if slots.is_empty() { None } else { Some(slots) }
    }

    /// 判断程序集名是否属于核心基类库（mscorlib.dll / System.Private.CoreLib.dll / netstandard）。
    pub fn is_corlib_assembly(assembly_name: Option<&str>) -> bool {
        let Some(assembly) = assembly_name.filter(|name| !name.is_empty()) else {
            return false;
        };

        assembly.eq_ignore_ascii_case("mscorlib.dll")
            || assembly.eq_ignore_ascii_case("mscorlib")
            || assembly.eq_ignore_ascii_case("System.Private.CoreLib.dll")
            || assembly.eq_ignore_ascii_case("System.Private.CoreLib")
            || assembly.eq_ignore_ascii_case("netstandard.dll")
            || assembly.eq_ignore_ascii_case("netstandard")
    }

    /// `Il2CppType` 打包字的位移。valuetype 位仍在这个字的 MSB。
    fn type_valuetype_offset(profile: &SourceProfileBundle, pointer_size: i64) -> Option<i64> {
        let il2cpp_type = CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "Il2CppType");
        for name in ["valuetype", "pinned", "byref", "attrs", "type", "num_mods"] {
            if let Some(offset) = offset_long(il2cpp_type, name) {
                return Some(offset);
            }
        }

        if let Some(layout) = il2cpp_type
            && layout.size > 0
            && layout.size >= (pointer_size as u64).saturating_add(4)
        {
            return Some(pointer_size);
        }

        None
    }
}

// int_class / uint_class 是 IntPtr / UIntPtr，不是 Int32 / UInt32：记错了，
// `obj->klass == defaults->int_class` 会写成 `obj is int`。
const DEFAULTS_CLASS_TYPES: &[(&str, &str, &str)] = &[
    ("boolean_class", "System", "Boolean"),
    ("char_class", "System", "Char"),
    ("byte_class", "System", "Byte"),
    ("sbyte_class", "System", "SByte"),
    ("int16_class", "System", "Int16"),
    ("uint16_class", "System", "UInt16"),
    ("int32_class", "System", "Int32"),
    ("uint32_class", "System", "UInt32"),
    ("int64_class", "System", "Int64"),
    ("uint64_class", "System", "UInt64"),
    ("single_class", "System", "Single"),
    ("double_class", "System", "Double"),
    ("int_class", "System", "IntPtr"),
    ("uint_class", "System", "UIntPtr"),
    ("string_class", "System", "String"),
    // object_class 是 catch-all：2020.3 在 8，2021–6000 在 16，只认画像里的 offsetof。
    ("object_class", "System", "Object"),
    ("exception_class", "System", "Exception"),
];

const DEFAULTS_INIT_TYPES: &[(&str, &str, &str)] = &[
    ("boolean_class", "System", "Boolean"),
    ("char_class", "System", "Char"),
    ("byte_class", "System", "Byte"),
    ("sbyte_class", "System", "SByte"),
    ("int16_class", "System", "Int16"),
    ("uint16_class", "System", "UInt16"),
    ("int32_class", "System", "Int32"),
    ("uint32_class", "System", "UInt32"),
    ("int64_class", "System", "Int64"),
    ("uint64_class", "System", "UInt64"),
    ("single_class", "System", "Single"),
    ("double_class", "System", "Double"),
    ("int_class", "System", "IntPtr"),
    ("uint_class", "System", "UIntPtr"),
    ("string_class", "System", "String"),
    ("object_class", "System", "Object"),
    ("exception_class", "System", "Exception"),
    ("void_class", "System", "Void"),
    ("enum_class", "System", "Enum"),
    ("array_class", "System", "Array"),
    ("value_type_class", "System", "ValueType"),
    ("delegate_class", "System", "Delegate"),
    ("multicastdelegate_class", "System", "MulticastDelegate"),
    (
        "asyncresult_class",
        "System.Runtime.Remoting.Messaging",
        "AsyncResult",
    ),
    (
        "manualresetevent_class",
        "System.Threading",
        "ManualResetEvent",
    ),
    ("typehandle_class", "System", "RuntimeTypeHandle"),
    ("methodhandle_class", "System", "RuntimeMethodHandle"),
    ("fieldhandle_class", "System", "RuntimeFieldHandle"),
    ("systemtype_class", "System", "Type"),
    ("runtimetype_class", "System", "RuntimeType"),
    ("thread_class", "System.Threading", "Thread"),
    ("appdomain_class", "System", "AppDomain"),
    ("appdomain_setup_class", "System", "AppDomainSetup"),
    ("member_info_class", "System.Reflection", "MemberInfo"),
    ("field_info_class", "System.Reflection", "FieldInfo"),
    ("method_info_class", "System.Reflection", "MethodInfo"),
    ("property_info_class", "System.Reflection", "PropertyInfo"),
    ("event_info_class", "System.Reflection", "EventInfo"),
    ("stringbuilder_class", "System.Text", "StringBuilder"),
    ("stack_frame_class", "System.Diagnostics", "StackFrame"),
    ("stack_trace_class", "System.Diagnostics", "StackTrace"),
    ("typed_reference_class", "System", "TypedReference"),
    ("version", "System", "Version"),
    ("culture_info", "System.Globalization", "CultureInfo"),
    ("assembly_class", "System.Reflection", "RuntimeAssembly"),
    ("assembly_name_class", "System.Reflection", "AssemblyName"),
    ("module_class", "System.Reflection", "RuntimeModule"),
    (
        "parameter_info_class",
        "System.Reflection",
        "RuntimeParameterInfo",
    ),
    ("dbnull_class", "System", "DBNull"),
    ("attribute_class", "System", "Attribute"),
    (
        "customattribute_data_class",
        "System.Reflection",
        "CustomAttributeData",
    ),
    (
        "customattribute_typed_argument_class",
        "System.Reflection",
        "CustomAttributeTypedArgument",
    ),
    (
        "customattribute_named_argument_class",
        "System.Reflection",
        "CustomAttributeNamedArgument",
    ),
    ("marshalbyrefobject_class", "System", "MarshalByRefObject"),
    (
        "safe_handle_class",
        "System.Runtime.InteropServices",
        "SafeHandle",
    ),
    ("system_exception_class", "System", "SystemException"),
    ("argument_exception_class", "System", "ArgumentException"),
    ("system_guid_class", "System", "Guid"),
    // Unity 6000.5+ / CoreCLR 新增 Il2CppDefaults 槽位（旧版本画像中不存在时自动跳过）。
    ("void_ptr_class", "System", "Void*"),
    ("app_context_class", "System", "AppContext"),
    (
        "assembly_load_context_class",
        "System.Runtime.Loader",
        "AssemblyLoadContext",
    ),
    ("stream_class", "System.IO", "Stream"),
    (
        "runtime_customattribute_data_class",
        "System.Reflection",
        "RuntimeCustomAttributeData",
    ),
    (
        "generic_readonlycollection_class",
        "System.Collections.ObjectModel",
        "ReadOnlyCollection`1",
    ),
];

/// `MethodInfo` 上跟调用约定有关的三个指针域。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MethodInfoInvokeLayout {
    pub method_pointer: i64,
    pub invoker_method: i64,
    pub virtual_method_pointer: Option<i64>,
    pub has_return_pointer_override: Option<bool>,
}

impl MethodInfoInvokeLayout {
    pub fn has_return_pointer(&self) -> bool {
        self.has_return_pointer_override
            .unwrap_or(self.virtual_method_pointer.is_some())
    }

    pub fn from_compiled(
        method_info: Option<&ClangTypeLayout>,
        profile: Option<&SourceProfileBundle>,
    ) -> Option<Self> {
        let method_pointer = offset_long(method_info, "methodPointer")?;
        let invoker = offset_long(method_info, "invoker_method")?;
        let virtual_pointer = offset_long(method_info, "virtualMethodPointer");

        let has_return_pointer = if virtual_pointer.is_some() {
            Some(true)
        } else if profile.is_some_and(|profile| !profile.unity_version.trim().is_empty()) {
            Some(
                UnityVersionComparer::compare(
                    Some(&profile.unwrap().unity_version),
                    Some("2021.1.0"),
                ) != std::cmp::Ordering::Less,
            )
        } else {
            None
        };

        Some(Self {
            method_pointer,
            invoker_method: invoker,
            virtual_method_pointer: virtual_pointer,
            has_return_pointer_override: has_return_pointer,
        })
    }
}

/// 委托 `Invoke` 内联调用的布局事实。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DelegateInvokeLayout {
    pub invoke_impl: i64,
    pub method: i64,
    pub invoke_impl_this: Option<i64>,
    pub method_ptr: Option<i64>,
    pub target: Option<i64>,
}

impl DelegateInvokeLayout {
    pub fn from_profile(profile: &SourceProfileBundle) -> Option<Self> {
        let layout = CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "Il2CppDelegate");
        let invoke_impl = offset_long(layout, "invoke_impl")?;
        let method = offset_long(layout, "method")?;
        let invoke_this = offset_long(layout, "invoke_impl_this");
        let method_ptr = offset_long(layout, "method_ptr");
        if invoke_this.is_none() && method_ptr.is_none() {
            return None;
        }

        Some(Self {
            invoke_impl,
            method,
            invoke_impl_this: invoke_this,
            method_ptr,
            target: offset_long(layout, "target"),
        })
    }
}

/// 接口内联派发的布局事实。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterfaceDispatchLayout {
    pub interface_offsets_count: i64,
    pub interface_offsets: i64,
    pub vtable: i64,
    pub interface_offset_pair_size: i64,
}

impl InterfaceDispatchLayout {
    pub fn from_profile(
        profile: &SourceProfileBundle,
        klass: Option<&ClangTypeLayout>,
        pointer_size: i64,
    ) -> Option<Self> {
        // Unity 2020–6000.5 使用 interfaceOffsets；6000.6 合并为 interfaces，热派发布局相同。
        let has_offsets = CompiledLayoutLookup::try_offset(klass, "interfaceOffsets")
            .or_else(|| CompiledLayoutLookup::try_offset(klass, "interfaces"));
        let offsets = has_offsets.and_then(checked_long)?;
        let count = offset_long(klass, "interface_offsets_count")?;
        let vtable = offset_long(klass, "vtable")?;

        // 快路径循环按 pair 宽度步进；宽度取 pair/data 类型的实测大小，认不出就按两个指针字段推。
        let pair = CompiledLayoutLookup::find(
            Some(&profile.compiled_layouts),
            "Il2CppRuntimeInterfaceOffsetPair",
        )
        .or_else(|| {
            CompiledLayoutLookup::find(
                Some(&profile.compiled_layouts),
                "Il2CppRuntimeInterfaceData",
            )
        });
        let pair_size: i64 = if let Some(pair) = pair.filter(|pair| pair.size > 0) {
            checked_long(pair.size)?
        } else if let Some(second_field) =
            CompiledLayoutLookup::try_offset(pair, "offset").filter(|offset| *offset > 0)
        {
            checked_long(second_field)
                .and_then(|value| value.checked_add(pointer_size))
                .unwrap_or(i64::MAX)
        } else {
            return None;
        };

        if pair_size <= 0 {
            return None;
        }

        Some(Self {
            interface_offsets_count: count,
            interface_offsets: offsets,
            vtable,
            interface_offset_pair_size: pair_size,
        })
    }
}
