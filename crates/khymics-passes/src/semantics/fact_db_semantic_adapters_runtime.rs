//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.Runtime.cs`
//! (additional `impl FactDbSemanticAdapters` block; `IRuntimeStructureFacts`).

use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, ProvenFact};
use khymics_core::ir::TypeConstraint;
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::metadata::fact_models::il2cpp_rgctx_data_type;
use khymics_frontend::metadata::metadata_usage::{
    MetadataUsage, MetadataUsageKind as NativeUsageKind,
};
use khymics_frontend::profiles::Il2CppRuntimeLayout;

use super::fact_db_semantic_adapters::{FactDbSemanticAdapters, managed_type_of};
use super::runtime_structure_facts::{IRuntimeStructureFacts, RuntimeObject, RuntimeObjectKind};
use super::semantic_resolvers::{
    DispatchMethodInfo, InstanceFieldBinding, MetadataUsageBinding, MetadataUsageKind,
    SemanticConstantValue,
};

pub type UsageFact = MetadataUsage;
pub const NATIVE_USAGE_STRING: NativeUsageKind = NativeUsageKind::String;

impl FactDbSemanticAdapters {
    pub fn runtime_layout_value(&self) -> Option<Arc<Il2CppRuntimeLayout>> {
        self.runtime_layout_shared()
    }

    /// 重定位槽里装填的目标地址（`TryRelocationTarget`）。
    pub fn try_relocation_target(&self, slot: u64) -> Option<u64> {
        self.got_target(slot)
    }

    /// `UsageSlot`：usage 槽里装的运行时对象（种类 + 绑定）。
    pub fn usage_slot_object(&self, slot: u64) -> Option<RuntimeObject> {
        let usage = self.facts().metadata_usages().get(&slot)?;
        if !usage.can_rewrite() {
            return None;
        }
        if usage.value.kind == NativeUsageKind::String {
            let literal = self.string_literal(usage.value.index)?;
            if !literal.can_rewrite() {
                return None;
            }
            return Some(RuntimeObject {
                kind: RuntimeObjectKind::String,
                binding: MetadataUsageBinding::new(
                    MetadataUsageKind::StringLiteral,
                    literal.value.clone(),
                    None,
                    None,
                    None,
                    SemanticConstantValue::Text(literal.value.clone()),
                ),
            });
        }
        let kind = match usage.value.kind {
            NativeUsageKind::TypeInfo => RuntimeObjectKind::Klass,
            NativeUsageKind::Type => RuntimeObjectKind::TypeHandle,
            NativeUsageKind::Method | NativeUsageKind::GenericMethod => RuntimeObjectKind::Method,
            NativeUsageKind::Field | NativeUsageKind::FieldData => RuntimeObjectKind::Field,
            _ => return None,
        };
        Some(RuntimeObject {
            kind,
            binding: create_usage_binding(self, &usage.value),
        })
    }

    pub fn class_rgctx_entry_object(&self, owner: &TypeKey, index: i32) -> Option<RuntimeObject> {
        let mut context: Option<TypeKey> = owner.is_constructed().then(|| owner.clone());
        let mut definition = self.match_unique_type(owner);
        // 共享泛型打印形实参（实参全是占位）时：定义照定义找，上下文是定义名 +
        // 位置形参（T、T1…），项按自己的位序膨胀（C# `ClassRgctxEntry`，115–156 行）。
        if let Some(printed) =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(owner)
            && !printed.arguments().is_empty()
            && printed.arguments().iter().all(is_shared_placeholder)
        {
            if definition.is_none() {
                definition = self
                    .owner_of_current_method(owner)
                    .or_else(|| self.match_unique_type(&printed.definition()));
            }
            if definition.is_some() {
                let mut positional = printed.definition();
                positional.generic_arguments =
                    Arc::from(positional_arguments(printed.arguments().len()));
                context = Some(positional);
            }
        }
        let definition = definition?;
        let token = definition.value.token?;
        let module = if definition.value.assembly_name.trim().is_empty() {
            owner.assembly.to_string()
        } else {
            definition.value.assembly_name.to_string()
        };
        let context_key = context
            .as_ref()
            .map(|constructed| MethodKey::new(constructed.clone(), ".rgctx"));
        self.rgctx_entry(&module, token, index, context_key.as_ref())
    }

    /// C# `OwnerOfCurrentMethod`（Runtime.cs 161–167 行）：正在分析的方法就在这个类型上时，
    /// 按当前方法的 token + 程序集认定义（方法表里嵌套类型没外层名、按名字认不出多个时用）。
    pub(crate) fn owner_of_current_method(
        &self,
        owner: &TypeKey,
    ) -> Option<
        khymics_core::evidence::ProvenFact<khymics_frontend::metadata::fact_models::TypeDefinition>,
    > {
        let current =
            super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::current()?;
        let token = current.token?;
        if &current.declaring_type != owner {
            return None;
        }
        let (by_token, _) = self.method_identity_index();
        let indexes = by_token.get(&token)?;
        let methods = self.facts().methods();
        for index in indexes.iter() {
            let Some(method) = methods.get(index) else {
                continue;
            };
            if method.value.token != Some(token) {
                continue;
            }
            let declaring = self.type_definition(method.value.declaring_type_index)?;
            if declaring.value.assembly_name.as_str() == &*owner.assembly {
                return Some(declaring);
            }
        }
        None
    }

    pub fn method_rgctx_entry_object(
        &self,
        owner: &MethodKey,
        index: i32,
    ) -> Option<RuntimeObject> {
        let token = owner.token?;
        let mut module = owner.declaring_type.assembly.to_string();
        if module.trim().is_empty() {
            let definition = self.match_unique_type(&owner.declaring_type).or_else(|| {
                super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(
                    &owner.declaring_type,
                )
                .and_then(|parsed| self.match_unique_type(&parsed.definition()))
            });
            if let Some(definition) = definition {
                module = definition.value.assembly_name.to_string();
            }
        }
        // 打印形/实例体上下文膨胀（`ResolveMethodRgctxContext`，见下）：
        // 具体值特化与打印实参都接上；都没有时表项按定义解。
        let context = resolve_method_rgctx_context(self, owner);
        self.rgctx_entry(&module, token, index, context.as_ref())
    }

    /// C# `RgctxEntry`（基干）：TYPE/CLASS/METHOD/CONSTRAINED/ARRAY/FIELD_OFFSET
    /// 按实例上下文膨胀。
    pub(crate) fn rgctx_entry(
        &self,
        module: &str,
        token: u32,
        index: i32,
        context: Option<&MethodKey>,
    ) -> Option<RuntimeObject> {
        if module.trim().is_empty() || index < 0 {
            return None;
        }
        let entry = self.facts().try_get_rgctx(Some(module), token, index)?;
        if !entry.can_rewrite() {
            return None;
        }
        let slot = &entry.value;
        let binding_for_type = |ty_index: i32| -> Option<TypeConstraint> {
            let resolved = self.resolve_type(ty_index, &entry.evidence, 0);
            Some(match context {
                Some(ctx) => {
                    let args: Vec<TypeKey> = ctx
                        .declaring_type
                        .generic_arguments
                        .iter()
                        .chain(ctx.generic_arguments.iter())
                        .cloned()
                        .collect();
                    if args.is_empty() {
                        resolved
                    } else {
                        super::fact_db_semantic_adapters::substitute_type_parameters(
                            &resolved, &args,
                        )
                    }
                }
                None => resolved,
            })
        };
        match slot.kind {
            il2cpp_rgctx_data_type::TYPE => {
                let ty = binding_for_type(slot.data_index)?;
                let key = managed_type_of(&ty)?;
                Some(RuntimeObject {
                    kind: RuntimeObjectKind::TypeHandle,
                    binding: MetadataUsageBinding::new(
                        MetadataUsageKind::Type,
                        key.full_name(),
                        Some(key),
                        None,
                        None,
                        SemanticConstantValue::None,
                    ),
                })
            }
            il2cpp_rgctx_data_type::CLASS => {
                let ty = binding_for_type(slot.data_index)?;
                let key = managed_type_of(&ty)?;
                Some(RuntimeObject {
                    kind: RuntimeObjectKind::Klass,
                    binding: MetadataUsageBinding::new(
                        MetadataUsageKind::Type,
                        key.full_name(),
                        Some(key),
                        None,
                        None,
                        SemanticConstantValue::None,
                    ),
                })
            }
            il2cpp_rgctx_data_type::METHOD | il2cpp_rgctx_data_type::CONSTRAINED => {
                let method = self.method_key_at_index(slot.data_index)?;
                let constrained = slot.kind == il2cpp_rgctx_data_type::CONSTRAINED;
                let mut binding = MetadataUsageBinding::new(
                    MetadataUsageKind::Method,
                    method_name_with_token(&method),
                    None,
                    Some(method),
                    None,
                    SemanticConstantValue::None,
                );
                binding.constrained_call = constrained;
                Some(RuntimeObject {
                    kind: RuntimeObjectKind::Method,
                    binding,
                })
            }
            il2cpp_rgctx_data_type::ARRAY => {
                let ty = binding_for_type(slot.data_index)?;
                let key = managed_type_of(&ty)?;
                Some(RuntimeObject {
                    kind: RuntimeObjectKind::TypeHandle,
                    binding: MetadataUsageBinding::new(
                        MetadataUsageKind::Type,
                        key.full_name(),
                        Some(key),
                        None,
                        None,
                        SemanticConstantValue::None,
                    ),
                })
            }
            il2cpp_rgctx_data_type::FIELD_OFFSET => {
                let binding = field_offset_rgctx_binding_pub(self, slot, context)?;
                Some(RuntimeObject {
                    kind: RuntimeObjectKind::Field,
                    binding,
                })
            }
            _ => None,
        }
    }

    fn method_key_at_index(&self, index: i32) -> Option<MethodKey> {
        let found = self.method_definition(index)?;
        let owner = self.type_key_for(found.value.declaring_type_index)?;
        let mut key = MethodKey::new(owner, found.value.name.clone());
        if let Some(token) = found.value.token {
            key = key.with_token(token);
        }
        Some(key.with_generic_arity(found.value.generic_arity))
    }

    /// `static_fields(owner) + offset` 上的静态字段（`StaticFieldAt`）。
    pub fn static_field_at_object(
        &self,
        owner: &TypeKey,
        offset: i64,
        _context: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        self.find_static_field_at_offset(owner, offset)
    }

    /// Cos `CallReturnsFirstArgument`：BL 解码目标后问会话回调。
    pub fn call_returns_first_argument_value(&self, call_site: u64) -> bool {
        let Some(callback) = self.returns_first_argument_callback() else {
            return false;
        };
        let Some(word) = self.read_code_word(call_site) else {
            return false;
        };
        if word & 0xFC00_0000 != 0x9400_0000 {
            return false;
        }
        let displacement = (((word & 0x03FF_FFFF) << 6) as i32 >> 6) as i64 * 4;
        let target = (call_site as i64 + displacement) as u64;
        callback(target)
    }

    pub fn internal_call_named_at_value(&self, address: u64) -> Option<DispatchMethodInfo> {
        self.internal_call_names_callback()
            .and_then(|cb| cb(address))
    }

    /// C# `OwnClassView`：全共享打印形实参 → 定义名 + 位置形参键。
    pub fn own_class_view_value(&self, declaring: &TypeKey) -> Option<TypeKey> {
        let printed = super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(declaring);
        let (mut definition, arguments): (TypeKey, Vec<TypeKey>) = match printed {
            Some(parsed)
                if !parsed.arguments().is_empty()
                    && parsed.arguments().iter().all(is_shared_placeholder) =>
            {
                (parsed.definition(), parsed.arguments().to_vec())
            }
            _ => {
                if !declaring.is_constructed()
                    || declaring.generic_arguments.is_empty()
                    || !declaring
                        .generic_arguments
                        .iter()
                        .all(is_shared_placeholder)
                {
                    return None;
                }
                (
                    declaring.definition(),
                    declaring.generic_arguments.iter().cloned().collect(),
                )
            }
        };
        if !definition.name.contains('`') {
            let mut probe = TypeKey::new(
                definition.assembly.clone(),
                definition.namespace.clone(),
                definition.name.clone(),
            );
            probe.generic_arguments = Arc::from(arguments.clone());
            if let Some(matched) = self.match_unique_type(&probe)
                && matched.value.name.contains('`')
            {
                definition.name = Arc::from(matched.value.name.as_str());
            }
        }
        let type_arguments: Vec<TypeKey> = arguments
            .iter()
            .enumerate()
            .map(|(position, _)| {
                TypeKey::new(
                    "",
                    "",
                    if position == 0 {
                        "T".to_string()
                    } else {
                        format!("T{position}")
                    },
                )
            })
            .collect();
        let mut closed = definition;
        closed.generic_arguments = Arc::from(type_arguments);
        Some(closed)
    }

    pub fn proven_field_type(
        &self,
        field: &ProvenFact<khymics_frontend::metadata::fact_models::FieldDefinition>,
    ) -> TypeConstraint {
        field
            .value
            .type_index
            .map(|ti| self.resolve_type(ti, &khymics_core::evidence::EvidenceSet::empty(), 0))
            .unwrap_or_else(
                || TypeConstraint::unknown(khymics_core::evidence::EvidenceSet::empty()),
            )
    }
}

impl IRuntimeStructureFacts for FactDbSemanticAdapters {
    fn runtime_layout(&self) -> Option<Arc<Il2CppRuntimeLayout>> {
        self.runtime_layout_value()
    }

    fn defaults_address(&self) -> Option<u64> {
        self.defaults_address_value()
    }

    fn try_relocation_target(&self, slot: u64) -> Option<u64> {
        self.try_relocation_target(slot)
    }

    fn usage_slot(&self, slot: u64) -> Option<RuntimeObject> {
        self.usage_slot_object(slot)
    }

    fn class_rgctx_entry(&self, owner: &TypeKey, index: i32) -> Option<RuntimeObject> {
        self.class_rgctx_entry_object(owner, index)
    }

    fn method_rgctx_entry(&self, owner: &MethodKey, index: i32) -> Option<RuntimeObject> {
        self.method_rgctx_entry_object(owner, index)
    }

    fn static_field_at(
        &self,
        owner: &TypeKey,
        offset: i64,
        context: &TypeKey,
    ) -> Option<InstanceFieldBinding> {
        self.static_field_at_object(owner, offset, context)
    }

    fn call_returns_first_argument(&self, call_site: u64) -> bool {
        self.call_returns_first_argument_value(call_site)
    }

    fn internal_call_named_at(&self, address: u64) -> Option<DispatchMethodInfo> {
        self.internal_call_named_at_value(address)
    }

    fn instance_fields_lookup(
        &self,
    ) -> Option<&(dyn super::semantic_resolvers::IInstanceFieldLookup + Send + Sync)> {
        Some(self)
    }

    fn abi_layout_classifier(
        &self,
    ) -> Option<&(dyn super::semantic_resolvers::AbiLayoutClassifier + Send + Sync)> {
        Some(self)
    }

    fn own_class_view(&self, declaring: &TypeKey) -> Option<TypeKey> {
        self.own_class_view_value(declaring)
    }
}

/// C# `IsSharedPlaceholder`（Runtime.cs 413–420 行）：`object`、完全共享占位名与枚举占位名。
pub(crate) fn is_shared_placeholder(key: &TypeKey) -> bool {
    (key.namespace.as_ref() == "System" && key.name.as_ref() == "Object")
        || matches!(
            key.name.as_ref(),
            "__Il2CppFullySharedGenericType"
                | "__Il2CppFullySharedGenericStructType"
                | "Il2CppFullySharedGenericAny"
                | "SByteEnum"
                | "ByteEnum"
                | "Int16Enum"
                | "UInt16Enum"
                | "Int32Enum"
                | "UInt32Enum"
                | "Int64Enum"
                | "UInt64Enum"
        )
        || key.name.as_ref().starts_with("__Il2CppFullyShared")
}

/// 位置形参键序列（`T`、`T1`…）：共享打印形上下文用（C# `OwnClassView`/`ClassRgctxEntry` 同款）。
fn positional_arguments(count: usize) -> Vec<TypeKey> {
    (0..count)
        .map(|position| {
            TypeKey::new(
                "",
                "",
                if position == 0 {
                    "T".to_string()
                } else {
                    format!("T{position}")
                },
            )
        })
        .collect()
}

fn method_name_with_token(method: &MethodKey) -> String {
    match method.token {
        Some(token) => format!("{}[0x{:08X}]", method.name, token),
        None => method.name.to_string(),
    }
}

/// C# `CreateUsageBinding`。
pub(crate) fn create_usage_binding(
    adapters: &FactDbSemanticAdapters,
    usage: &MetadataUsage,
) -> MetadataUsageBinding {
    match usage.kind {
        NativeUsageKind::TypeInfo => type_usage(adapters, usage.index, false),
        NativeUsageKind::Type => type_usage(adapters, usage.index, true),
        NativeUsageKind::Method => method_usage(adapters, usage.index),
        NativeUsageKind::GenericMethod => generic_method_usage(adapters, usage.index, None),
        NativeUsageKind::Field => field_ref_usage(adapters, usage.index, "fieldRef"),
        NativeUsageKind::FieldData => field_ref_usage(adapters, usage.index, "fieldData"),
        NativeUsageKind::String => MetadataUsageBinding::new(
            MetadataUsageKind::StringLiteral,
            format!("string[{}]", usage.index),
            None,
            None,
            None,
            SemanticConstantValue::None,
        ),
        _ => MetadataUsageBinding::new(
            MetadataUsageKind::Unknown,
            format!("usage[{}]", usage.index),
            None,
            None,
            None,
            SemanticConstantValue::None,
        ),
    }
}

fn type_usage(adapters: &FactDbSemanticAdapters, index: u32, handle: bool) -> MetadataUsageBinding {
    let fallback = || {
        MetadataUsageBinding::new(
            MetadataUsageKind::Type,
            format!("il2cppType[{index}]"),
            None,
            None,
            None,
            SemanticConstantValue::None,
        )
    };
    let Ok(signed) = i32::try_from(index) else {
        return fallback();
    };
    let resolved = adapters.resolve_type(signed, &khymics_core::evidence::EvidenceSet::empty(), 0);
    let key = adapters
        .type_key_for_type_index(signed)
        .or_else(|| khymics_core::ir::ManagedArrayType::key_of(&resolved));
    let Some(found) = key else {
        return fallback();
    };
    let mut name = found.full_name();
    if handle
        && !found.is_constructed()
        && !found.name.contains('`')
        && let Some(arity) = generic_arity_of(&found.name)
        && arity > 0
        && adapters
            .type_model(signed)
            .is_some_and(|m| matches!(m.value.kind, 0x11 | 0x12))
    {
        name = khymics_core::ir::TypeofName::open(&name, arity);
    }
    MetadataUsageBinding::new(
        MetadataUsageKind::Type,
        name,
        Some(found),
        None,
        None,
        SemanticConstantValue::None,
    )
}

fn generic_arity_of(name: &str) -> Option<i32> {
    let idx = name.rfind('`')?;
    name[idx + 1..].parse::<i32>().ok()
}

fn method_usage(adapters: &FactDbSemanticAdapters, index: u32) -> MetadataUsageBinding {
    let fallback = || {
        MetadataUsageBinding::new(
            MetadataUsageKind::Method,
            format!("method[{index}]"),
            None,
            None,
            None,
            SemanticConstantValue::None,
        )
    };
    let Ok(signed) = i32::try_from(index) else {
        return fallback();
    };
    let Some(found) = adapters.method_definition(signed) else {
        return fallback();
    };
    let Some(owner) = adapters.type_key_for(found.value.declaring_type_index) else {
        return fallback();
    };
    let key = MethodKey::new(owner, found.value.name.clone())
        .with_generic_arity(found.value.generic_arity);
    let display = key.to_string();
    let key = match found.value.token {
        Some(token) => key.with_token(token),
        None => key,
    };
    MetadataUsageBinding::new(
        MetadataUsageKind::Method,
        display,
        None,
        Some(key),
        None,
        SemanticConstantValue::None,
    )
}

fn field_ref_usage(
    adapters: &FactDbSemanticAdapters,
    index: u32,
    label: &str,
) -> MetadataUsageBinding {
    let name = format!("{label}[{index}]");
    let field = i32::try_from(index)
        .ok()
        .and_then(|signed| adapters.field_key_for(signed));
    MetadataUsageBinding::new(
        MetadataUsageKind::Field,
        name,
        None,
        None,
        field,
        SemanticConstantValue::None,
    )
}

pub(crate) fn _evidence_marker(_: EvidenceConfidence) {}

/// C# `ResolveMethodRgctxContext` 基干：已构造的 owner 直接用；打印形实参
/// 按 ResolvePrintedContextArgument 解析（全共享占位则不算具体实参）。
pub(crate) fn resolve_method_rgctx_context(
    adapters: &FactDbSemanticAdapters,
    owner: &MethodKey,
) -> Option<MethodKey> {
    if owner.is_constructed() || owner.declaring_type.is_constructed() {
        return Some(owner.clone());
    }
    // 具体值特化方法体（`_bodyInstance`，C# 195–212 行）：由 MethodSpec 精确解析的
    // 类/方法实参（含完整程序集与命名空间）直接作膨胀上下文，杜绝短名歧义。
    // 只在当前上下文方法与被问的方法一致（或无上下文）时生效。
    if let Some((body_class, body_method)) =
        super::fact_db_semantic_adapters_body_instance::current_body_instance()
        && (!body_class.is_empty() || !body_method.is_empty())
    {
        let current =
            super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::current();
        if current.is_none() || current.as_ref() == Some(owner) {
            let mut body_declaring = owner.declaring_type.clone();
            if !body_class.is_empty() {
                if let Some(parsed) =
                    super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(
                        &owner.declaring_type,
                    )
                {
                    body_declaring = parsed.definition();
                }
                body_declaring.generic_arguments = body_class.clone();
            }
            let mut out = owner.clone();
            out.declaring_type = body_declaring;
            if !body_method.is_empty() {
                out.generic_arguments = body_method.clone();
            }
            return Some(out);
        }
    }
    let mut declaring = owner.declaring_type.clone();
    let mut has_concrete_declaring = false;
    if let Some(parsed) =
        super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(&owner.declaring_type)
        && !parsed.generic_arguments.iter().all(is_shared_placeholder)
    {
        let resolved: Vec<TypeKey> = parsed
            .generic_arguments
            .iter()
            .map(|arg| resolve_printed_context_argument(adapters, arg))
            .collect();
        let mut def = parsed.definition();
        def.generic_arguments = Arc::from(resolved);
        declaring = def;
        has_concrete_declaring = true;
    }
    // 方法名里印的实参（<T> 尾缀）：用同一条打印形切分。
    let probe = TypeKey::new("", "", owner.name.clone());
    let mut method_arguments: Vec<TypeKey> = owner.generic_arguments.iter().cloned().collect();
    let mut has_concrete_method = false;
    if let Some(parsed) =
        super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(&probe)
        && !parsed.generic_arguments.iter().all(is_shared_placeholder)
    {
        method_arguments = parsed
            .generic_arguments
            .iter()
            .map(|arg| resolve_printed_context_argument(adapters, arg))
            .collect();
        has_concrete_method = true;
    }
    if !has_concrete_declaring && !has_concrete_method {
        return None;
    }
    let mut out = owner.clone();
    out.declaring_type = declaring;
    out.generic_arguments = Arc::from(method_arguments);
    Some(out)
}

fn resolve_printed_context_argument(
    adapters: &FactDbSemanticAdapters,
    printed: &TypeKey,
) -> TypeKey {
    if is_shared_placeholder(printed) || is_bare_parameter_key(printed) {
        return printed.clone();
    }
    if let Some(resolved) = adapters.resolve_printed_argument(printed, false) {
        return resolved;
    }
    let canonical = adapters.canonical_printed(printed, false);
    if !canonical.assembly.is_empty() || !canonical.namespace.is_empty() {
        return canonical;
    }
    if let Some(matched) = adapters.match_unique_type(printed)
        && let Some(key) = adapters.type_key_for(matched.value.index)
    {
        return key;
    }
    printed.clone()
}

fn is_bare_parameter_key(key: &TypeKey) -> bool {
    key.assembly.is_empty()
        && key.namespace.is_empty()
        && !key.is_constructed()
        && (key.name.as_ref() == "T"
            || key.name.as_ref() == "TM"
            || (key.name.as_ref().starts_with('T')
                && key.name[1..].chars().all(|c| c.is_ascii_digit())))
}

/// C# `GenericMethodUsage(index, context)`（FactDbSemanticAdapters.cs 10006–10063）：
/// methodSpec 的方法定义 + classInst / methodInst 实参膨胀（context 存在时先代换）。
pub(crate) fn generic_method_usage(
    adapters: &FactDbSemanticAdapters,
    index: u32,
    context: Option<&MethodKey>,
) -> MetadataUsageBinding {
    let fallback = || {
        MetadataUsageBinding::new(
            MetadataUsageKind::Method,
            format!("methodSpec[{index}]"),
            None,
            None,
            None,
            SemanticConstantValue::None,
        )
    };
    let Ok(signed) = i32::try_from(index) else {
        return fallback();
    };
    let Some(spec) = adapters.facts().method_specs().get(&signed).cloned() else {
        return fallback();
    };
    if spec.value.method_definition_index < 0 {
        return fallback();
    }
    let mut definition = method_usage(adapters, spec.value.method_definition_index as u32);
    let Some(mut method) = definition.method.clone() else {
        definition.display_name = Arc::from(format!("methodSpec[{index}]"));
        return definition;
    };
    let mut inflated_declaring: Option<TypeKey> = None;
    if spec.value.class_inst_index >= 0
        && let Some(class_inst) = adapters
            .facts()
            .generic_insts()
            .get(&spec.value.class_inst_index)
            .cloned()
        && let Some(class_arguments) =
            adapters.try_inst_arguments(&class_inst.value, &spec.evidence, context)
    {
        let mut declaring = method.declaring_type.clone();
        declaring.generic_arguments = Arc::from(class_arguments);
        inflated_declaring = Some(declaring.clone());
        method.declaring_type = declaring;
    }
    if spec.value.method_inst_index >= 0
        && let Some(method_inst) = adapters
            .facts()
            .generic_insts()
            .get(&spec.value.method_inst_index)
            .cloned()
        && let Some(method_arguments) =
            adapters.try_inst_arguments(&method_inst.value, &spec.evidence, context)
    {
        method.generic_arguments = Arc::from(method_arguments);
    }
    if inflated_declaring.is_none() && !method.is_constructed() {
        return definition;
    }
    definition.method = Some(method);
    definition.ty = inflated_declaring;
    definition
}

/// 兼容旧调用面：`GenericMethodUsage(index, scope)` 的 `Option` 包装。
pub(crate) fn generic_method_usage_binding(
    adapters: &FactDbSemanticAdapters,
    index: i32,
    scope: Option<&MethodKey>,
) -> Option<MetadataUsageBinding> {
    let index = u32::try_from(index).ok()?;
    Some(generic_method_usage(adapters, index, scope))
}

/// C# `FieldOffsetRgctxBinding`（Runtime.cs）：槽的 ConstrainedType 是宿主模型，
/// DataIndex 是字段在定义字段表中的序号（越界时按绝对下标）。
pub(crate) fn field_offset_rgctx_binding_pub(
    adapters: &FactDbSemanticAdapters,
    slot: &khymics_frontend::metadata::fact_models::RgctxSlot,
    context: Option<&MethodKey>,
) -> Option<MetadataUsageBinding> {
    let owner_model = adapters.type_model(slot.constrained_type)?;
    let declaring_index = if owner_model.value.kind == 0x15 {
        owner_model
            .value
            .generic_definition_index
            .or(owner_model.value.type_definition_index)
    } else {
        owner_model.value.type_definition_index
    }?;
    let declaring = adapters.type_definition(declaring_index)?;
    let field_index = if slot.data_index >= 0 && slot.data_index < declaring.value.fields.count {
        declaring.value.fields.start + slot.data_index
    } else {
        slot.data_index
    };
    let field_fact = adapters.field_definition(field_index)?;
    if field_fact.value.declaring_type_index != declaring_index {
        return None;
    }
    let mut owner_key = adapters.type_key_for(declaring_index)?;
    if owner_model.value.kind == 0x15
        && let Some(scope) = context
    {
        let inflated = adapters.resolve_type(
            slot.constrained_type,
            &khymics_core::evidence::EvidenceSet::empty(),
            0,
        );
        let scope_args: Vec<TypeKey> = scope
            .declaring_type
            .generic_arguments
            .iter()
            .cloned()
            .collect();
        if !scope_args.is_empty() {
            let substituted = super::fact_db_semantic_adapters::substitute_type_parameters(
                &inflated,
                &scope_args,
            );
            if let Some(k) = managed_type_of(&substituted) {
                owner_key = k;
            }
        }
    }
    let mut key =
        khymics_core::model::FieldKey::new(owner_key.clone(), field_fact.value.name.clone());
    if let Some(token) = field_fact.value.token {
        key = key.with_token(token);
    }
    Some(MetadataUsageBinding::new(
        MetadataUsageKind::Field,
        format!("{}.{}", owner_key.full_name(), field_fact.value.name),
        None,
        None,
        Some(key),
        SemanticConstantValue::Int64(field_fact.value.offset.unwrap_or(0) as i64),
    ))
}
