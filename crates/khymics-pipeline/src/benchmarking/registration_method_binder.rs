//! Port of `Khymics.Decompiler/Benchmarking/RegistrationMethodBinder.cs` (529 lines).
//!
//! NOTE(port) — `RegistrationReader` seam: the canonical frontend port has not
//! landed yet. Assumed canonical signature (lead wires the session call site
//! as `&|address| reader.read_code_gen_module(address)`):
//! `khymics_frontend::metadata::registration_reader::RegistrationReader::read_code_gen_module(&self, address: u64) -> Result<ProvenFact<CodeGenModule>, BinaryImageError>`.
//! `Bind` / `BindFromMetadata` therefore take the seam as
//! `read_code_gen_module: &dyn Fn(u64) -> Result<ProvenFact<CodeGenModule>, BinaryImageError>`.
//!
//! NOTE(port) — `InstanceFieldLayoutBinder::IsSystemValueTypeOrEnum` seam: the
//! canonical frontend port has not landed yet. Assumed canonical signature:
//! `khymics_frontend::metadata::instance_field_layout_binder::InstanceFieldLayoutBinder::is_system_value_type_or_enum(facts: &FactDb, ty: &TypeDefinition) -> bool`.
//! The 10-line predicate is inlined privately below (marked) until that port lands.
//!
//! NOTE(port): C# is a `static class`; `NativeDecompilerSession` passes
//! `(image, reader, code, facts, …)` explicitly per call and keeps no binder
//! state, so these model as associated functions on a unit struct. C#
//! `TryBind` wrappers catch `InvalidDataException` / `OverflowException` /
//! `ArgumentOutOfRangeException` at the session level; `bind_field_offsets` /
//! `bind_type_definition_sizes` therefore return
//! `Result<i32, BinaryImageError>` (the error text is
//! `BinaryImageError`'s `Display`, matching `.NET` exception messages).

use std::collections::HashMap;

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::error::BinaryImageError;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::fact_models::{
    CodeGenModule, CodeRegistration, MetadataRegistration, TypeDefinition,
};
use khymics_frontend::metadata::il2cpp_field_offsets::is_bindable_registration_offset;

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

/// C# `public sealed record RegistrationMethodBindingResult(int ModulesRead,
/// int ModulesExactlyMatched, int MethodsBound, ImmutableArray<string>
/// MatchedModuleNames, ImmutableArray<string> Diagnostics)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegistrationMethodBindingResult {
    pub modules_read: i32,
    pub modules_exactly_matched: i32,
    pub methods_bound: i32,
    pub matched_module_names: Vec<String>,
    pub diagnostics: Vec<String>,
}

impl RegistrationMethodBindingResult {
    pub fn new(
        modules_read: i32,
        modules_exactly_matched: i32,
        methods_bound: i32,
        matched_module_names: Vec<String>,
        diagnostics: Vec<String>,
    ) -> Self {
        Self {
            modules_read,
            modules_exactly_matched,
            methods_bound,
            matched_module_names,
            diagnostics,
        }
    }

    /// C# `ContainsModule(string imageName) => MatchedModuleNames.Contains(imageName, StringComparer.Ordinal)`。
    pub fn contains_module(&self, image_name: &str) -> bool {
        self.matched_module_names
            .iter()
            .any(|name| name == image_name)
    }
}

/// C# `public static class RegistrationMethodBinder`。
pub struct RegistrationMethodBinder;

/// 成功读取一个 `CodeGenModule` 的回调缝（见模块头 NOTE(port)）。
pub type ReadCodeGenModule<'a> =
    &'a (dyn Fn(u64) -> Result<ProvenFact<CodeGenModule>, BinaryImageError> + 'a);

impl RegistrationMethodBinder {
    pub fn bind_field_offsets(
        image: &ElfImage,
        registration: &ProvenFact<MetadataRegistration>,
        facts: &mut FactDb,
    ) -> Result<i32, BinaryImageError> {
        let Some(table) = registration
            .value
            .field_offsets
            .filter(|table| table.count > 0)
        else {
            return Ok(0);
        };
        let pointer_size = image.pointer_size() as u64;

        let mut types: Vec<ProvenFact<TypeDefinition>> = facts.types().values().cloned().collect();
        types.sort_by_key(|fact| fact.value.index);

        let mut bound = 0;
        for type_fact in &types {
            let ty = &type_fact.value;
            if ty.fields.count <= 0 || (ty.index as u64) >= table.count {
                continue;
            }

            let slot = checked_slot(table.address, ty.index as u64, pointer_size)?;
            let offsets_address = image.read_relocated_pointer(slot)?;
            if offsets_address == 0
                || !image.load_segments.iter().any(|segment| {
                    segment.is_readable() && segment.contains_memory_address(offsets_address)
                })
            {
                continue;
            }

            let evidence = registration.evidence.add(evidence_ref(
                EvidenceSourceKind::Registration,
                EvidenceConfidence::Fact,
                "registration.field-offset",
                format!("type[{}] 的字段偏移表", ty.index),
                offsets_address,
                offsets_address
                    .checked_add(
                        (ty.fields.count as u64)
                            .checked_mul(4)
                            .ok_or(BinaryImageError::Overflow)?,
                    )
                    .ok_or(BinaryImageError::Overflow)?,
            ));
            for ordinal in 0..ty.fields.count {
                let offset_address = offsets_address
                    .checked_add(
                        (ordinal as u64)
                            .checked_mul(4)
                            .ok_or(BinaryImageError::Overflow)?,
                    )
                    .ok_or(BinaryImageError::Overflow)?;
                let offset = image.read_uint32(offset_address)? as i32;
                // 类实例字段的 0 不是合法位移（Il2CppObject 头占 0..pointer*2-1）。
                // 泛型定义在表里整列写 0，留给 FieldLayout 在实例化时算；这里不能把
                // 占位 0 当成事实，否则 load.unknown(this, 16) 永远对不上 m_Stack。
                // ThreadStatic 在表里是 tlsOff | 0x80000000（负数），不是运行时的
                // FieldInfo.offset == -1。丢掉高位就再也对不上 TLS 块内位移。
                if !is_bindable_registration_offset(offset, is_system_value_type_or_enum(facts, ty))
                {
                    continue;
                }

                let field_index = ty
                    .fields
                    .start
                    .checked_add(ordinal)
                    .ok_or(BinaryImageError::Overflow)?;
                if facts.bind_field_offset(field_index, offset, &evidence) {
                    bound += 1;
                }
            }
        }

        Ok(bound)
    }

    /// 解码 `MetadataRegistration.typeDefinitionsSizes`。libil2cpp
    /// `Il2CppTypeDefinitionSizes.instance_size` 永远是结构体第一个
    /// `uint32`（`FromTypeDefinition` 用它填 `Il2CppClass.instance_size`）。
    /// 值类型的这项含 `Il2CppObject` 头，未装箱大小由调用方减。
    pub fn bind_type_definition_sizes(
        image: &ElfImage,
        registration: &ProvenFact<MetadataRegistration>,
        facts: &mut FactDb,
    ) -> Result<i32, BinaryImageError> {
        let Some(table) = registration
            .value
            .type_definition_sizes
            .filter(|table| table.count > 0)
        else {
            return Ok(0);
        };
        let pointer_size = image.pointer_size() as u64;

        let mut types: Vec<ProvenFact<TypeDefinition>> = facts.types().values().cloned().collect();
        types.sort_by_key(|fact| fact.value.index);

        let mut bound = 0;
        for type_fact in &types {
            let ty = &type_fact.value;
            if (ty.index as u64) >= table.count {
                continue;
            }

            let slot = checked_slot(table.address, ty.index as u64, pointer_size)?;
            let sizes_address = image.read_relocated_pointer(slot)?;
            if sizes_address == 0
                || !image.load_segments.iter().any(|segment| {
                    segment.is_readable() && segment.contains_memory_address(sizes_address)
                })
            {
                continue;
            }

            let instance_size = image.read_uint32(sizes_address)? as i32;
            if instance_size <= 0 {
                continue;
            }

            let evidence = registration.evidence.add(evidence_ref(
                EvidenceSourceKind::Registration,
                EvidenceConfidence::Fact,
                "registration.type-definition-size",
                format!("type[{}] 的 instance_size", ty.index),
                sizes_address,
                sizes_address
                    .checked_add(4)
                    .ok_or(BinaryImageError::Overflow)?,
            ));
            if facts.bind_instance_size(ty.index, instance_size, &evidence) {
                bound += 1;
            }
        }

        Ok(bound)
    }

    /// 脱离 `script.json` 直接按 ECMA-335 MethodDef token RID（`(token & 0x00FFFFFF) - 1`）
    /// 将每个 `CodeGenModule.MethodPointers` 绑定到 `FactDb`。
    /// 对链接器 ICF 折叠到同一地址的不同方法也能逐一精确绑定，互不丢失。
    pub fn bind_from_metadata(
        image: &ElfImage,
        read_code_gen_module: ReadCodeGenModule<'_>,
        code: &ProvenFact<CodeRegistration>,
        facts: &mut FactDb,
    ) -> RegistrationMethodBindingResult {
        let Some(modules) = code.value.code_gen_modules.filter(|table| table.count > 0) else {
            return RegistrationMethodBindingResult::new(0, 0, 0, Vec::new(), Vec::new());
        };
        if modules.count > i32::MAX as u64 {
            return RegistrationMethodBindingResult::new(0, 0, 0, Vec::new(), Vec::new());
        }
        let pointer_size = image.pointer_size() as u64;

        let mut methods_by_assembly_and_rid: HashMap<String, HashMap<i32, i32>> = HashMap::new();
        for method_fact in facts.methods().values() {
            let method = &method_fact.value;
            let Some(token) = method.token else {
                continue;
            };
            if (token >> 24) != 0x06 {
                continue;
            }

            let rid = (token & 0x00FF_FFFF) as i32 - 1;
            if rid < 0 {
                continue;
            }
            let Some(owner_fact) = facts.types().get(&method.declaring_type_index) else {
                continue;
            };
            let owner = &owner_fact.value;

            methods_by_assembly_and_rid
                .entry(owner.assembly_name.clone())
                .or_default()
                .entry(rid)
                .or_insert(method.index);
        }

        let mut modules_read = 0;
        let mut modules_matched = 0;
        let mut methods_bound = 0;
        let mut matched_module_names: Vec<String> = Vec::new();
        let mut diagnostics: Vec<String> = Vec::new();

        for module_index in 0..modules.count as i32 {
            match Self::bind_module_from_metadata(
                image,
                read_code_gen_module,
                code,
                facts,
                &modules,
                pointer_size,
                module_index,
                &methods_by_assembly_and_rid,
                &mut modules_read,
                &mut modules_matched,
                &mut methods_bound,
                &mut matched_module_names,
                &mut diagnostics,
            ) {
                Ok(()) => {}
                Err(error) => {
                    diagnostics.push(format!("CodeGenModule[{module_index}]: {error}"));
                }
            }
        }

        RegistrationMethodBindingResult::new(
            modules_read,
            modules_matched,
            methods_bound,
            matched_module_names,
            diagnostics,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_module_from_metadata(
        image: &ElfImage,
        read_code_gen_module: ReadCodeGenModule<'_>,
        code: &ProvenFact<CodeRegistration>,
        facts: &mut FactDb,
        modules: &khymics_frontend::metadata::fact_models::RegistrationTable,
        pointer_size: u64,
        module_index: i32,
        methods_by_assembly_and_rid: &HashMap<String, HashMap<i32, i32>>,
        modules_read: &mut i32,
        modules_matched: &mut i32,
        methods_bound: &mut i32,
        matched_module_names: &mut Vec<String>,
        diagnostics: &mut Vec<String>,
    ) -> Result<(), BinaryImageError> {
        let slot = checked_slot(modules.address, module_index as u64, pointer_size)?;
        let module_address = image.read_relocated_pointer(slot)?;
        if module_address == 0 {
            diagnostics.push(format!("CodeGenModule[{module_index}]: 表槽为空"));
            return Ok(());
        }

        let module = read_code_gen_module(module_address)?;
        *modules_read += 1;
        if module.value.method_pointers.count == 0
            || module.value.method_pointers.count > i32::MAX as u64
        {
            facts.add_code_gen_module(module);
            return Ok(());
        }

        let module_name = module.value.name.clone();
        let Some(by_rid) = methods_by_assembly_and_rid.get(&module_name) else {
            facts.add_code_gen_module(module);
            diagnostics.push(format!("{module_name}: metadata 中不存在该程序集的方法表"));
            return Ok(());
        };

        // 证据置信度继承已通过目标不变量验收的 CodeRegistration（code.Confidence / code.Evidence），
        // 避免跨 metadata 版本（如 v29 画像读 v31 目标）时因 reader 残留 Candidate 先验而把所有方法和类型降级。
        let module_confidence = if code.can_rewrite() {
            EvidenceConfidence::Fact
        } else {
            module.confidence
        };
        let base_evidence = if code.can_rewrite() {
            code.evidence.clone()
        } else {
            module.evidence.clone()
        };
        let evidence = base_evidence.add(evidence_ref(
            EvidenceSourceKind::Registration,
            module_confidence,
            "registration.method-pointer-rid",
            format!("{module_name} 的 methodPointers 按 ECMA-335 token RID 直接绑定"),
            module.value.method_pointers.address,
            module
                .value
                .method_pointers
                .address
                .checked_add(
                    module
                        .value
                        .method_pointers
                        .count
                        .checked_mul(pointer_size)
                        .ok_or(BinaryImageError::Overflow)?,
                )
                .ok_or(BinaryImageError::Overflow)?,
        ));

        facts.add_code_gen_module(ProvenFact::new(
            module.value.clone(),
            module_confidence,
            evidence.clone(),
        ));

        let mut module_bound = 0;
        let mut non_zero_pointers = 0;
        for slot_index in 0..module.value.method_pointers.count as i32 {
            let slot_address = module
                .value
                .method_pointers
                .address
                .checked_add(
                    (slot_index as u64)
                        .checked_mul(pointer_size)
                        .ok_or(BinaryImageError::Overflow)?,
                )
                .ok_or(BinaryImageError::Overflow)?;
            let address = image.read_relocated_pointer(slot_address)?;
            if address == 0 {
                continue;
            }

            non_zero_pointers += 1;
            if let Some(&method_index) = by_rid.get(&slot_index)
                && facts.bind_method_native_address_by_index(
                    method_index,
                    address,
                    &evidence,
                    Some(&module_name),
                )
            {
                module_bound += 1;
            }
        }

        if module_bound > 0 {
            *methods_bound += module_bound;
            *modules_matched += 1;
            matched_module_names.push(module_name);
        } else if non_zero_pointers > 0 {
            diagnostics.push(format!(
                "{module_name}: {non_zero_pointers} 个非空 methodPointer 未命中任何 MethodDef RID"
            ));
        }

        Ok(())
    }

    pub fn bind(
        image: &ElfImage,
        read_code_gen_module: ReadCodeGenModule<'_>,
        code: &ProvenFact<CodeRegistration>,
        facts: &mut FactDb,
        script_methods: &[ScriptMethodRecord],
    ) -> RegistrationMethodBindingResult {
        let Some(modules) = code.value.code_gen_modules.filter(|table| table.count > 0) else {
            return RegistrationMethodBindingResult::new(0, 0, 0, Vec::new(), Vec::new());
        };
        if modules.count > i32::MAX as u64 {
            return RegistrationMethodBindingResult::new(0, 0, 0, Vec::new(), Vec::new());
        }
        let pointer_size = image.pointer_size() as u64;

        let mut scripts: HashMap<String, Vec<ScriptMethodRecord>> = HashMap::new();
        for method in script_methods.iter().filter(|method| method.address != 0) {
            scripts
                .entry(method.image_name.clone())
                .or_default()
                .push(method.clone());
        }

        let mut modules_read = 0;
        let mut modules_matched = 0;
        let mut methods_bound = 0;
        let mut matched_module_names: Vec<String> = Vec::new();
        let mut diagnostics: Vec<String> = Vec::new();

        for module_index in 0..modules.count as i32 {
            if let Err(error) = Self::bind_module(
                image,
                read_code_gen_module,
                facts,
                &scripts,
                modules.address,
                pointer_size,
                module_index,
                &mut modules_read,
                &mut modules_matched,
                &mut methods_bound,
                &mut matched_module_names,
                &mut diagnostics,
            ) {
                diagnostics.push(format!("CodeGenModule[{module_index}]: {error}"));
            }
        }

        RegistrationMethodBindingResult::new(
            modules_read,
            modules_matched,
            methods_bound,
            matched_module_names,
            diagnostics,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_module(
        image: &ElfImage,
        read_code_gen_module: ReadCodeGenModule<'_>,
        facts: &mut FactDb,
        scripts: &HashMap<String, Vec<ScriptMethodRecord>>,
        modules_address: u64,
        pointer_size: u64,
        module_index: i32,
        modules_read: &mut i32,
        modules_matched: &mut i32,
        methods_bound: &mut i32,
        matched_module_names: &mut Vec<String>,
        diagnostics: &mut Vec<String>,
    ) -> Result<(), BinaryImageError> {
        let slot = checked_slot(modules_address, module_index as u64, pointer_size)?;
        let module_address = image.read_relocated_pointer(slot)?;
        if module_address == 0 {
            diagnostics.push(format!("CodeGenModule[{module_index}]: 表槽为空"));
            return Ok(());
        }

        let module = read_code_gen_module(module_address)?;
        *modules_read += 1;
        // 不要求 methodPointers 条数不少于 script 条数：script.json 会把泛型实例化
        // 也算在该 image 名下，而它们存放在 genericMethodPointers 里，本表天然更短
        // （CoreModule 是 8081 对 24072）。真正的证明是下面那条——每个非空指针都能在
        // 该模块的 script 地址集里找到；script 多出来的项不归因于本表，不影响结论。
        let module_name = module.value.name.clone();
        if !scripts.contains_key(&module_name)
            || module.value.method_pointers.count == 0
            || module.value.method_pointers.count > i32::MAX as u64
        {
            if let Some(known) = scripts.get(&module_name) {
                diagnostics.push(format!(
                    "{module_name}: methodPointers={}, script={}",
                    module.value.method_pointers.count,
                    known.len()
                ));
            } else {
                diagnostics.push(format!("{module_name}: script 中不存在同名模块"));
            }
            facts.add_code_gen_module(module);
            return Ok(());
        }
        let expected = scripts.get(&module_name).expect("checked above");

        let method_pointers_count = module.value.method_pointers.count as i32;
        let mut native_addresses: Vec<u64> = Vec::with_capacity(method_pointers_count as usize);
        for index in 0..method_pointers_count {
            let slot_address = module
                .value
                .method_pointers
                .address
                .checked_add(
                    (index as u64)
                        .checked_mul(pointer_size)
                        .ok_or(BinaryImageError::Overflow)?,
                )
                .ok_or(BinaryImageError::Overflow)?;
            let pointer = image.read_relocated_pointer(slot_address)?;
            native_addresses.push(image.normalize_code_address(pointer));
        }

        let mut addresses: Vec<(i32, u64)> = Vec::with_capacity(native_addresses.len());
        for (slot_index, &address) in native_addresses.iter().enumerate() {
            if address != 0 {
                addresses.push((slot_index as i32, address));
            }
        }

        let mut records_by_address: HashMap<u64, Vec<ScriptMethodRecord>> = HashMap::new();
        for record in expected {
            records_by_address
                .entry(record.address)
                .or_default()
                .push(record.clone());
        }
        let mut matched_records: Vec<Option<ScriptMethodRecord>> = vec![None; addresses.len()];
        let mut unmatched_native = 0;
        for (native_index, &(slot, address)) in addresses.iter().enumerate() {
            let Some(matches) = records_by_address.get(&address) else {
                unmatched_native += 1;
                continue;
            };

            let expected_token = 0x0600_0000u32 | (slot as u32).wrapping_add(1);
            if matches.len() == 1 {
                // 即使该地址在部分 script.json 中仅命中 1 条记录，若其 Token 明确非当前槽位（ICF 折叠了其他方法），亦不得跨方法误绑。
                let token_ok = matches!(matches[0].token, None | Some(0))
                    || matches[0].token == Some(expected_token);
                if token_ok {
                    matched_records[native_index] = Some(matches[0].clone());
                }
            } else {
                // 链接器 ICF 会把多个等价方法折到同一个地址：按 methodPointers 槽位 == (token & 0x00FFFFFF) - 1 精确消歧。
                if let Some(by_rid) = matches
                    .iter()
                    .find(|record| record.token == Some(expected_token))
                {
                    matched_records[native_index] = Some(by_rid.clone());
                }
            }
        }

        let unique_matches = matched_records
            .iter()
            .filter(|record| record.is_some())
            .count();
        if addresses.is_empty() || unique_matches == 0 {
            if addresses.is_empty() {
                diagnostics.push(format!("{module_name}: methodPointers 全为空，无从取证"));
            } else {
                diagnostics.push(format!(
                    "{module_name}: {unmatched_native} 个非空 methodPointer \
                     不在 script 目标模块地址集合中，且没有唯一命中项"
                ));
            }
            facts.add_code_gen_module(module);
            return Ok(());
        }

        if unmatched_native > 0 {
            diagnostics.push(format!(
                "{module_name}: {unmatched_native} 个非空 methodPointer \
                 不在 script 目标模块地址集合中；仍绑定唯一命中项"
            ));
        }

        if unmatched_native == 0 {
            *modules_matched += 1;
        }

        matched_module_names.push(module_name.clone());
        let evidence = EvidenceSet::new([
            evidence_ref(
                EvidenceSourceKind::Registration,
                EvidenceConfidence::Fact,
                "registration.codegen-module.target-layout",
                format!("{module_name} 的名称、计数及表指针均由目标 ELF 验证"),
                module.value.address,
                module
                    .value
                    .address
                    .checked_add(
                        pointer_size
                            .checked_mul(3)
                            .ok_or(BinaryImageError::Overflow)?,
                    )
                    .ok_or(BinaryImageError::Overflow)?,
            ),
            evidence_ref(
                EvidenceSourceKind::Derived,
                EvidenceConfidence::Fact,
                if unmatched_native == 0 {
                    "registration.method-pointer-parity"
                } else {
                    "registration.method-pointer-unique"
                },
                if unmatched_native == 0 {
                    format!(
                        "{module_name} 的 {} 项 methodPointers（{} 项非空）全部属于 \
                         script.json 的目标模块地址集合；ICF 同址项按 token RID 精确消歧，\
                         其余 script 项不归因于该直接表",
                        module.value.method_pointers.count,
                        addresses.len()
                    )
                } else {
                    format!(
                        "{module_name} 的 {unique_matches} 项 methodPointer \
                         在 script.json 地址集中命中（含 token RID 消歧）；\
                         {unmatched_native} 项未命中不绑定"
                    )
                },
                module.value.method_pointers.address,
                module
                    .value
                    .method_pointers
                    .address
                    .checked_add(
                        module
                            .value
                            .method_pointers
                            .count
                            .checked_mul(pointer_size)
                            .ok_or(BinaryImageError::Overflow)?,
                    )
                    .ok_or(BinaryImageError::Overflow)?,
            ),
        ]);
        facts.add_code_gen_module(ProvenFact::new(
            module.value.clone(),
            EvidenceConfidence::Fact,
            evidence.clone(),
        ));
        for (index, matched) in matched_records.iter().enumerate() {
            if let Some(matched) = matched
                && matched.token.is_some()
                && facts.bind_method_native_address(
                    &matched.method(),
                    addresses[index].1,
                    &evidence,
                    Some(&matched.image_name),
                )
            {
                *methods_bound += 1;
            }
        }

        Ok(())
    }
}

/// C# `new EvidenceRef(kind, confidence, ruleId, note, AddressStart:…, AddressEnd:…)`。
fn evidence_ref(
    source_kind: EvidenceSourceKind,
    confidence: EvidenceConfidence,
    rule_id: &str,
    note: String,
    address_start: u64,
    address_end: u64,
) -> EvidenceRef {
    let mut reference = EvidenceRef::new(source_kind, confidence, rule_id, note);
    reference.address_start = Some(address_start);
    reference.address_end = Some(address_end);
    reference
}

/// C# `checked(base + index * pointerSize)`。
fn checked_slot(base: u64, index: u64, pointer_size: u64) -> Result<u64, BinaryImageError> {
    base.checked_add(
        index
            .checked_mul(pointer_size)
            .ok_or(BinaryImageError::Overflow)?,
    )
    .ok_or(BinaryImageError::Overflow)
}

// NOTE(port): canonical `InstanceFieldLayoutBinder.IsSystemValueTypeOrEnum`
// (see module head). Inlined faithfully from
// `Metadata/InstanceFieldLayoutBinder.cs:97-110` until that port lands:
/// `type.IsValueTypeFlag == true` 或父类型是 `System.ValueType` / `System.Enum`。
fn is_system_value_type_or_enum(facts: &FactDb, ty: &TypeDefinition) -> bool {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::instance_field_layout_binder::InstanceFieldLayoutBinder::is_system_value_type_or_enum(facts, ty)
}
