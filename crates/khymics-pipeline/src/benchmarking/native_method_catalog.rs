//! Port of `Khymics.Decompiler/Benchmarking/NativeMethodCatalog.cs`
//! (194 lines).
//!
//! 脱离第三方 `script.json` 独立发现托管方法与值类型 adjustor thunk：
//! 直接从 `global-metadata.dat` + `CodeRegistration.codeGenModules` 的
//! `methodPointers[(token & 0x00FFFFFF) - 1]` 与 `adjustorThunks`
//! （`Il2CppTokenAdjustorThunkPair`）合成完整的 `ScriptMethodRecord` 清单，
//! 同时天然免疫链接器 ICF 同址折叠。
//!
//! NOTE(port): sibling faces at their canonical, already-ported paths —
//! `ElfImage` (`khymics_frontend::binary::elf_image`, `pointer_size()`,
//! `try_read_uint32`, `read_relocated_pointer` returning
//! `Result<_, BinaryImageError>`; the C# `catch (InvalidDataException)`
//! becomes "any `Err` skips the slot", which is exact because
//! `read_relocated_pointer` only fails with the invalid-data error),
//! `GlobalMetadata` / `FactDb` / `CodeGenModule` / `MethodDefinition` /
//! `TypeDefinition` (`khymics_frontend::metadata::*`, `FactDb` accessors
//! `methods()`/`types()`/`code_gen_modules()`/`metadata_registration()`
//! yielding `ProvenFact`s whose `.value` is the C# fact value),
//! `metadata_member_reader::try_read -> Option<MetadataMemberModel>`
//! (C# `MetadataMemberReader.TryRead(metadata, out var members, out _)`),
//! `MetadataTypeNaming::new(model, graph)` + `definition_name(index,
//! with_namespace, with_generics)`, and
//! `Il2CppTypeGraph::new(image, types_table, type_definitions)`.
//! `ScriptMethodRecord` is the canonical sibling home
//! `crate::benchmarking::script_method_catalog::ScriptMethodRecord` — assumed shape
//! documented in `script_branch_thunks.rs`; construction here uses
//! `new(address, name, signature, token, image_name)` plus the
//! `method_definition_index` field, exactly the C# object-initializer.
//! C# `checked(...)` address arithmetic that would overflow throws
//! `OverflowException` there; here the slot is skipped instead (real module
//! tables never approach `u64` overflow, so this is unreachable in practice).

use std::collections::HashMap;

use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::fact_models::{CodeGenModule, MethodDefinition, TypeDefinition};
use khymics_frontend::metadata::global_metadata::GlobalMetadata;
use khymics_frontend::metadata::il2cpp_type_graph::Il2CppTypeGraph;
use khymics_frontend::metadata::metadata_member_reader;
use khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming;

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

/// C# `NativeDiscoveryResult(ImmutableArray<ScriptMethodRecord> Methods,
/// IReadOnlyDictionary<ulong, ScriptMethodRecord> AdjustorThunks)`.
#[derive(Clone, Debug)]
pub struct NativeDiscoveryResult {
    pub methods: Vec<ScriptMethodRecord>,
    pub adjustor_thunks: HashMap<u64, ScriptMethodRecord>,
}

impl NativeDiscoveryResult {
    pub fn new(
        methods: Vec<ScriptMethodRecord>,
        adjustor_thunks: HashMap<u64, ScriptMethodRecord>,
    ) -> Self {
        Self {
            methods,
            adjustor_thunks,
        }
    }
}

/// C# `public static class NativeMethodCatalog`.
pub struct NativeMethodCatalog;

impl NativeMethodCatalog {
    /// C# `Synthesize(ElfImage image, GlobalMetadata metadata, FactDb facts)`.
    pub fn synthesize(
        image: &ElfImage,
        metadata: &GlobalMetadata,
        facts: &FactDb,
    ) -> NativeDiscoveryResult {
        let members = metadata_member_reader::try_read(metadata);
        let graph = match &members {
            Some(model) => facts
                .metadata_registration()
                .and_then(|registration| registration.value.types)
                .and_then(|types| {
                    if types.count > 0 {
                        Some(Il2CppTypeGraph::new(image, types, model.types.len() as i32))
                    } else {
                        None
                    }
                }),
            None => None,
        };
        let naming = members
            .as_ref()
            .map(|model| MetadataTypeNaming::new(model, graph.as_ref()));

        let mut methods_by_assembly_and_token: HashMap<
            (String, u32),
            (MethodDefinition, TypeDefinition),
        > = HashMap::new();
        for method_fact in facts.methods().values() {
            let method = &method_fact.value;
            let Some(token) = method.token else {
                continue;
            };
            if (token >> 24) != 0x06 {
                continue;
            }
            let Some(owner_fact) = facts.types().get(&method.declaring_type_index) else {
                continue;
            };
            methods_by_assembly_and_token
                .entry((owner_fact.value.assembly_name.clone(), token))
                .or_insert_with(|| (method.clone(), owner_fact.value.clone()));
        }

        let mut synthesized: Vec<ScriptMethodRecord> = Vec::new();
        let mut adjustor_thunks: HashMap<u64, ScriptMethodRecord> = HashMap::new();
        let mut by_assembly_and_token_record: HashMap<(String, u32), ScriptMethodRecord> =
            HashMap::new();

        let mut modules: Vec<&CodeGenModule> = facts
            .code_gen_modules()
            .values()
            .map(|fact| &fact.value)
            .collect();
        modules.sort_by(|a, b| a.name.cmp(&b.name));
        for module in modules {
            if module.method_pointers.count == 0 || module.method_pointers.count > i32::MAX as u64 {
                continue;
            }
            let count = module.method_pointers.count as i32;
            for slot in 0..count {
                let token = 0x0600_0000u32 | ((slot + 1) as u32);
                let Some(entry) = methods_by_assembly_and_token.get(&(module.name.clone(), token))
                else {
                    continue;
                };
                let Some(slot_offset) = (slot as u64).checked_mul(image.pointer_size() as u64)
                else {
                    continue;
                };
                let Some(slot_address) = module.method_pointers.address.checked_add(slot_offset)
                else {
                    continue;
                };
                let raw_address = match image.read_relocated_pointer(slot_address) {
                    Ok(address) => address,
                    Err(_) => continue,
                };
                if raw_address == 0 {
                    continue;
                }
                let thumb = raw_address & 1 != 0;
                let address = image.normalize_code_address(raw_address);

                let owner_name = match &naming {
                    Some(naming) => naming.definition_name(entry.1.index, true, false),
                    None => {
                        if entry.1.namespace.is_empty() {
                            entry.1.name.clone()
                        } else {
                            format!("{}.{}", entry.1.namespace, entry.1.name)
                        }
                    }
                };
                let mut record = ScriptMethodRecord::new(
                    address,
                    format!("{owner_name}$${}", entry.0.name),
                    String::new(),
                    Some(token),
                    module.name.clone(),
                );
                record.thumb = thumb;
                record.method_definition_index = Some(entry.0.index);
                by_assembly_and_token_record.insert((module.name.clone(), token), record.clone());
                synthesized.push(record);
            }

            Self::read_module_adjustor_thunks(
                image,
                module,
                &by_assembly_and_token_record,
                &mut adjustor_thunks,
            );
        }

        synthesized.sort_by(|a, b| {
            a.address
                .cmp(&b.address)
                .then_with(|| a.image_name.cmp(&b.image_name))
                .then_with(|| a.name.cmp(&b.name))
                .then_with(|| a.token.cmp(&b.token))
        });
        NativeDiscoveryResult::new(synthesized, adjustor_thunks)
    }

    /// 从所有已绑定的 `CodeGenModule.AdjustorThunks` 读取值类型拆箱 adjustor thunk 地址，
    /// 映射到其对应的托管方法记录（供调用目标解析器直接识别）。
    ///
    /// C# `ReadAdjustorThunks(ElfImage image, FactDb facts,
    /// IEnumerable<ScriptMethodRecord> knownMethods)`.
    pub fn read_adjustor_thunks(
        image: &ElfImage,
        facts: &FactDb,
        known_methods: &[ScriptMethodRecord],
    ) -> HashMap<u64, ScriptMethodRecord> {
        let mut by_assembly_and_token: HashMap<(String, u32), ScriptMethodRecord> = HashMap::new();
        for record in known_methods {
            if let Some(token) = record.token {
                if token != 0 && !record.image_name.is_empty() {
                    by_assembly_and_token
                        .entry((record.image_name.clone(), token))
                        .or_insert_with(|| record.clone());
                }
            }
        }

        let mut result: HashMap<u64, ScriptMethodRecord> = HashMap::new();
        for module_fact in facts.code_gen_modules().values() {
            Self::read_module_adjustor_thunks(
                image,
                &module_fact.value,
                &by_assembly_and_token,
                &mut result,
            );
        }
        result
    }

    /// C# `ReadModuleAdjustorThunks(ElfImage image, CodeGenModule module,
    /// Dictionary<(string, uint), ScriptMethodRecord> byAssemblyAndToken,
    /// Dictionary<ulong, ScriptMethodRecord> thunks)`.
    fn read_module_adjustor_thunks(
        image: &ElfImage,
        module: &CodeGenModule,
        by_assembly_and_token: &HashMap<(String, u32), ScriptMethodRecord>,
        thunks: &mut HashMap<u64, ScriptMethodRecord>,
    ) {
        let Some(table) = module.adjustor_thunks else {
            return;
        };
        if table.count == 0 || table.count > i32::MAX as u64 {
            return;
        }

        // Il2CppTokenAdjustorThunkPair = { uint32_t token; Il2CppMethodPointer adjustorThunk; }
        // 64 位对齐：token@0, ptr@8, stride=16；32 位：token@0, ptr@4, stride=8。
        let pointer_offset = image.pointer_size() as u64;
        let stride = pointer_offset * 2;
        let count = table.count as i32;
        for i in 0..count {
            let Some(entry_offset) = (i as u64).checked_mul(stride) else {
                continue;
            };
            let Some(entry_address) = table.address.checked_add(entry_offset) else {
                continue;
            };
            let Some(token) = image.try_read_uint32(entry_address) else {
                continue;
            };
            if token == 0 {
                continue;
            }

            let Some(thunk_slot) = entry_address.checked_add(pointer_offset) else {
                continue;
            };
            let thunk_address = match image.read_relocated_pointer(thunk_slot) {
                Ok(address) => image.normalize_code_address(address),
                Err(_) => continue,
            };

            if thunk_address != 0 {
                if let Some(target_record) =
                    by_assembly_and_token.get(&(module.name.clone(), token))
                {
                    if target_record.address != thunk_address {
                        thunks
                            .entry(thunk_address)
                            .or_insert_with(|| target_record.clone());
                    }
                }
            }
        }
    }
}
