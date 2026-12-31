//! Port of `Khymics.Decompiler/Metadata/RegistrationDiscovery.cs` (731 lines).
//!
//! 在没有可信 registration 基址时按重定位逐条试探：先按
//! 「指向 *.dll / __Generated 的 reloc → CodeGenModule → 指针表 → CR」
//! 反查，再按 `codeGenModules` count/pointer 对版本无关地验证，最后全量
//! 枚举基址打分；metadata 侧先只读 `fieldOffsetsCount` 筛掉几乎全部候选。
//! C# 的 `catch (InvalidDataException | OverflowException |
//! ArgumentOutOfRangeException)` 在候选循环里落为跳过该候选。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};

use crate::binary::elf_image::ElfImage;
use crate::binary::error::BinaryImageError;
use crate::metadata::fact_models::{CodeRegistration, MetadataRegistration, RegistrationTable};
use crate::metadata::registration_reader::RegistrationReader;
use crate::profiles::compiled_layout_lookup::CompiledLayoutLookup;
use crate::profiles::source_profile_models::{ClangTypeLayout, SourceProfileBundle};

/// `RegistrationDiscoveryResult`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegistrationDiscoveryResult {
    pub code: ProvenFact<CodeRegistration>,
    pub metadata: ProvenFact<MetadataRegistration>,
}

impl RegistrationDiscoveryResult {
    pub fn new(
        code: ProvenFact<CodeRegistration>,
        metadata: ProvenFact<MetadataRegistration>,
    ) -> Self {
        Self { code, metadata }
    }
}

/// C# `public static class RegistrationDiscovery`。
pub struct RegistrationDiscovery;

impl RegistrationDiscovery {
    /// C# `Discover(image, profile, typeDefinitionCount, profileConfidence = Fact)`。
    pub fn discover(
        image: &ElfImage,
        profile: &SourceProfileBundle,
        type_definition_count: i32,
    ) -> Result<RegistrationDiscoveryResult, BinaryImageError> {
        Self::discover_with_confidence(
            image,
            profile,
            type_definition_count,
            EvidenceConfidence::Fact,
        )
    }

    pub fn discover_with_confidence(
        image: &ElfImage,
        profile: &SourceProfileBundle,
        type_definition_count: i32,
        profile_confidence: EvidenceConfidence,
    ) -> Result<RegistrationDiscoveryResult, BinaryImageError> {
        if type_definition_count <= 0 {
            return Err(BinaryImageError::argument_out_of_range(
                "Argument must be greater than zero. (Parameter 'typeDefinitionCount')",
            ));
        }
        let reader = RegistrationReader::new(image, profile, profile_confidence);
        let code = discover_code(image, profile, &reader)?;
        let metadata = discover_metadata(image, profile, &reader, type_definition_count)?;
        let code_address = code.value.address;
        let metadata_address = metadata.value.address;
        Ok(RegistrationDiscoveryResult::new(
            with_discovery_evidence(
                code,
                "registration.discovery.code",
                code_address,
                "唯一最高分候选且前 40 个 CodeGenModule 全部通过名称/表边界验证",
            ),
            with_discovery_evidence(
                metadata,
                "registration.discovery.metadata",
                metadata_address,
                "fieldOffsets/typeDefinitionSizes 计数等于 metadata typeDefinitions，且抽样指针至少 85% 可读",
            ),
        ))
    }

    // C# `internal static bool IsCodeGenModuleName(string? name)`。
    pub fn is_code_gen_module_name(name: &str) -> bool {
        !name.is_empty() && (name.ends_with(".dll") || name == "__Generated")
    }
}

fn checked_add(left: u64, right: u64) -> Result<u64, BinaryImageError> {
    left.checked_add(right).ok_or(BinaryImageError::Overflow)
}

fn checked_slot(base: u64, index: u64, stride: u64) -> Result<u64, BinaryImageError> {
    checked_add(
        base,
        index
            .checked_mul(stride)
            .ok_or(BinaryImageError::Overflow)?,
    )
}

fn is_catchable(error: &BinaryImageError) -> bool {
    matches!(
        error,
        BinaryImageError::InvalidData(_)
            | BinaryImageError::Overflow
            | BinaryImageError::ArgumentOutOfRange(_)
    )
}

fn required_layout<'a>(
    profile: &'a SourceProfileBundle,
    name: &str,
) -> Result<&'a ClangTypeLayout, BinaryImageError> {
    CompiledLayoutLookup::required(Some(&profile.compiled_layouts), name)
        .map_err(|error| BinaryImageError::invalid_data(error.to_string()))
}

fn try_offset(layout: &ClangTypeLayout, field: &str) -> Option<u64> {
    CompiledLayoutLookup::try_offset(Some(layout), field)
}

fn pointer_size(image: &ElfImage) -> Result<u64, BinaryImageError> {
    u64::try_from(image.pointer_size()).map_err(|_| BinaryImageError::Overflow)
}

fn score_code_gen_modules(
    image: &ElfImage,
    reader: &RegistrationReader<'_>,
    code: &CodeRegistration,
) -> Result<Option<i32>, BinaryImageError> {
    let Some(modules) = code.code_gen_modules.filter(|table| table.count >= 1) else {
        return Ok(None);
    };
    if modules.count > i32::MAX as u64 {
        return Ok(None);
    }

    let probe = modules.count.min(40);
    let stride = pointer_size(image)?;
    let mut valid: i32 = 0;
    for index in 0..probe {
        let module_address =
            image.read_relocated_pointer(checked_slot(modules.address, index, stride)?)?;
        let module = reader.read_code_gen_module(module_address)?;
        if RegistrationDiscovery::is_code_gen_module_name(&module.value.name)
            && module.value.method_pointers.count <= 10_000_000
        {
            valid += 1;
        }
    }

    Ok(if valid as u64 == probe {
        Some(valid)
    } else {
        None
    })
}

fn discover_code(
    image: &ElfImage,
    profile: &SourceProfileBundle,
    reader: &RegistrationReader<'_>,
) -> Result<ProvenFact<CodeRegistration>, BinaryImageError> {
    let layout = required_layout(profile, "Il2CppCodeRegistration")?;
    let (Some(pointer_offset), Some(_count_offset)) = (
        try_offset(layout, "codeGenModules"),
        try_offset(layout, "codeGenModulesCount"),
    ) else {
        return Err(BinaryImageError::invalid_data(
            "source profile 缺少 codeGenModules count/pointer 布局。",
        ));
    };

    // 先按「指向 *.dll / __Generated 的 reloc → CodeGenModule → 指针表 → CR」找。
    // 把每条 reloc 都当 CR 基址扫，27 万候选会大量同分，UniqueBest 直接失败。
    if let Some(named) = try_discover_code_by_module_names(image, profile, reader, pointer_offset)?
    {
        return Ok(named);
    }

    if let Some(field) = discover_code_gen_modules_field(image, profile, reader)? {
        return Ok(field);
    }

    let mut candidates: Vec<(ProvenFact<CodeRegistration>, i32)> = Vec::new();
    for relocation in &image.relocations {
        if relocation.offset < pointer_offset {
            continue;
        }

        let address = relocation.offset - pointer_offset;
        match reader.read_code_registration(address) {
            Ok(fact) => match score_code_gen_modules(image, reader, &fact.value) {
                Ok(Some(score)) => candidates.push((fact, score)),
                Ok(None) => {}
                Err(error) if is_catchable(&error) => {}
                Err(error) => return Err(error),
            },
            Err(error) if is_catchable(&error) => {}
            Err(error) => return Err(error),
        }
    }

    unique_best(candidates, "Il2CppCodeRegistration", |value| value.address)
}

fn try_discover_code_by_module_names(
    image: &ElfImage,
    profile: &SourceProfileBundle,
    reader: &RegistrationReader<'_>,
    code_gen_modules_offset: u64,
) -> Result<Option<ProvenFact<CodeRegistration>>, BinaryImageError> {
    let module_layout = required_layout(profile, "Il2CppCodeGenModule")?;
    let name_offset = try_offset(module_layout, "moduleName").unwrap_or(0);

    // 每条重定位的目标只解一次（隐式 addend 要读指针）；同时按目标建「重定位偏移表」，
    // 后面按候选表反查时直接取，避免 tables × relocations 的 O(n²) 扫描。
    let mut targets: Vec<(u64, u64)> = Vec::with_capacity(image.relocations.len());
    let mut slots_by_target: HashMap<u64, Vec<u64>> = HashMap::new();
    for relocation in &image.relocations {
        let offset = relocation.offset;
        let Some(target) = image.try_get_relocation_target_of(relocation) else {
            continue;
        };
        targets.push((offset, target));
        if offset >= code_gen_modules_offset {
            slots_by_target.entry(target).or_default().push(offset);
        }
    }

    let mut modules: HashMap<u64, String> = HashMap::new();
    for &(relocation_offset, target) in &targets {
        if relocation_offset < name_offset {
            continue;
        }
        if target == 0
            || !is_readable_data_address(image, target)
            || !looks_like_identifier_pointer(image, target)
        {
            continue;
        }
        let Some(name) = image.try_read_cstring(target, 160) else {
            continue;
        };
        if !RegistrationDiscovery::is_code_gen_module_name(&name) {
            continue;
        }

        let address = relocation_offset - name_offset;
        match reader.read_code_gen_module(address) {
            Ok(module) => {
                if module.value.name == name && module.value.method_pointers.count <= 10_000_000 {
                    modules.insert(address, name);
                }
            }
            Err(error) if is_catchable(&error) => {
                // Il2CppImage.name 也指向 *.dll；当 CodeGenModule 读失败即可排除。
            }
            Err(error) => return Err(error),
        }
    }

    if modules.is_empty() {
        return Ok(None);
    }

    let mut slots: Vec<u64> = Vec::new();
    for &(relocation_offset, target) in &targets {
        if modules.contains_key(&target) {
            slots.push(relocation_offset);
        }
    }

    slots.sort_unstable();
    let stride = pointer_size(image)?;
    let mut tables: Vec<(u64, i32)> = Vec::new();
    let mut start = 0usize;
    while start < slots.len() {
        let mut end = start + 1;
        while end < slots.len() && slots[end] == slots[end - 1].wrapping_add(stride) {
            end += 1;
        }
        let count = (end - start) as i32;
        if count >= 1 {
            tables.push((slots[start], count));
        }
        start = end;
    }

    let mut matches: Vec<ProvenFact<CodeRegistration>> = Vec::new();
    for (table_address, table_count) in &tables {
        let Some(offsets) = slots_by_target.get(table_address) else {
            continue;
        };
        for &relocation_offset in offsets {
            match reader.read_code_registration(relocation_offset - code_gen_modules_offset) {
                Ok(fact) => {
                    let found_matches = fact.value.code_gen_modules.is_some_and(|found| {
                        found.address == *table_address
                            && found.count == u64::try_from(*table_count).unwrap_or(u64::MAX)
                    });
                    if found_matches {
                        match score_code_gen_modules(image, reader, &fact.value) {
                            Ok(Some(_)) => matches.push(fact),
                            Ok(None) => {}
                            Err(error) if is_catchable(&error) => {}
                            Err(error) => return Err(error),
                        }
                    }
                }
                Err(error) if is_catchable(&error) => {
                    // Candidate rejected.
                }
                Err(error) => return Err(error),
            }
        }
    }

    let mut seen: HashSet<u64> = HashSet::new();
    let mut unique: Vec<ProvenFact<CodeRegistration>> = Vec::new();
    for fact in matches {
        if seen.insert(fact.value.address) {
            unique.push(fact);
        }
    }
    Ok(if unique.len() == 1 {
        unique.into_iter().next()
    } else {
        None
    })
}

fn is_readable_data_address(image: &ElfImage, address: u64) -> bool {
    image
        .load_segments
        .iter()
        .find(|item| item.contains_memory_address(address))
        .is_some_and(|segment| segment.is_readable() && !segment.is_executable())
}

fn looks_like_identifier_pointer(image: &ElfImage, address: u64) -> bool {
    let Some(word) = image.try_read_uint32(address) else {
        return false;
    };
    let first = word as u8;
    first.is_ascii_uppercase() || first.is_ascii_lowercase() || first == b'_'
}

fn discover_code_gen_modules_field(
    image: &ElfImage,
    profile: &SourceProfileBundle,
    reader: &RegistrationReader<'_>,
) -> Result<Option<ProvenFact<CodeRegistration>>, BinaryImageError> {
    let mut candidates: Vec<(u64, RegistrationTable, i32)> = Vec::new();
    let pointer_width = pointer_size(image)?;
    let stride = pointer_width;
    for relocation in &image.relocations {
        if relocation.offset < pointer_width {
            continue;
        }
        let Some(count) = image.try_read_uint32(relocation.offset - pointer_width) else {
            continue;
        };
        if !(1..=100_000).contains(&count) {
            continue;
        }
        let Some(table_address) = image.try_get_relocation_target_of(relocation) else {
            continue;
        };

        let probe_result: Result<i32, BinaryImageError> = (|| {
            let probe = (count as i64).min(40);
            let mut valid: i32 = 0;
            for index in 0..probe {
                let module_address = image.read_relocated_pointer(checked_slot(
                    table_address,
                    index as u64,
                    stride,
                )?)?;
                let module = reader.read_code_gen_module(module_address)?;
                if RegistrationDiscovery::is_code_gen_module_name(&module.value.name) {
                    valid += 1;
                }
            }
            Ok(valid)
        })();
        match probe_result {
            Ok(valid) => {
                let probe = (count as i64).min(40);
                if valid as i64 == probe {
                    candidates.push((
                        relocation.offset,
                        RegistrationTable::new(u64::from(count), table_address),
                        valid,
                    ));
                }
            }
            Err(error) if is_catchable(&error) => {
                // Candidate rejected.
            }
            Err(error) => return Err(error),
        }
    }

    candidates.sort_by(|left, right| right.2.cmp(&left.2).then_with(|| left.0.cmp(&right.0)));
    if candidates.is_empty() || (candidates.len() > 1 && candidates[0].2 == candidates[1].2) {
        return Ok(None);
    }

    let selected = candidates.into_iter().next().expect("checked above");
    let (field_address, selected_table) = (selected.0, selected.1);
    let field_base = field_address - pointer_width;
    let layout = required_layout(profile, "Il2CppCodeRegistration")?;
    if let Some(profile_pointer_offset) = try_offset(layout, "codeGenModules")
        && field_address >= profile_pointer_offset
    {
        match reader.read_code_registration(field_address - profile_pointer_offset) {
            Ok(native_fact) => {
                let native_matches = native_fact.value.code_gen_modules.is_some_and(|found| {
                    found.address == selected_table.address && found.count == selected_table.count
                });
                let generic_ok = native_fact
                    .value
                    .generic_method_pointers
                    .filter(|table| table.count > 0)
                    .is_some_and(|table| {
                        has_executable_table_entries(image, table.address, table.count, false)
                    });
                let invoker_ok = native_fact
                    .value
                    .invoker_pointers
                    .filter(|table| table.count > 0)
                    .is_some_and(|table| {
                        has_executable_table_entries(image, table.address, table.count, false)
                    });
                if native_matches && generic_ok && invoker_ok {
                    return Ok(Some(native_fact));
                }
            }
            Err(error) if is_catchable(&error) => {
                // 当前 profile 的 Il2CppCodeRegistration 偏移与目标不匹配，尝试跨版本布局回溯恢复。
            }
            Err(error) => return Err(error),
        }
    }

    if let Some(recovered) = try_recover_full_code_registration(image, field_base, selected_table) {
        let mut reference = EvidenceRef::new(
            EvidenceSourceKind::Registration,
            EvidenceConfidence::Fact,
            "registration.discovery.codegen-modules-recovered",
            "由已验证的 codeGenModules 回溯恢复完整 Il2CppCodeRegistration（含 genericMethodPointers / invokerPointers）",
        );
        reference.address_start = Some(recovered.address);
        reference.address_end = Some(checked_add(field_address, pointer_width)?);
        reference.unity_profile = Some(Arc::from(profile.content_hash.as_str()));
        let evidence = EvidenceSet::new([reference]);
        return Ok(Some(ProvenFact::new(
            recovered,
            EvidenceConfidence::Fact,
            evidence,
        )));
    }

    let mut reference = EvidenceRef::new(
        EvidenceSourceKind::Registration,
        EvidenceConfidence::Fact,
        "registration.discovery.codegen-modules",
        "版本无关地验证 count/pointer 对及前 40 个 CodeGenModule",
    );
    reference.address_start = Some(field_base);
    reference.address_end = Some(checked_add(field_address, pointer_width)?);
    reference.unity_profile = Some(Arc::from(profile.content_hash.as_str()));
    let evidence = EvidenceSet::new([reference]);
    Ok(Some(ProvenFact::new(
        CodeRegistration::new(field_base, None, None, None, Some(selected_table)),
        EvidenceConfidence::Fact,
        evidence,
    )))
}

/// <summary>
/// 当所选 profile 的 <c>Il2CppCodeRegistration.codeGenModules</c> 偏移与目标二进制不一致时
/// （例如同为 md29 的 2021.3 [+0x68/+0x70] 与 2022.1+ [+0x78/+0x80]），从已锚定的
/// <c>codeGenModulesCount</c> 回溯验证 Unity 2020–6000 四种标准头布局，恢复
/// <c>reversePInvokeWrappers</c>、<c>genericMethodPointers</c>、<c>genericAdjustorThunks</c>、<c>invokerPointers</c>。
/// </summary>
fn try_recover_full_code_registration(
    image: &ElfImage,
    code_gen_modules_count_address: u64,
    code_gen_modules: RegistrationTable,
) -> Option<CodeRegistration> {
    if image.pointer_size() != 8 {
        return None;
    }

    // Unity 2020–6000 全部四种 arm64 Il2CppCodeRegistration 布局的 (codeGenModulesCount 偏移, 是否含 genericAdjustorThunks)
    let layouts: [(u64, bool); 4] = [
        (0x78, true),  // 2022.1+ – 6000.6
        (0x68, true),  // 2020.3 – 2021.3 / 2022.1 early
        (0x60, false), // 2020.2
        (0x70, false), // 2020.1
    ];

    let mut found: Option<CodeRegistration> = None;
    for (count_offset, has_adjustor_thunks) in layouts {
        if code_gen_modules_count_address < count_offset {
            continue;
        }

        let base_addr = code_gen_modules_count_address - count_offset;
        let Some(reverse_p_invoke) =
            try_read_validated_table(image, base_addr, 0x00, 0x08, 100_000, true, true)
        else {
            continue;
        };
        let Some(generic_methods) =
            try_read_validated_table(image, base_addr, 0x10, 0x18, 5_000_000, true, false)
        else {
            continue;
        };

        let mut adjustor_thunks: Option<RegistrationTable> = None;
        let (invoker_count_offset, invoker_ptr_offset) = if has_adjustor_thunks {
            let Some(adjustor_address) = base_addr.checked_add(0x20) else {
                continue;
            };
            let Some(adjustor_ptr) = try_read_pointer(image, adjustor_address) else {
                continue;
            };
            if adjustor_ptr != 0
                && (!is_in_load_segment(image, adjustor_ptr)
                    || !has_executable_table_entries(
                        image,
                        adjustor_ptr,
                        generic_methods.count,
                        true,
                    ))
            {
                continue;
            }
            if adjustor_ptr != 0 {
                adjustor_thunks = Some(RegistrationTable::new(generic_methods.count, adjustor_ptr));
            }
            (0x28, 0x30)
        } else {
            (0x20, 0x28)
        };

        let Some(invokers) = try_read_validated_table(
            image,
            base_addr,
            invoker_count_offset,
            invoker_ptr_offset,
            1_000_000,
            true,
            false,
        ) else {
            continue;
        };

        let mut candidate = CodeRegistration::new(
            base_addr,
            Some(reverse_p_invoke),
            Some(generic_methods),
            Some(invokers),
            Some(code_gen_modules),
        );
        candidate.generic_adjustor_thunks = adjustor_thunks;
        if found.is_some() {
            // 多个布局同时通过校验时不猜测。
            return None;
        }
        found = Some(candidate);
    }

    found
}

#[allow(clippy::too_many_arguments)]
fn try_read_validated_table(
    image: &ElfImage,
    base_addr: u64,
    count_offset: u64,
    pointer_offset: u64,
    max_count: u64,
    require_executable_entries: bool,
    allow_empty: bool,
) -> Option<RegistrationTable> {
    let count_addr = base_addr.checked_add(count_offset)?;
    let pointer_addr = base_addr.checked_add(pointer_offset)?;
    let count = image.try_read_uint32(count_addr)?;
    if image.try_get_relocation_target(count_addr).is_some()
        || u64::from(count) > max_count
        || (!allow_empty && count == 0)
    {
        return None;
    }
    let ptr = try_read_pointer(image, pointer_addr)?;

    if count == 0 {
        if ptr != 0 {
            return None;
        }
        return Some(RegistrationTable::new(0, 0));
    }

    if !is_in_load_segment(image, ptr)
        || (require_executable_entries
            && !has_executable_table_entries(image, ptr, u64::from(count), false))
    {
        return None;
    }

    Some(RegistrationTable::new(u64::from(count), ptr))
}

fn try_read_pointer(image: &ElfImage, address: u64) -> Option<u64> {
    image.read_relocated_pointer(address).ok()
}

fn is_in_load_segment(image: &ElfImage, address: u64) -> bool {
    address != 0
        && image
            .load_segments
            .iter()
            .any(|segment| segment.contains_memory_address(address))
}

fn has_executable_table_entries(
    image: &ElfImage,
    table_address: u64,
    count: u64,
    allow_all_zero: bool,
) -> bool {
    let probe = count.min(16);
    let stride = match pointer_size(image) {
        Ok(stride) => stride,
        Err(_) => return false,
    };
    let mut non_zero = 0;
    for index in 0..probe {
        let Some(entry_address) = checked_slot(table_address, index, stride).ok() else {
            return false;
        };
        let Some(entry) = try_read_pointer(image, entry_address) else {
            return false;
        };
        if entry == 0 {
            continue;
        }
        if !image
            .load_segments
            .iter()
            .any(|segment| segment.is_executable() && segment.contains_memory_address(entry))
        {
            return false;
        }
        non_zero += 1;
    }
    allow_all_zero || non_zero > 0
}

fn discover_metadata(
    image: &ElfImage,
    profile: &SourceProfileBundle,
    reader: &RegistrationReader<'_>,
    type_definition_count: i32,
) -> Result<ProvenFact<MetadataRegistration>, BinaryImageError> {
    let layout = required_layout(profile, "Il2CppMetadataRegistration")?;
    let Some(pointer_offset) = try_offset(layout, "fieldOffsets") else {
        return Err(BinaryImageError::invalid_data(
            "source profile 缺少 MetadataRegistration.fieldOffsets 布局。",
        ));
    };

    let mut candidates: Vec<(ProvenFact<MetadataRegistration>, i32)> = Vec::new();
    let stride = pointer_size(image)?;
    for relocation in &image.relocations {
        if relocation.offset < pointer_offset {
            continue;
        }

        let address = relocation.offset - pointer_offset;
        // 先只读 fieldOffsetsCount：计数不等于 typeDefinitions 数的，整读之后一样会被拒。几乎每条重定位都是这种，
        // 整读要对每条读八张表、建一份证据，读不成的还抛异常（g1 七十万条重定位：4 秒、6.7 GB 临时分配）。
        let mut field_count: u64 = 0;
        if !reader.try_read_table_count(
            address,
            "Il2CppMetadataRegistration",
            "fieldOffsetsCount",
            &mut field_count,
        ) || field_count != u64::try_from(type_definition_count).unwrap_or(u64::MAX)
        {
            continue;
        }

        match reader.read_metadata_registration(address) {
            Ok(fact) => {
                let fields = fact.value.field_offsets.filter(|table| table.count > 0);
                let sizes = fact
                    .value
                    .type_definition_sizes
                    .filter(|table| table.count > 0);
                let mut failures: Vec<String> = Vec::new();
                let dummy_code = CodeRegistration::new(address, None, None, None, None);
                let graph_valid =
                    reader.validate_pointer_graph(&dummy_code, &fact.value, &mut failures);
                let (Some(fields), Some(sizes)) = (fields, sizes) else {
                    continue;
                };
                if fields.count != sizes.count
                    || fields.count != u64::try_from(type_definition_count).unwrap_or(u64::MAX)
                    || !graph_valid
                {
                    continue;
                }

                let sampled_result: Result<(u64, u64), BinaryImageError> = (|| {
                    let mut sampled: u64 = 0;
                    let mut valid: u64 = 0;
                    let step = (fields.count / 200).max(1);
                    let mut index: u64 = 0;
                    while index < fields.count && sampled < 200 {
                        let entry = image.read_relocated_pointer(checked_slot(
                            fields.address,
                            index,
                            stride,
                        )?)?;
                        sampled += 1;
                        if entry == 0
                            || image.load_segments.iter().any(|segment| {
                                segment.is_readable() && segment.contains_memory_address(entry)
                            })
                        {
                            valid += 1;
                        }
                        index += step;
                    }
                    Ok((sampled, valid))
                })();
                match sampled_result {
                    Ok((sampled, valid)) => {
                        let min_samples =
                            20u64.min(u64::try_from(type_definition_count).unwrap_or(0));
                        if sampled >= min_samples && valid * 100 >= sampled * 85 {
                            candidates.push((fact, valid as i32));
                        }
                    }
                    Err(error) if is_catchable(&error) => {}
                    Err(error) => return Err(error),
                }
            }
            Err(error) if is_catchable(&error) => {
                // See code registration discovery above.
            }
            Err(error) => return Err(error),
        }
    }

    unique_best(candidates, "Il2CppMetadataRegistration", |value| {
        value.address
    })
}

fn unique_best<T>(
    candidates: Vec<(ProvenFact<T>, i32)>,
    name: &str,
    address_of: impl Fn(&T) -> u64,
) -> Result<ProvenFact<T>, BinaryImageError> {
    let mut ranked = candidates;
    ranked.sort_by(|left, right| {
        right
            .1
            .cmp(&left.1)
            .then_with(|| address_of(&left.0.value).cmp(&address_of(&right.0.value)))
    });
    if ranked.is_empty() || (ranked.len() > 1 && ranked[0].1 == ranked[1].1) {
        return Err(BinaryImageError::invalid_data(if ranked.is_empty() {
            format!("未发现通过全部不变量的 {name}。")
        } else {
            format!("{name} 最高分候选不唯一。")
        }));
    }

    Ok(ranked.into_iter().next().expect("checked above").0)
}

fn with_discovery_evidence<T>(
    mut fact: ProvenFact<T>,
    rule: &str,
    address: u64,
    detail: &str,
) -> ProvenFact<T> {
    let mut reference = EvidenceRef::new(
        EvidenceSourceKind::Derived,
        EvidenceConfidence::Fact,
        rule,
        detail,
    );
    reference.address_start = Some(address);
    reference.address_end = Some(address);
    fact.evidence = fact.evidence.add(reference);
    fact
}
