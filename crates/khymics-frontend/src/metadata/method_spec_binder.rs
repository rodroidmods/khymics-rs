//! Port of `Khymics.Decompiler/Metadata/MethodSpecBinder.cs`.
//!
//! 解码 `MetadataRegistration.methodSpecs`。
//!
//! `Il2CppMethodSpec` 是三个 int32（il2cpp 源码 `il2cpp-metadata.h`：
//! `methodDefinitionIndex` / `classIndexIndex` / `methodIndexIndex`），
//! 表存在二进制而不是 global-metadata.dat 里。`GenericMethod` 类的 usage 槽存的是
//! 这张表的下标——不解它，那些槽就只能停在 `methodSpec[N]` 这种占位上。
//!
//! 全表的 `methodDefinitionIndex` 必须都落在已解码 methodDef 的范围内才绑定：
//! 只要有一项越界，就说明这张表的地址或步长认错了，不能只绑一半。

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, ProvenFact};

use super::fact_db::FactDb;
use super::fact_models::{MetadataRegistration, MethodSpec};
use super::global_metadata::GlobalMetadata;
use crate::binary::elf_image::ElfImage;

const ENTRY_SIZE: i32 = 12;

/// `MethodSpecBinder`.
pub struct MethodSpecBinder;

impl MethodSpecBinder {
    /// C# `MethodSpecBinder.Bind`；`metadata` 为 C# 的可选参数。
    pub fn bind(
        image: &ElfImage,
        registration: &ProvenFact<MetadataRegistration>,
        facts: &mut FactDb,
        metadata: Option<&GlobalMetadata>,
    ) -> i32 {
        if facts.methods().is_empty() {
            return 0;
        }

        let table = match registration.value.method_specs {
            Some(table) if table.count > 0 => table,
            _ => {
                return match metadata {
                    Some(metadata) if metadata.version() >= 108 => {
                        bind_from_global_metadata(metadata, registration, facts)
                    }
                    _ => 0,
                };
            }
        };

        if table.count > (i32::MAX as u64) / ENTRY_SIZE as u64 {
            return 0;
        }

        let count = table.count as i32;
        let byte_count = count * ENTRY_SIZE;
        let Ok(bytes) = image.read_bytes(table.address, byte_count) else {
            return 0;
        };
        let bytes = bytes.to_vec();

        let mut specs: Vec<MethodSpec> = Vec::with_capacity(count as usize);
        let method_count = facts.methods().len();
        for index in 0..count {
            let at = index as usize * ENTRY_SIZE as usize;
            let Some(method_definition) = read_i32_le(&bytes, at) else {
                return 0;
            };
            if method_definition < 0 || method_definition as usize >= method_count {
                facts.diagnostics().warn(
                    "METHOD_SPEC_RANGE",
                    format!(
                        "methodSpecs[{index}].methodDefinitionIndex={method_definition} 超出已解码方法范围 [0,{method_count})；整表不予绑定。"
                    ),
                    None,
                );
                return 0;
            }

            let (Some(class_inst), Some(method_inst)) =
                (read_i32_le(&bytes, at + 4), read_i32_le(&bytes, at + 8))
            else {
                return 0;
            };
            specs.push(MethodSpec::new(
                index,
                method_definition,
                class_inst,
                method_inst,
            ));
        }

        let Some(address_end) = table
            .address
            .checked_add((count as u64) * (ENTRY_SIZE as u64))
        else {
            return 0;
        };
        let mut evidence_ref = EvidenceRef::new(
            khymics_core::evidence::EvidenceSourceKind::Registration,
            registration.confidence,
            "registration.method-specs",
            format!(
                "{count} 项 Il2CppMethodSpec 的 methodDefinitionIndex 全部落在 [0,{method_count}) 内"
            ),
        );
        evidence_ref.address_start = Some(table.address);
        evidence_ref.address_end = Some(address_end);
        let evidence = registration.evidence.add(evidence_ref);
        let mut bound = 0;
        for spec in specs {
            if facts.add_method_spec(ProvenFact::new(
                spec,
                registration.confidence,
                evidence.clone(),
            )) {
                bound += 1;
            }
        }

        bound
    }
}

/// Unity 6000.6（metadata v108）起 `methodSpecs` 从 `MetadataRegistration` 移入 `global-metadata.dat`，
/// 按连续下标分成三张压缩表：`methodSpecsOnGenericType`、`genericMethodSpecsOnType`、`methodSpecs`
/// （见 libil2cpp `GlobalMetadata::BuildGenericMethodFromMethodSpec`）。
///
/// C# `BindFromGlobalMetadata`。
fn bind_from_global_metadata(
    metadata: &GlobalMetadata,
    registration: &ProvenFact<MetadataRegistration>,
    facts: &mut FactDb,
) -> i32 {
    let on_generic_type = table_meta(metadata, "methodSpecsOnGenericType");
    let generic_on_type = table_meta(metadata, "genericMethodSpecsOnType");
    let both = table_meta(metadata, "methodSpecs");
    let total = on_generic_type.0 + generic_on_type.0 + both.0;
    if total <= 0 {
        return 0;
    }

    let declared_methods = table_meta(metadata, "methods").0;
    let method_index_size = index_size(if declared_methods > 0 {
        declared_methods
    } else {
        facts.methods().len() as i32
    });
    let inst_count = match registration.value.generic_instantiations {
        Some(insts) if insts.count > 0 => insts.count.min(i32::MAX as u64) as i32,
        _ => 0,
    };
    let mut generic_inst_index_size = if inst_count > 0 {
        index_size(inst_count)
    } else {
        0
    };

    // 按每张非空表的「段长 ÷ 条数」反校验或补解 genericInstIndex 宽度。
    if generic_inst_index_size == 0 {
        if on_generic_type.1 > 0 && matches!(on_generic_type.1 - method_index_size, 1 | 2 | 4) {
            generic_inst_index_size = on_generic_type.1 - method_index_size;
        } else if generic_on_type.1 > 0
            && matches!(generic_on_type.1 - method_index_size, 1 | 2 | 4)
        {
            generic_inst_index_size = generic_on_type.1 - method_index_size;
        } else if both.1 > 0
            && (both.1 - method_index_size) % 2 == 0
            && matches!((both.1 - method_index_size) / 2, 1 | 2 | 4)
        {
            generic_inst_index_size = (both.1 - method_index_size) / 2;
        } else {
            return 0;
        }
    }

    let two_field_stride = method_index_size + generic_inst_index_size;
    let three_field_stride = method_index_size + (2 * generic_inst_index_size);
    if (on_generic_type.0 > 0 && on_generic_type.1 != two_field_stride)
        || (generic_on_type.0 > 0 && generic_on_type.1 != two_field_stride)
        || (both.0 > 0 && both.1 != three_field_stride)
    {
        return 0;
    }

    let method_count = facts.methods().len();
    let mut specs: Vec<MethodSpec> = Vec::with_capacity(total as usize);
    let mut spec_index: i32 = 0;

    if !read_category(
        metadata,
        "methodSpecsOnGenericType",
        on_generic_type.0,
        two_field_stride,
        true,
        false,
        method_index_size,
        generic_inst_index_size,
        method_count,
        facts,
        &mut specs,
        &mut spec_index,
    ) {
        return 0;
    }

    if !read_category(
        metadata,
        "genericMethodSpecsOnType",
        generic_on_type.0,
        two_field_stride,
        false,
        true,
        method_index_size,
        generic_inst_index_size,
        method_count,
        facts,
        &mut specs,
        &mut spec_index,
    ) {
        return 0;
    }

    if !read_category(
        metadata,
        "methodSpecs",
        both.0,
        three_field_stride,
        true,
        true,
        method_index_size,
        generic_inst_index_size,
        method_count,
        facts,
        &mut specs,
        &mut spec_index,
    ) {
        return 0;
    }

    let evidence = EvidenceSet::new([EvidenceRef::new(
        khymics_core::evidence::EvidenceSourceKind::Metadata,
        EvidenceConfidence::Fact,
        "metadata.v108.method-specs",
        format!(
            "v108 global-metadata 三表共 {} 项 MethodSpec 的 methodDefinitionIndex 全部落在 [0,{method_count}) 内",
            specs.len()
        ),
    )]);
    let mut bound = 0;
    for spec in specs {
        if facts.add_method_spec(ProvenFact::new(
            spec,
            EvidenceConfidence::Fact,
            evidence.clone(),
        )) {
            bound += 1;
        }
    }

    bound
}

/// C# `ReadCategory`（局部函数提升为私有函数，`specs`/`spec_index` 显式传入）。
#[allow(clippy::too_many_arguments)]
fn read_category(
    metadata: &GlobalMetadata,
    table_name: &str,
    count: i32,
    stride: i32,
    has_class: bool,
    has_method: bool,
    method_index_size: i32,
    generic_inst_index_size: i32,
    method_count: usize,
    facts: &FactDb,
    specs: &mut Vec<MethodSpec>,
    spec_index: &mut i32,
) -> bool {
    if count <= 0 {
        return true;
    }

    let Ok(Some(slice)) = metadata.try_get_table_slice(table_name) else {
        return false;
    };
    if slice.len() < count as usize * stride as usize {
        return false;
    }

    for i in 0..count {
        let at = i as usize * stride as usize;
        let method_def = read_index(slice, at, method_index_size);
        if method_def < 0 || method_def as usize >= method_count {
            facts.diagnostics().warn(
                "METHOD_SPEC_RANGE",
                format!(
                    "{table_name}[{i}].methodDefinitionIndex={method_def} 超出已解码方法范围 [0,{method_count})；整表不予绑定。"
                ),
                None,
            );
            return false;
        }

        let mut pos = at + method_index_size as usize;
        let mut class_inst = -1;
        let mut method_inst = -1;
        if has_class {
            class_inst = read_index(slice, pos, generic_inst_index_size);
            pos += generic_inst_index_size as usize;
        }
        if has_method {
            method_inst = read_index(slice, pos, generic_inst_index_size);
        }

        specs.push(MethodSpec::new(
            *spec_index,
            method_def,
            class_inst,
            method_inst,
        ));
        *spec_index += 1;
    }

    true
}

/// C# `TableMeta`。
fn table_meta(metadata: &GlobalMetadata, name: &str) -> (i32, i32) {
    let Some(table) = metadata.try_get_table(name) else {
        return (0, 0);
    };
    let Some(&count) = table.extra_fields.first() else {
        return (0, 0);
    };
    if table.size <= 0 || count <= 0 || table.size % count != 0 {
        return (0, 0);
    }
    (count, table.size / count)
}

/// C# `IndexSize`。
fn index_size(count: i32) -> i32 {
    if count <= u8::MAX as i32 {
        1
    } else if count <= u16::MAX as i32 {
        2
    } else {
        4
    }
}

/// C# `ReadIndex`。越界时返回 -1（哨兵），与 C# 的负下标语义一致地让上层判界失败。
fn read_index(span: &[u8], offset: usize, size: i32) -> i32 {
    match size {
        1 => match span.get(offset) {
            Some(&byte) if byte != u8::MAX => i32::from(byte),
            _ => -1,
        },
        2 => match (span.get(offset), span.get(offset + 1)) {
            (Some(&lo), Some(&hi)) => {
                let pair = u16::from_le_bytes([lo, hi]);
                if pair == u16::MAX {
                    -1
                } else {
                    i32::from(pair)
                }
            }
            _ => -1,
        },
        _ => read_i32_le(span, offset).unwrap_or(-1),
    }
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    let raw = [
        *bytes.get(offset)?,
        *bytes.get(offset + 1)?,
        *bytes.get(offset + 2)?,
        *bytes.get(offset + 3)?,
    ];
    Some(i32::from_le_bytes(raw))
}
