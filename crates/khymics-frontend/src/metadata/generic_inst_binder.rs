//! Port of `Khymics.Decompiler/Metadata/GenericInstBinder.cs`.
//!
//! 解码 `MetadataRegistration.genericInsts`。
//!
//! 表是 `const Il2CppGenericInst* const *`（il2cpp 源码
//! `il2cpp-class-internals.h`），每项指向
//! `{ uint32 type_argc; const Il2CppType** type_argv; }`。
//! `Il2CppMethodSpec.classIndexIndex` 用的就是这张表的下标；不解它，
//! `StaticInstance<GameManager>.get_Instance` 这类 GenericMethod usage
//! 就只剩定义名，后面跟 MethodInfo 走到 `static_fields` 也定不出 T。
//!
//! 实参必须全部落在已解码的 types 表里：对不上就跳过这一项，不半套实例化，
//! 也不因一项失败把整表作废——types 表里偶发对不齐不该让所有 methodSpec 都丢 T。

use std::collections::HashMap;

use khymics_core::evidence::{EvidenceRef, ProvenFact};
use khymics_core::model::safe_numerics;

use super::fact_db::FactDb;
use super::fact_models::{GenericInst, MetadataRegistration, RegistrationTable, TypeModel};
// `TypeModelBinder::try_resolve_or_synthesize_type_index` 已落盘于同目录
// `type_model_binder.rs`，签名与本文件调用处逐字对齐。
use super::type_model_binder::TypeModelBinder;
use crate::binary::elf_image::ElfImage;

const MAXIMUM_GENERIC_ARGUMENTS: u32 = 32;

/// `GenericInstBinder`.
pub struct GenericInstBinder;

impl GenericInstBinder {
    /// C# `GenericInstBinder.Bind`。
    pub fn bind(
        image: &ElfImage,
        registration: &ProvenFact<MetadataRegistration>,
        facts: &mut FactDb,
    ) -> i32 {
        let (Some(table), Some(types)) = (
            registration.value.generic_instantiations,
            registration.value.types,
        ) else {
            return 0;
        };
        let pointer = image.pointer_size() as u64;
        if table.count == 0
            || types.count == 0
            || facts.type_models().is_empty()
            || pointer == 0
            || table.count > (i32::MAX as u64) / pointer
            || types.count > (i32::MAX as u64) / pointer
        {
            return 0;
        }

        let mut index_by_type = type_addresses(image, &types);
        if index_by_type.is_empty() {
            return 0;
        }

        let type_count = types.count as i32;
        let mut model_list: Vec<TypeModel> = Vec::with_capacity(type_count as usize);
        for i in 0..type_count {
            match facts.type_models().get(&i) {
                Some(model_fact) => model_list.push(model_fact.value.clone()),
                None => model_list.push(TypeModel::new(i, 0, None, None, Vec::new())),
            }
        }

        let definitions = i32::try_from(facts.types().len()).unwrap_or(i32::MAX);
        let count = table.count as i32;
        let table_end = match safe_numerics::try_mul_uint64(count as u64, pointer)
            .and_then(|table_bytes| safe_numerics::try_add_uint64(table.address, table_bytes))
        {
            Some(end_addr) => end_addr,
            None => table.address,
        };
        let mut evidence_ref = EvidenceRef::new(
            khymics_core::evidence::EvidenceSourceKind::Registration,
            registration.confidence,
            "registration.generic-insts",
            format!(
                "{count} 项 Il2CppGenericInst*；实参按 types 表地址或结构等价反查下标，表外合成 Il2CppType 实时补录"
            ),
        );
        evidence_ref.address_start = Some(table.address);
        evidence_ref.address_end = Some(table_end);
        let evidence = registration.evidence.add(evidence_ref);
        let mut bound = 0;
        for index in 0..count {
            let Some(slot) = safe_numerics::try_mul_uint64(index as u64, pointer)
                .and_then(|slot_disp| safe_numerics::try_add_uint64(table.address, slot_disp))
            else {
                continue;
            };
            let Some(instance) = image.try_read_relocated_pointer(slot) else {
                continue;
            };
            if instance == 0 {
                continue;
            }
            let Some(argc) = image.try_read_uint32(instance) else {
                continue;
            };
            if argc == 0 || argc > MAXIMUM_GENERIC_ARGUMENTS {
                continue;
            }
            let Some(argv_slot) = safe_numerics::try_add_uint64(instance, pointer) else {
                continue;
            };
            let Some(argv) = image.try_read_relocated_pointer(argv_slot) else {
                continue;
            };
            if argv == 0 {
                continue;
            }

            let mut arguments: Vec<i32> = Vec::with_capacity(argc as usize);
            let mut readable = true;
            for argument in 0..argc {
                let mut type_index: Option<i32> = None;
                'resolve: {
                    let Some(arg_slot) = safe_numerics::try_mul_uint64(argument as u64, pointer)
                        .and_then(|arg_disp| safe_numerics::try_add_uint64(argv, arg_disp))
                    else {
                        break 'resolve;
                    };
                    let Some(ty) = image.try_read_relocated_pointer(arg_slot) else {
                        break 'resolve;
                    };
                    if ty == 0 {
                        break 'resolve;
                    }
                    // `Err` = the C# throw path -> unresolved for this item only.
                    type_index = TypeModelBinder::try_resolve_or_synthesize_type_index(
                        image,
                        ty,
                        &mut index_by_type,
                        &mut model_list,
                        definitions,
                        facts,
                        registration.confidence,
                        &evidence,
                        0,
                    )
                    .ok()
                    .flatten();
                }
                match type_index {
                    Some(type_index) => arguments.push(type_index),
                    None => {
                        readable = false;
                        break;
                    }
                }
            }

            if !readable {
                continue;
            }

            if facts.add_generic_inst(ProvenFact::new(
                GenericInst::new(index, arguments),
                registration.confidence,
                evidence.clone(),
            )) {
                bound += 1;
            }
        }

        bound
    }
}

/// types 表每项是 `Il2CppType*`。genericInst 的 argv 存的也是这种指针，
/// 必须先建成地址 → 下标，才能把实参落回 TypeModel。
///
/// C# `TypeAddresses`（`Dictionary.TryAdd` 即先到先得，`entry().or_insert` 同义；
/// C# 的 `ReadRelocatedPointer` 抛错路径在 Rust 侧以 `try_` 跳过该槽）。
fn type_addresses(image: &ElfImage, types: &RegistrationTable) -> HashMap<u64, i32> {
    let count = types.count as i32;
    let mut map: HashMap<u64, i32> = HashMap::with_capacity(count.max(0) as usize);
    let pointer = image.pointer_size() as u64;
    for index in 0..count {
        let Some(slot) = safe_numerics::try_mul_uint64(index as u64, pointer)
            .and_then(|disp| safe_numerics::try_add_uint64(types.address, disp))
        else {
            continue;
        };
        if let Some(address) = image.try_read_relocated_pointer(slot) {
            if address != 0 {
                map.entry(address).or_insert(index);
            }
        }
    }
    map
}

// ---------------------------------------------------------------------------
// 本文件在实参解析处调用同目录 `type_model_binder.rs` 的
// `TypeModelBinder::try_resolve_or_synthesize_type_index`（C#
// `TypeModelBinder.TryResolveOrSynthesizeTypeIndex`，`depth` 取 C# 默认值 0），
// 签名已对齐落盘，无剩余假定兄弟依赖。
// ---------------------------------------------------------------------------
