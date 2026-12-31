//! Port of `Khymics.Decompiler/Metadata/TypeModelBinder.cs` (808 lines).
//!
//! NOTE(port) — C# `Bind` throws (`ReadRelocatedPointer` on an unreadable slot,
//! `checked` address arithmetic overflow) and the session-level `TryBind`
//! wrapper discards the whole bind on throw. Rust mirrors that contract as
//! `Result<i32, BinaryImageError>`: unreadable relocated pointers and checked
//! overflow propagate as `Err(..)`, while the C# `return 0` paths (empty
//! table, klass index out of range, unreadable `Il2CppType` bits) stay `Ok(0)`
//! with the same Chinese diagnostics. Helpers that return `bool` + `out`
//! parameters in C# become `Option<..>` returns here; the throwing reads
//! inside them propagate via `Result<.., BinaryImageError>`.
//!
//! NOTE(port) — `GenericInstBinder.cs` also calls
//! `TypeModelBinder::try_resolve_or_synthesize_type_index` (C# `internal
//! static`); its canonical Rust shape is:
//! `crate::metadata::type_model_binder::TypeModelBinder::try_resolve_or_synthesize_type_index(image: &ElfImage, argument: u64, index_by_type: &mut HashMap<u64, i32>, models: &mut Vec<TypeModel>, definitions: i32, facts: &mut FactDb, confidence: EvidenceConfidence, evidence: &EvidenceSet, depth: i32) -> Result<Option<i32>, BinaryImageError>`.

use std::collections::HashMap;

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, ProvenFact};

use crate::binary::elf_image::ElfImage;
use crate::binary::error::BinaryImageError;
use crate::metadata::fact_db::FactDb;
use crate::metadata::fact_models::{MetadataRegistration, TypeModel};
use crate::metadata::il2cpp_type_bitfield::Il2CppTypeBitfield;

/// <summary>
/// 解码 <c>MetadataRegistration.types</c>——一张 <c>Il2CppType*</c> 指针表。
///
/// <c>TypeInfo</c> / <c>Type</c> 类的 usage 槽存的是这张表的下标，而它与
/// <c>typeDefinitions</c> 不是同一个索引空间（本机 59,329 vs 18,173），
/// 必须经这里转换才能落到类型名。
///
/// <c>Il2CppType</c>（il2cpp 源码 <c>il2cpp-runtime-metadata.h</c>）是 8 字节 union
/// 加一个 32 位位域字。位域排布依赖编译器，这里按 Clang/AArch64 小端自低位分配：
/// <c>attrs:16 | type:8 | num_mods:5 | byref:1 | pinned:1 | valuetype:1</c>。
/// 判据不是“源码这么写”，而是解出来的 <c>VALUETYPE/CLASS</c> 索引必须全部落在
/// 目标自己的 typeDefinitions 范围内——对不上就整表不绑。
/// </summary>
pub struct TypeModelBinder;

const PTR: i32 = 0x0F;
const BY_REF_KIND: i32 = 0x10;
const VALUE_TYPE: i32 = 0x11;
const CLASS: i32 = 0x12;
const VAR: i32 = 0x13;
const MULTI_DIMENSIONAL_ARRAY: i32 = 0x14;
const GENERIC_INSTANCE: i32 = 0x15;
const SZ_ARRAY: i32 = 0x1D;
const M_VAR: i32 = 0x1E;
const C_MOD_REQD: i32 = 0x1F;
const C_MOD_OPT: i32 = 0x20;
const MAXIMUM_DEPTH: i32 = 64;
const MAXIMUM_GENERIC_ARGUMENTS: u32 = 32;

/// <summary>
/// <c>Il2CppArrayType</c>（<c>il2cpp-runtime-metadata.h</c>）：
/// <c>const Il2CppType* etype</c> 之后紧跟 <c>uint8_t rank</c>。两者的位移
/// 在 2020–6000 的画像里都是 0 / 指针宽，是运行时的硬布局。
/// </summary>
const MAXIMUM_ARRAY_RANK: i32 = 32;

struct TypeBody {
    kind: i32,
    attributes: i32,
    by_ref: bool,
    data: u64,
}

fn new_model(index: i32, kind: i32, attributes: i32, by_ref: bool) -> TypeModel {
    TypeModel {
        index,
        kind: kind as u8,
        type_definition_index: None,
        generic_definition_index: None,
        generic_argument_type_indices: Vec::new(),
        element_type_index: None,
        attributes,
        by_ref,
        generic_parameter_index: None,
        array_rank: 0,
    }
}

impl TypeModelBinder {
    pub fn bind(
        image: &ElfImage,
        registration: &ProvenFact<MetadataRegistration>,
        facts: &mut FactDb,
    ) -> Result<i32, BinaryImageError> {
        let pointer_size = image.pointer_size();
        let Some(table) = registration.value.types.filter(|table| table.count > 0) else {
            return Ok(0);
        };
        if facts.types().is_empty() {
            return Ok(0);
        }
        if pointer_size <= 0 || table.count > (i32::MAX as u64) / (pointer_size as u64) {
            return Ok(0);
        }

        let count = table.count as i32;
        let definitions = facts.types().len() as i32;
        // byref 在位域里的位置随 num_mods 的宽度变（2020.x 是 6 位）：按表里的数据判一次，下面的解码都按它读。
        let _ = Il2CppTypeBitfield::detect(image, table.address, count);
        let mut models: Vec<TypeModel> = Vec::with_capacity(count as usize);
        // SZARRAY 的 data 是元素的 Il2CppType*，而下游只认表下标：先记下每个下标对应的
        // Il2CppType 地址，解出元素指针后反查回下标。
        let mut index_by_type: HashMap<u64, i32> = HashMap::with_capacity(count as usize);
        let mut element_pointers: Vec<u64> = vec![0; count as usize];
        let mut generic_classes: Vec<u64> = vec![0; count as usize];
        let mut array_ranks: Vec<i32> = vec![0; count as usize];
        for index in 0..count {
            let i = index as usize;
            let slot = checked_slot(image, table.address, index)?;
            let _ = index_by_type
                .entry(image.read_relocated_pointer(slot)?)
                .or_insert(index);
            let Some(body) = Self::try_read_type(image, slot)? else {
                facts.diagnostics().warn(
                    "TYPE_MODEL_UNREADABLE",
                    format!("types[{index}] 的 Il2CppType 读不出；整表不予绑定。"),
                    None,
                );
                return Ok(0);
            };

            let mut definition: Option<i32> = None;
            let mut generic_definition: Option<i32> = None;
            let mut generic_parameter: Option<i32> = None;
            match body.kind {
                VALUE_TYPE | CLASS => {
                    let klass = body.data as u32 as i32;
                    if klass < 0 || klass >= definitions {
                        facts.diagnostics().warn(
                            "TYPE_MODEL_RANGE",
                            format!(
                                "types[{index}] 的 klassIndex={klass} 超出 typeDefinitions 范围 [0,{definitions})；整表不予绑定。"
                            ),
                            None,
                        );
                        return Ok(0);
                    }

                    definition = Some(klass);
                }
                GENERIC_INSTANCE => {
                    // Il2CppGenericClass 的首字段是泛型定义本身的 Il2CppType*。
                    generic_definition =
                        Self::try_read_generic_definition(image, body.data, definitions)?;
                    generic_classes[i] = body.data;
                }
                SZ_ARRAY | PTR | BY_REF_KIND | C_MOD_REQD | C_MOD_OPT => {
                    // SZARRAY / PTR / BYREF / CMOD_REQD / CMOD_OPT 的 data 都是另一个 Il2CppType*，要回到 types 表下标。
                    element_pointers[i] = body.data;
                }
                MULTI_DIMENSIONAL_ARRAY => {
                    // ARRAY 的 data 是 Il2CppArrayType*，元素类型要再解一层；rank 紧跟其后。
                    // 解不出来就当普通引用，不能整表作废——多维数组本身很少见。
                    if let Some((etype, rank)) = Self::try_read_array_type(image, body.data)? {
                        element_pointers[i] = etype;
                        array_ranks[i] = rank;
                    }
                }
                VAR | M_VAR => {
                    // union 里是 genericParameterIndex，不是 klass。
                    generic_parameter = Some(body.data as u32 as i32);
                }
                _ => {}
            }

            let mut model = new_model(index, body.kind, body.attributes, body.by_ref);
            model.type_definition_index = definition;
            model.generic_definition_index = generic_definition;
            model.generic_parameter_index = generic_parameter;
            model.array_rank = array_ranks[i];
            models.push(model);
        }

        for index in 0..count {
            let i = index as usize;
            if element_pointers[i] != 0 {
                if let Some(element) = index_by_type.get(&element_pointers[i]).copied() {
                    models[i].element_type_index = Some(element);
                }
            }
        }

        // 不动点多轮解析 generic args 与非指针恒等的嵌套元素类型：
        // 若 types[5] 为 List<Dictionary<int,string>> 且其 argv[0] 是别名指针，而 Dictionary<int,string> 排在 types[20]，
        // 单遍扫描时 models[20] 尚未填入 GenericArgumentTypeIndices 会导致别名匹配失败；多轮不动点彻底消除表序依赖。
        for _round in 0..8 {
            let mut progressed = false;
            let mut remaining = false;
            for index in 0..count {
                let i = index as usize;
                if element_pointers[i] != 0 && models[i].element_type_index.is_none() {
                    let resolved = Self::try_resolve_type_index(
                        image,
                        element_pointers[i],
                        &index_by_type,
                        &models,
                        definitions,
                    )?;
                    match resolved {
                        Some(resolved_elem) => {
                            models[i].element_type_index = Some(resolved_elem);
                            progressed = true;
                        }
                        None => {
                            remaining = true;
                        }
                    }
                }

                if generic_classes[i] != 0 && models[i].generic_argument_type_indices.is_empty() {
                    let arguments = Self::try_read_generic_arguments(
                        image,
                        generic_classes[i],
                        &index_by_type,
                        &models,
                        definitions,
                        0,
                    )?;
                    match arguments {
                        Some(arguments) => {
                            models[i].generic_argument_type_indices = arguments;
                            progressed = true;
                        }
                        None => {
                            remaining = true;
                        }
                    }
                }
            }

            if !remaining || !progressed {
                break;
            }
        }

        let mut evidence_ref = EvidenceRef::new(
            khymics_core::evidence::EvidenceSourceKind::Registration,
            registration.confidence,
            "registration.types",
            format!(
                "{count} 项 Il2CppType 全部可读，其 VALUETYPE/CLASS 索引均落在 [0,{definitions}) 内"
            ),
        );
        evidence_ref.address_start = Some(table.address);
        evidence_ref.address_end = Some(
            table
                .address
                .checked_add((count as u64) * (pointer_size as u64))
                .ok_or(BinaryImageError::Overflow)?,
        );
        let evidence = registration.evidence.add(evidence_ref);

        // 若某些 types[] 项的 GenericInst.type_argv 或元素指针指向编译期在 types 表外合成的 Il2CppType*，
        // 在此处以 TryResolveOrSynthesizeTypeIndex 实时补录表外模型并回填实参下标，绝不把 GenericArgumentTypeIndices 留空。
        let mut model_list = models;
        for index in 0..count {
            let i = index as usize;
            if element_pointers[i] != 0 && model_list[i].element_type_index.is_none() {
                let resolved = Self::try_resolve_or_synthesize_type_index(
                    image,
                    element_pointers[i],
                    &mut index_by_type,
                    &mut model_list,
                    definitions,
                    facts,
                    registration.confidence,
                    &evidence,
                    0,
                )?;
                if let Some(synthesized_elem) = resolved {
                    model_list[i].element_type_index = Some(synthesized_elem);
                }
            }

            if generic_classes[i] != 0 && model_list[i].generic_argument_type_indices.is_empty() {
                let arguments = Self::try_read_generic_arguments_synthesize(
                    image,
                    generic_classes[i],
                    &mut index_by_type,
                    &mut model_list,
                    definitions,
                    facts,
                    registration.confidence,
                    &evidence,
                    0,
                )?;
                if let Some(arguments) = arguments {
                    model_list[i].generic_argument_type_indices = arguments;
                }
            }
        }

        let mut bound = 0;
        for index in 0..count {
            let i = index as usize;
            if facts.add_type_model(ProvenFact::new(
                model_list[i].clone(),
                registration.confidence,
                evidence.clone(),
            )) {
                bound += 1;
            }
        }

        Ok(bound)
    }

    fn try_read_type(image: &ElfImage, slot: u64) -> Result<Option<TypeBody>, BinaryImageError> {
        let pointer = image.read_relocated_pointer(slot)?;
        if pointer == 0 {
            return Ok(None);
        }

        Self::try_read_type_body(image, pointer)
    }

    /// <summary>
    /// <c>Il2CppArrayType { const Il2CppType* etype; uint8_t rank; … }</c>。
    /// <c>etype</c> 在偏移 0，<c>rank</c> 紧跟指针之后——这份布局从 2020 到 6000
    /// 没变过（画像里的 <c>il2_cpp_array_type</c> 各版本都是 etype@0 / rank@8）。
    /// </summary>
    fn try_read_array_type(
        image: &ElfImage,
        array_type: u64,
    ) -> Result<Option<(u64, i32)>, BinaryImageError> {
        if array_type == 0 {
            return Ok(None);
        }

        let element_type = image.read_relocated_pointer(array_type)?;
        if element_type == 0 {
            return Ok(None);
        }
        let rank_address = array_type
            .checked_add(image.pointer_size() as u64)
            .ok_or(BinaryImageError::Overflow)?;
        let Some(word) = image.try_read_uint32(rank_address) else {
            return Ok(None);
        };

        let rank = (word & 0xFF) as i32;
        if rank < 1 || rank > MAXIMUM_ARRAY_RANK {
            return Ok(None);
        }

        Ok(Some((element_type, rank)))
    }

    fn try_read_generic_definition(
        image: &ElfImage,
        generic_class: u64,
        definitions: i32,
    ) -> Result<Option<i32>, BinaryImageError> {
        if generic_class == 0 {
            return Ok(None);
        }

        // 2020.1 的 Il2CppGenericClass 首字段是 4 字节 int32_t TypeDefinitionIndex（没有重定位），2020.2 起才是
        // 泛型定义的 Il2CppType*。用 TryReadUInt32 防止 +4 处 4 字节对齐填充非零时误判。
        if image.try_get_relocation_target(generic_class).is_none() {
            if let Some(index) = image.try_read_uint32(generic_class) {
                if index < definitions as u32 {
                    return Ok(Some(index as i32));
                }
            }
        }

        let definition_type = image.read_relocated_pointer(generic_class)?;
        if definition_type == 0 {
            return Ok(None);
        }
        let bits_address = definition_type
            .checked_add(image.pointer_size() as u64)
            .ok_or(BinaryImageError::Overflow)?;
        let Some(bits) = image.try_read_uint32(bits_address) else {
            return Ok(None);
        };

        let kind = ((bits >> 16) & 0xFF) as i32;
        if kind != VALUE_TYPE && kind != CLASS {
            return Ok(None);
        }
        let Some(klass) = image.try_read_uint32(definition_type) else {
            return Ok(None);
        };

        if klass < definitions as u32 {
            Ok(Some(klass as i32))
        } else {
            Ok(None)
        }
    }

    /// <summary>
    /// <c>Il2CppGenericClass.context.class_inst</c> → <c>Il2CppGenericInst</c>
    /// （<c>type_argc</c> + <c>type_argv</c>）。实参是 <c>Il2CppType*</c>。
    /// 同一类型在 types 表里和 generic argv 里经常是两份 <c>Il2CppType</c>，
    /// 指针对不上表时按 kind + 类型定义对回已经进表的那一份。对不齐就整组放弃。
    /// </summary>
    fn try_read_generic_arguments(
        image: &ElfImage,
        generic_class: u64,
        index_by_type: &HashMap<u64, i32>,
        models: &[TypeModel],
        definitions: i32,
        depth: i32,
    ) -> Result<Option<Vec<i32>>, BinaryImageError> {
        if depth > MAXIMUM_DEPTH {
            return Ok(None);
        }

        let pointer = image.pointer_size() as u64;
        let instance_address = generic_class
            .checked_add(pointer)
            .ok_or(BinaryImageError::Overflow)?;
        let instance = image.read_relocated_pointer(instance_address)?;
        if instance == 0 {
            return Ok(None);
        }
        let Some(argc) = image.try_read_uint32(instance) else {
            return Ok(None);
        };
        if argc == 0 || argc > MAXIMUM_GENERIC_ARGUMENTS {
            return Ok(None);
        }

        let argv_address = instance
            .checked_add(pointer)
            .ok_or(BinaryImageError::Overflow)?;
        let argv = image.read_relocated_pointer(argv_address)?;
        if argv == 0 {
            return Ok(None);
        }

        let mut builder: Vec<i32> = Vec::with_capacity(argc as usize);
        for index in 0..argc {
            let arg_slot = argv
                .checked_add(
                    (index as u64)
                        .checked_mul(pointer)
                        .ok_or(BinaryImageError::Overflow)?,
                )
                .ok_or(BinaryImageError::Overflow)?;
            let argument = image.read_relocated_pointer(arg_slot)?;
            if argument == 0 {
                return Ok(None);
            }

            let Some(type_index) = Self::try_argument_type_index(
                image,
                argument,
                index_by_type,
                models,
                definitions,
                depth + 1,
            )?
            else {
                return Ok(None);
            };
            builder.push(type_index);
        }

        Ok(Some(builder))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_read_generic_arguments_synthesize(
        image: &ElfImage,
        generic_class: u64,
        index_by_type: &mut HashMap<u64, i32>,
        models: &mut Vec<TypeModel>,
        definitions: i32,
        facts: &mut FactDb,
        confidence: EvidenceConfidence,
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Result<Option<Vec<i32>>, BinaryImageError> {
        let mut synthesizer = Synthesizer {
            image,
            index_by_type,
            models,
            definitions,
            facts,
            confidence,
            evidence,
        };
        synthesizer.try_read_generic_arguments_synthesize(generic_class, depth)
    }

    pub fn try_resolve_type_index(
        image: &ElfImage,
        argument: u64,
        index_by_type: &HashMap<u64, i32>,
        models: &[TypeModel],
        definitions: i32,
    ) -> Result<Option<i32>, BinaryImageError> {
        Self::try_argument_type_index(image, argument, index_by_type, models, definitions, 0)
    }

    /// <summary>
    /// 解析 <c>Il2CppGenericInst.type_argv</c> 中的 <c>Il2CppType*</c>：
    /// 先查 types 表地址与结构等价别名；若该 <c>Il2CppType*</c> 是编译器在 types 表外单独合成的实例，
    /// 则实时解码并在 <paramref name="facts"/> 中补录合成 <see cref="TypeModel"/>，不再整条丢弃 <c>GenericInst</c>。
    /// </summary>
    #[allow(clippy::too_many_arguments)]
    pub fn try_resolve_or_synthesize_type_index(
        image: &ElfImage,
        argument: u64,
        index_by_type: &mut HashMap<u64, i32>,
        models: &mut Vec<TypeModel>,
        definitions: i32,
        facts: &mut FactDb,
        confidence: EvidenceConfidence,
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Result<Option<i32>, BinaryImageError> {
        let mut synthesizer = Synthesizer {
            image,
            index_by_type,
            models,
            definitions,
            facts,
            confidence,
            evidence,
        };
        synthesizer.resolve_or_synthesize(argument, depth)
    }

    fn try_argument_type_index(
        image: &ElfImage,
        argument: u64,
        index_by_type: &HashMap<u64, i32>,
        models: &[TypeModel],
        definitions: i32,
        depth: i32,
    ) -> Result<Option<i32>, BinaryImageError> {
        if let Some(type_index) = index_by_type.get(&argument) {
            return Ok(Some(*type_index));
        }

        if depth > MAXIMUM_DEPTH {
            return Ok(None);
        }
        let Some(body) = Self::try_read_type_body(image, argument)? else {
            return Ok(None);
        };

        Self::alias_in_table(
            image,
            index_by_type,
            models,
            body.kind,
            body.by_ref,
            body.data,
            definitions,
            depth,
        )
    }

    /// <summary>
    /// generic argv 里的 <c>Il2CppType</c> 不在 types 表中时，按完整结构等价匹配表里已解码的那一项：
    /// <c>Class/ValueType</c> 比对 <c>TypeDefinitionIndex</c>，<c>Var/MVar</c> 比对 <c>GenericParameterIndex</c>，
    /// <c>SzArray/Ptr/ByRef/CMod</c> 递归比对 <c>ElementTypeIndex</c>，<c>Array</c> 额外比对 <c>ArrayRank</c>，
    /// <c>GenericInstance</c> 比对泛型定义与全部实参列表；绝不再把复合类型错误别名到第一个同 Kind 槽位。
    /// </summary>
    fn alias_in_table(
        image: &ElfImage,
        index_by_type: &HashMap<u64, i32>,
        models: &[TypeModel],
        kind: i32,
        by_ref: bool,
        data: u64,
        definitions: i32,
        depth: i32,
    ) -> Result<Option<i32>, BinaryImageError> {
        match kind {
            CLASS | VALUE_TYPE => {
                let expected = data as u32 as i32;
                if (expected as u32) >= (definitions as u32) {
                    return Ok(None);
                }

                for slot in 0..models.len() {
                    let model = &models[slot];
                    if model.kind == kind as u8
                        && model.by_ref == by_ref
                        && model.type_definition_index == Some(expected)
                    {
                        return Ok(Some(slot as i32));
                    }
                }

                Ok(None)
            }
            VAR | M_VAR => {
                let param_index = data as u32 as i32;
                for slot in 0..models.len() {
                    let model = &models[slot];
                    if model.kind == kind as u8
                        && model.by_ref == by_ref
                        && model.generic_parameter_index == Some(param_index)
                    {
                        return Ok(Some(slot as i32));
                    }
                }

                Ok(None)
            }
            SZ_ARRAY | PTR | BY_REF_KIND | C_MOD_REQD | C_MOD_OPT => {
                if data == 0 {
                    return Ok(None);
                }
                let Some(elem_idx) = Self::try_argument_type_index(
                    image,
                    data,
                    index_by_type,
                    models,
                    definitions,
                    depth + 1,
                )?
                else {
                    return Ok(None);
                };

                for slot in 0..models.len() {
                    let model = &models[slot];
                    if model.kind == kind as u8
                        && model.by_ref == by_ref
                        && model.element_type_index == Some(elem_idx)
                    {
                        return Ok(Some(slot as i32));
                    }
                }

                Ok(None)
            }
            MULTI_DIMENSIONAL_ARRAY => {
                let Some((etype, rank)) = Self::try_read_array_type(image, data)? else {
                    return Ok(None);
                };
                let Some(elem_idx) = Self::try_argument_type_index(
                    image,
                    etype,
                    index_by_type,
                    models,
                    definitions,
                    depth + 1,
                )?
                else {
                    return Ok(None);
                };

                for slot in 0..models.len() {
                    let model = &models[slot];
                    if model.kind == kind as u8
                        && model.by_ref == by_ref
                        && model.element_type_index == Some(elem_idx)
                        && model.array_rank == rank
                    {
                        return Ok(Some(slot as i32));
                    }
                }

                Ok(None)
            }
            GENERIC_INSTANCE => {
                let Some(expected_def) =
                    Self::try_read_generic_definition(image, data, definitions)?
                else {
                    return Ok(None);
                };
                let Some(expected_args) = Self::try_read_generic_arguments(
                    image,
                    data,
                    index_by_type,
                    models,
                    definitions,
                    depth + 1,
                )?
                else {
                    return Ok(None);
                };

                for slot in 0..models.len() {
                    let model = &models[slot];
                    if model.kind == kind as u8
                        && model.by_ref == by_ref
                        && model.generic_definition_index == Some(expected_def)
                        && !model.generic_argument_type_indices.is_empty()
                        && model.generic_argument_type_indices == expected_args
                    {
                        return Ok(Some(slot as i32));
                    }
                }

                Ok(None)
            }
            _ => {
                // 仅对无附加负载的基元/单态种类（Void..String, TypedByRef, IntPtr, UIntPtr, FnPtr, Object）按 (Kind, ByRef) 别名。
                if !is_payload_free_kind(kind) {
                    return Ok(None);
                }

                for slot in 0..models.len() {
                    let model = &models[slot];
                    if model.kind == kind as u8 && model.by_ref == by_ref {
                        return Ok(Some(slot as i32));
                    }
                }

                Ok(None)
            }
        }
    }

    fn try_read_type_body(
        image: &ElfImage,
        type_address: u64,
    ) -> Result<Option<TypeBody>, BinaryImageError> {
        if type_address == 0 {
            return Ok(None);
        }
        let bits_address = type_address
            .checked_add(image.pointer_size() as u64)
            .ok_or(BinaryImageError::Overflow)?;
        let Some(bits) = image.try_read_uint32(bits_address) else {
            return Ok(None);
        };

        let kind = ((bits >> 16) & 0xFF) as i32;
        let attributes = (bits & 0xFFFF) as i32;
        let by_ref = Il2CppTypeBitfield::is_by_ref(bits, Il2CppTypeBitfield::by_ref_bit(image));
        let mut data = image.read_relocated_pointer(type_address)?;
        if data == 0 {
            if let Some(raw) = image.try_read_pointer(type_address) {
                data = raw;
            }
        }

        Ok(Some(TypeBody {
            kind,
            attributes,
            by_ref,
            data,
        }))
    }
}

fn is_payload_free_kind(kind: i32) -> bool {
    (0x01..=0x0E).contains(&kind) || matches!(kind, 0x16 | 0x18 | 0x19 | 0x1B | 0x1C)
}

fn checked_slot(image: &ElfImage, base: u64, index: i32) -> Result<u64, BinaryImageError> {
    let disp = (index as u64)
        .checked_mul(image.pointer_size() as u64)
        .ok_or(BinaryImageError::Overflow)?;
    base.checked_add(disp).ok_or(BinaryImageError::Overflow)
}

/// Mutable resolution context for `try_resolve_or_synthesize_type_index`:
/// the C# local function `Recurse` captures the same state by reference.
struct Synthesizer<'a> {
    image: &'a ElfImage,
    index_by_type: &'a mut HashMap<u64, i32>,
    models: &'a mut Vec<TypeModel>,
    definitions: i32,
    facts: &'a mut FactDb,
    confidence: EvidenceConfidence,
    evidence: &'a EvidenceSet,
}

impl Synthesizer<'_> {
    fn resolve_or_synthesize(
        &mut self,
        argument: u64,
        depth: i32,
    ) -> Result<Option<i32>, BinaryImageError> {
        if let Some(type_index) = self.index_by_type.get(&argument) {
            return Ok(Some(*type_index));
        }

        if depth > MAXIMUM_DEPTH {
            return Ok(None);
        }
        let Some(body) = TypeModelBinder::try_read_type_body(self.image, argument)? else {
            return Ok(None);
        };
        let kind = body.kind;
        let attributes = body.attributes;
        let by_ref = body.by_ref;
        let data = body.data;

        // 先尝试复用已有 types 表项（支持结构别名）。
        let aliased = TypeModelBinder::alias_in_table(
            self.image,
            &*self.index_by_type,
            &self.models[..],
            kind,
            by_ref,
            data,
            self.definitions,
            depth,
        )?;
        if let Some(aliased) = aliased {
            self.index_by_type.insert(argument, aliased);
            return Ok(Some(aliased));
        }

        // 解码并合成表外 Il2CppType。
        let mut synthesized: Option<TypeModel> = None;
        let next_index = self.models.len() as i32;
        match kind {
            CLASS | VALUE_TYPE => {
                let def = data as u32 as i32;
                if (def as u32) < (self.definitions as u32) {
                    let mut model = new_model(next_index, kind, attributes, by_ref);
                    model.type_definition_index = Some(def);
                    synthesized = Some(model);
                }
            }
            VAR | M_VAR => {
                let mut model = new_model(next_index, kind, attributes, by_ref);
                model.generic_parameter_index = Some(data as u32 as i32);
                synthesized = Some(model);
            }
            SZ_ARRAY | PTR | BY_REF_KIND | C_MOD_REQD | C_MOD_OPT => {
                if data != 0 {
                    let elem_idx = self.resolve_or_synthesize(data, depth + 1)?;
                    if let Some(elem_idx) = elem_idx {
                        let mut model = new_model(next_index, kind, attributes, by_ref);
                        model.element_type_index = Some(elem_idx);
                        synthesized = Some(model);
                    }
                }
            }
            MULTI_DIMENSIONAL_ARRAY => {
                if let Some((etype, rank)) = TypeModelBinder::try_read_array_type(self.image, data)?
                {
                    let elem_idx = self.resolve_or_synthesize(etype, depth + 1)?;
                    if let Some(elem_idx) = elem_idx {
                        let mut model = new_model(next_index, kind, attributes, by_ref);
                        model.element_type_index = Some(elem_idx);
                        model.array_rank = rank;
                        synthesized = Some(model);
                    }
                }
            }
            GENERIC_INSTANCE => {
                let def = TypeModelBinder::try_read_generic_definition(
                    self.image,
                    data,
                    self.definitions,
                )?;
                if let Some(def) = def {
                    let args = self.try_read_generic_arguments_synthesize(data, depth + 1)?;
                    if let Some(args) = args {
                        let mut model = new_model(next_index, kind, attributes, by_ref);
                        model.generic_definition_index = Some(def);
                        model.generic_argument_type_indices = args;
                        synthesized = Some(model);
                    }
                }
            }
            _ => {
                if is_payload_free_kind(kind) {
                    synthesized = Some(new_model(next_index, kind, attributes, by_ref));
                }
            }
        }

        let Some(mut synthesized) = synthesized else {
            return Ok(None);
        };

        // 可能在递归合成子实参时追加了新模型，重新按最新尾部下标落库。
        let actual_index = self.models.len() as i32;
        if actual_index != synthesized.index {
            synthesized.index = actual_index;
        }

        self.models.push(synthesized.clone());
        self.index_by_type.insert(argument, actual_index);
        self.facts.add_type_model(ProvenFact::new(
            synthesized,
            self.confidence,
            self.evidence.clone(),
        ));
        Ok(Some(actual_index))
    }

    fn try_read_generic_arguments_synthesize(
        &mut self,
        generic_class: u64,
        depth: i32,
    ) -> Result<Option<Vec<i32>>, BinaryImageError> {
        if depth > MAXIMUM_DEPTH {
            return Ok(None);
        }

        let pointer = self.image.pointer_size() as u64;
        let instance_address = generic_class
            .checked_add(pointer)
            .ok_or(BinaryImageError::Overflow)?;
        let instance = self.image.read_relocated_pointer(instance_address)?;
        if instance == 0 {
            return Ok(None);
        }
        let Some(argc) = self.image.try_read_uint32(instance) else {
            return Ok(None);
        };
        if argc == 0 || argc > MAXIMUM_GENERIC_ARGUMENTS {
            return Ok(None);
        }

        let argv_address = instance
            .checked_add(pointer)
            .ok_or(BinaryImageError::Overflow)?;
        let argv = self.image.read_relocated_pointer(argv_address)?;
        if argv == 0 {
            return Ok(None);
        }

        let mut builder: Vec<i32> = Vec::with_capacity(argc as usize);
        for index in 0..argc {
            let arg_slot = argv
                .checked_add(
                    (index as u64)
                        .checked_mul(pointer)
                        .ok_or(BinaryImageError::Overflow)?,
                )
                .ok_or(BinaryImageError::Overflow)?;
            let argument = self.image.read_relocated_pointer(arg_slot)?;
            if argument == 0 {
                return Ok(None);
            }

            let Some(type_index) = self.resolve_or_synthesize(argument, depth + 1)? else {
                return Ok(None);
            };
            builder.push(type_index);
        }

        Ok(Some(builder))
    }
}
