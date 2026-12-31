//! Port of `Khymics.Decompiler/Benchmarking/GenericMethodPointerCatalog.cs` (544 lines).
//!
//! 泛型实例方法的入口按 registration 自己列出来，不靠转储。
//!
//! `MetadataRegistration.genericMethodTable` 每项是 `{ genericMethodIndex, indices { methodIndex, invokerIndex, adjustorThunkIndex } }`：
//! `genericMethodIndex` 是 `methodSpecs` 的下标（方法定义 + 类 / 方法的泛型实参表），`indices.methodIndex` 是
//! `CodeRegistration.genericMethodPointers` 的下标（libil2cpp `GlobalMetadata.cpp` 建 genericMethodTable 映射的那段，2020–6000 同一形状）。
//! Il2CppDumper 的 script.json 就是按这张表写出 `System.Collections.Generic.List<int>$$Add` 这类条目；只有方法表的转储
//! （Unity 6000.0 的 Trench Warfare：五万多条方法、一个泛型实例都没有）缺了它们，调进 `GetComponent<T>`、`Instantiate<T>`、
//! 单例 `Instance` 的调用就全成了 call.unknown。这里照同样的命名合成记录：所有者是带命名空间的泛型定义名加类实参，
//! 实参不带命名空间、基元用关键字、嵌套类型写 `Outer.Inner`，方法名后接方法实参。转储里已有的地址不重复列。
//!
//! NOTE(port): `ScriptMethodRecord` 用 canonical `crate::benchmarking::script_method_catalog::ScriptMethodRecord`
//! （字段按 `Benchmarking/ScriptMethodCatalog.cs`：`address` / `name` / `signature` / `token` /
//! `image_name` / `type_signature` / `method_definition_index` / `class_arguments` / `method_arguments`，
//! 均 `pub`）。C# 是 `static class`，`NativeDecompilerSession` 每次调用都显式传入
//! `(_image, _facts, naming, _metadata)`，无会话字段状态，故这里建模为自由关联函数参数，不存状态。

use std::collections::{BTreeMap, HashMap, HashSet};

use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::fact_models::RegistrationTable;
use khymics_frontend::metadata::global_metadata::GlobalMetadata;
use khymics_frontend::metadata::il2cpp_type_graph::{
    ARRAY, CLASS, GENERIC_INSTANCE, Il2CppTypeNode, PTR, SZ_ARRAY, VALUE_TYPE,
};
use khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming;
use khymics_passes::semantics::fully_shared_generic_abi::{ANY_TYPE_NAME, STRUCT_TYPE_NAME};

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

/// C# `public static class GenericMethodPointerCatalog`。
pub struct GenericMethodPointerCatalog;

const STRING_KIND: i32 = 0x0E;
const OBJECT_KIND: i32 = 0x1C;

impl GenericMethodPointerCatalog {
    pub fn synthesize(
        image: &ElfImage,
        facts: &FactDb,
        naming: &MetadataTypeNaming,
        known_addresses: &HashSet<u64>,
        metadata: Option<&GlobalMetadata>,
    ) -> Vec<ScriptMethodRecord> {
        Self::synthesize_core(image, facts, naming, Some(known_addresses), None, metadata)
    }

    /// 按 `(Address, Name)` 去重合成泛型实例入口：允许与非泛型 CodeGenModule 方法因 LLD ICF 共用同一地址的泛型实例
    /// （如 `SqlInt32..ctor(int)` 与 `Nullable<int>..ctor(int)`）同时保留，交由调用点根据隐藏 `MethodInfo*` 精确消歧。
    pub fn synthesize_with_known_sites(
        image: &ElfImage,
        facts: &FactDb,
        naming: &MetadataTypeNaming,
        known_sites: &HashSet<(u64, String)>,
        metadata: Option<&GlobalMetadata>,
    ) -> Vec<ScriptMethodRecord> {
        Self::synthesize_core(image, facts, naming, None, Some(known_sites), metadata)
    }

    fn synthesize_core(
        image: &ElfImage,
        facts: &FactDb,
        naming: &MetadataTypeNaming,
        known_addresses: Option<&HashSet<u64>>,
        known_sites: Option<&HashSet<(u64, String)>>,
        metadata: Option<&GlobalMetadata>,
    ) -> Vec<ScriptMethodRecord> {
        let Some(pointers) = facts
            .code_registration()
            .and_then(|fact| fact.value.generic_method_pointers)
            .filter(|table| table.count > 0)
        else {
            return Vec::new();
        };
        if facts.method_specs().is_empty() {
            return Vec::new();
        }
        let Some(entries) = Self::resolve_entries(image, facts, metadata, pointers.count) else {
            return Vec::new();
        };

        let mut by_address: BTreeMap<u64, Vec<ScriptMethodRecord>> = BTreeMap::new();
        for (spec_index, pointer_index) in &entries {
            if *pointer_index < 0 {
                continue;
            }
            let Some(spec) = facts.method_specs().get(spec_index) else {
                continue;
            };
            let spec = &spec.value;
            let Some(method) = facts.methods().get(&spec.method_definition_index) else {
                continue;
            };
            let method = &method.value;
            let Some(owner) = facts.types().get(&method.declaring_type_index) else {
                continue;
            };
            let owner = &owner.value;

            let Some(slot) = checked_pointer_slot(pointers.address, *pointer_index, image) else {
                continue;
            };
            let raw_address = match image.read_relocated_pointer(slot) {
                Ok(address) => address,
                Err(_) => continue,
            };
            let thumb = raw_address & 1 != 0;
            let address = image.normalize_code_address(raw_address);

            if address == 0 || known_addresses.is_some_and(|known| known.contains(&address)) {
                continue;
            }

            let owner_name = naming.definition_name(method.declaring_type_index, true, false)
                + &Self::arguments(facts, naming, spec.class_inst_index);
            let method_name =
                method.name.clone() + &Self::arguments(facts, naming, spec.method_inst_index);
            let full_name = format!("{owner_name}$${method_name}");
            if known_sites.is_some_and(|sites| sites.contains(&(address, full_name.clone()))) {
                continue;
            }

            let record = ScriptMethodRecord {
                address,
                thumb,
                name: full_name,
                signature: String::new(),
                token: method.token,
                image_name: owner.assembly_name.clone(),
                type_signature: String::new(),
                method_definition_index: Some(method.index),
                class_arguments: Self::inst_types(facts, spec.class_inst_index),
                method_arguments: Self::inst_types(facts, spec.method_inst_index),
            };
            let list = by_address.entry(address).or_default();
            if !list.iter().any(|existing| existing.name == record.name) {
                list.push(record);
            }
        }

        by_address.into_values().flatten().collect()
    }

    /// 转储里已有的泛型实例记录补上它是哪个 MethodSpec（方法定义下标、类 / 方法实参的 Il2CppType 下标）。转储只给了名字，
    /// C++ 签名里的形参又常是没代换的 T（`System_Nullable_T__o value`）：没有实参表就代换不了，`AddIfNotNull<int>(…, int? value)`
    /// 的形参留成 `Nullable<T>`，按 16 字节排了两格寄存器。只有方法表的转储里这些实例是合成的，本来就带着实参表——
    /// 完整转储反而少了这份事实。同一地址上按同样的命名规则合成出的名字与转储的名字相同的那一项才认（共享的一份代码对着好几个 MethodSpec）。
    pub fn annotate(
        image: &ElfImage,
        facts: &FactDb,
        naming: &MetadataTypeNaming,
        records: Vec<ScriptMethodRecord>,
        metadata: Option<&GlobalMetadata>,
    ) -> Vec<ScriptMethodRecord> {
        let synthesized = Self::synthesize(image, facts, naming, &HashSet::new(), metadata);
        Self::annotate_with_catalog(records, synthesized)
    }

    /// [`annotate`] with the synthesized catalog already in hand (it is the
    /// same full record list the caller builds again for new instances).
    pub fn annotate_with_catalog(
        records: Vec<ScriptMethodRecord>,
        synthesized: Vec<ScriptMethodRecord>,
    ) -> Vec<ScriptMethodRecord> {
        // 若同一地址上多个不同命名空间的同名类型参数（如 UnityEngine.Color 与 System.Drawing.Color）
        // 在去命名空间的 DumperName 上碰撞，仅当分组唯一（或同一 MethodDefinition+实参表完全一致）时才回填，避免静默附错实参索引。
        let mut groups: HashMap<(u64, String), Vec<ScriptMethodRecord>> = HashMap::new();
        for record in synthesized {
            groups
                .entry((record.address, record.name.clone()))
                .or_default()
                .push(record);
        }
        let mut instances: HashMap<(u64, String), ScriptMethodRecord> = HashMap::new();
        for (key, list) in groups {
            if list.len() == 1 {
                instances.insert(key, list.into_iter().next().expect("len == 1"));
                continue;
            }
            let first = &list[0];
            let uniform = list.iter().all(|item| {
                item.method_definition_index == first.method_definition_index
                    && item.class_arguments == first.class_arguments
                    && item.method_arguments == first.method_arguments
            });
            if uniform {
                instances.insert(key, list.into_iter().next().expect("non-empty group"));
            }
        }
        if instances.is_empty() {
            return records;
        }

        let mut builder = records;
        for record in builder.iter_mut() {
            if record.method_definition_index.is_none()
                && record.address != 0
                && let Some(instance) = instances.get(&(record.address, record.name.clone()))
                && (record.token.is_none() || record.token == instance.token)
            {
                record.method_definition_index = instance.method_definition_index;
                record.class_arguments = instance.class_arguments.clone();
                record.method_arguments = instance.method_arguments.clone();
            }
        }

        builder
    }

    /// Records of `synthesized` whose `(address, name)` is not already in
    /// `known` (the `KnownSites` filter of [`synthesize_with_known_sites`]).
    pub fn without_known_sites(
        synthesized: Vec<ScriptMethodRecord>,
        known: &[ScriptMethodRecord],
    ) -> Vec<ScriptMethodRecord> {
        let known: HashSet<(u64, String)> = known
            .iter()
            .map(|record| (record.address, record.name.clone()))
            .collect();
        synthesized
            .into_iter()
            .filter(|record| !known.contains(&(record.address, record.name.clone())))
            .collect()
    }

    /// 泛型方法定义（metadata 下标）→ 它的引用共享实例入口。实参全是引用类型的实例共用一份代码（IL2CPP 按 System.Object 共享），
    /// 方法体里 T 是不透明的引用。值类型实例是特化体：T 已经是具体的 bool / int，bool 的规范化（`& 1`、`? 1 : 0`）
    /// 落在 T 型的值上就成了 ToPointer / FromPointer（sanandreas `OptionsWindow.Input<T>.Display` 取的是 Input<bool>）；
    /// 完全共享（`__Il2CppFullySharedGenericType`）的体按不定长的值经地址传 T。导出泛型定义时有这一份就用它。
    pub fn reference_shared_entries(
        image: &ElfImage,
        facts: &FactDb,
        naming: &MetadataTypeNaming,
        metadata: Option<&GlobalMetadata>,
    ) -> HashMap<i32, u64> {
        Self::shared_entries(image, facts, metadata, |argument| {
            Self::is_shared_reference(facts, naming, argument)
        })
    }

    /// 泛型方法定义（metadata 下标）→ 它的完全共享实例入口（实参全是 `__Il2CppFullySharedGenericType` /
    /// `__Il2CppFullySharedGenericStructType`）。这一份是编译器给「运行期才知道实参」留的通用实现：T 的每一处用法
    /// （体积、拷贝、装箱、泛型调用）都经 RGCTX 明写出来，反编译出来就是定义本身。没有引用共享体的定义（类型实参里有值类型的，
    /// DOTween `TweenerCore<T1, T2, TPlugOptions>` 的 TPlugOptions 永远是结构体）取它当方法体，好过随手取一份值特化实例：
    /// 那里 T 已经是具体的结构体，形参类型、寄存器排法、字段布局全是那一个实例的（`new Color(lane0, lane1, …)` 一类半截残留）。
    pub fn fully_shared_entries(
        image: &ElfImage,
        facts: &FactDb,
        naming: &MetadataTypeNaming,
        metadata: Option<&GlobalMetadata>,
    ) -> HashMap<i32, u64> {
        Self::shared_entries(image, facts, metadata, |argument| {
            Self::is_fully_shared_placeholder(naming, argument)
        })
    }

    /// 混合/部分共享的泛型实例入口（如 `Foo<object, __Il2CppFullySharedGenericStructType>` 或 `Dictionary<int, object>`）：
    /// 既无纯引用共享体、也无纯完全共享体时，优先取「全部实参均为引用共享或完全共享占位」的混合完全共享体，
    /// 其次取共享实参数最多的部分共享体，避免直接跌落到随机单一值特化体。
    pub fn partially_shared_entries(
        image: &ElfImage,
        facts: &FactDb,
        naming: &MetadataTypeNaming,
        metadata: Option<&GlobalMetadata>,
    ) -> HashMap<i32, u64> {
        let mut entries_by_definition: HashMap<i32, (i32, i32, u64)> = HashMap::new();
        let Some(pointers) = facts
            .code_registration()
            .and_then(|fact| fact.value.generic_method_pointers)
            .filter(|table| table.count > 0)
        else {
            return HashMap::new();
        };
        if facts.method_specs().is_empty() {
            return HashMap::new();
        }
        let Some(entries) = Self::resolve_entries(image, facts, metadata, pointers.count) else {
            return HashMap::new();
        };

        for (spec_index, pointer_index) in &entries {
            if *pointer_index < 0 {
                continue;
            }
            let Some(spec) = facts.method_specs().get(spec_index) else {
                continue;
            };
            let spec = &spec.value;
            let mut arguments = Self::inst_types(facts, spec.class_inst_index);
            arguments.extend(Self::inst_types(facts, spec.method_inst_index));
            if arguments.is_empty() {
                continue;
            }

            let shared_count = arguments
                .iter()
                .filter(|&&arg| {
                    Self::is_shared_reference(facts, naming, arg)
                        || Self::is_fully_shared_placeholder(naming, arg)
                })
                .count() as i32;

            if shared_count == 0 {
                continue;
            }

            let def_index = spec.method_definition_index;
            if let Some(current) = entries_by_definition.get(&def_index)
                && current.0 >= shared_count
            {
                continue;
            }

            let Some(slot) = checked_pointer_slot(pointers.address, *pointer_index, image) else {
                continue;
            };
            if let Ok(raw_address) = image.read_relocated_pointer(slot)
                && raw_address != 0
            {
                entries_by_definition.insert(
                    def_index,
                    (
                        shared_count,
                        arguments.len() as i32,
                        image.normalize_code_address(raw_address),
                    ),
                );
            }
        }

        entries_by_definition
            .into_iter()
            .map(|(key, value)| (key, value.2))
            .collect()
    }

    /// 实参全都满足 `shared` 的第一份有代码的实例，按方法定义记。
    fn shared_entries(
        image: &ElfImage,
        facts: &FactDb,
        metadata: Option<&GlobalMetadata>,
        shared: impl Fn(i32) -> bool,
    ) -> HashMap<i32, u64> {
        let mut entries_by_definition: HashMap<i32, u64> = HashMap::new();
        let Some(pointers) = facts
            .code_registration()
            .and_then(|fact| fact.value.generic_method_pointers)
            .filter(|table| table.count > 0)
        else {
            return entries_by_definition;
        };
        if facts.method_specs().is_empty() {
            return entries_by_definition;
        }
        let Some(entries) = Self::resolve_entries(image, facts, metadata, pointers.count) else {
            return entries_by_definition;
        };

        for (spec_index, pointer_index) in &entries {
            if *pointer_index < 0 {
                continue;
            }
            let Some(spec) = facts.method_specs().get(spec_index) else {
                continue;
            };
            let spec = &spec.value;
            if entries_by_definition.contains_key(&spec.method_definition_index) {
                continue;
            }
            let mut arguments = Self::inst_types(facts, spec.class_inst_index);
            arguments.extend(Self::inst_types(facts, spec.method_inst_index));
            if arguments.is_empty() || !arguments.iter().all(|&arg| shared(arg)) {
                continue;
            }

            let Some(slot) = checked_pointer_slot(pointers.address, *pointer_index, image) else {
                continue;
            };
            if let Ok(raw_address) = image.read_relocated_pointer(slot)
                && raw_address != 0
            {
                entries_by_definition.insert(
                    spec.method_definition_index,
                    image.normalize_code_address(raw_address),
                );
            }
        }

        entries_by_definition
    }

    /// 完全共享的占位实参：`__Il2CppFullySharedGenericType`，带 struct 约束的形参是 `__Il2CppFullySharedGenericStructType`。
    fn is_fully_shared_placeholder(naming: &MetadataTypeNaming, type_index: i32) -> bool {
        let Some(node) = naming.node(type_index) else {
            return false;
        };
        if node.by_ref || !(node.kind == CLASS || node.kind == VALUE_TYPE) {
            return false;
        }
        matches!(
            Self::dumper_name(naming, &node).as_str(),
            ANY_TYPE_NAME | STRUCT_TYPE_NAME
        )
    }

    /// 按引用共享的实参：string、object、数组、类，或类的泛型实例（定义不是值类型）。完全共享的占位实参不算。
    fn is_shared_reference(facts: &FactDb, naming: &MetadataTypeNaming, type_index: i32) -> bool {
        let Some(node) = naming.node(type_index) else {
            return false;
        };
        if node.by_ref {
            return false;
        }
        if node.kind == STRING_KIND
            || node.kind == OBJECT_KIND
            || node.kind == SZ_ARRAY
            || node.kind == ARRAY
        {
            return true;
        }
        if node.kind == CLASS {
            return !matches!(
                Self::dumper_name(naming, &node).as_str(),
                ANY_TYPE_NAME | STRUCT_TYPE_NAME
            );
        }
        if node.kind == GENERIC_INSTANCE {
            return node.type_definition_index.is_some_and(|generic| {
                facts
                    .types()
                    .get(&generic)
                    .is_some_and(|definition| definition.value.is_value_type_flag == Some(false))
            });
        }
        false
    }

    fn resolve_entries(
        image: &ElfImage,
        facts: &FactDb,
        metadata: Option<&GlobalMetadata>,
        pointer_count: u64,
    ) -> Option<Vec<(i32, i32)>> {
        let spec_count = facts.method_specs().len() as i32;
        if let Some(table) = facts
            .metadata_registration()
            .and_then(|fact| fact.value.generic_method_table)
            .filter(|table| table.count > 0)
        {
            return Self::read_entries(image, table, spec_count, pointer_count);
        }

        match metadata {
            Some(metadata) if metadata.version() >= 108 => {
                Self::read_entries_from_metadata(metadata, spec_count, pointer_count)
            }
            _ => None,
        }
    }

    /// Unity 6000.6（metadata v108）起 `genericMethodTable` 移入 `global-metadata.dat` 的
    /// `genericMethodFunctionsDefinitions` 与 `genericMethodFunctionsDefinitionsWithAdjustor` 两张压缩表
    /// （见 libil2cpp `GlobalMetadata.cpp` 与 `MetadataDeserialization.cpp`）。
    fn read_entries_from_metadata(
        metadata: &GlobalMetadata,
        spec_count: i32,
        pointer_count: u64,
    ) -> Option<Vec<(i32, i32)>> {
        let generic_method_size = Self::index_size(spec_count);
        let method_pointer_size = Self::index_size(pointer_count.min(i32::MAX as u64) as i32);
        let mut entries: Vec<(i32, i32)> = Vec::new();
        let mut read_any = false;

        match Self::read_v108_table(
            metadata,
            "genericMethodFunctionsDefinitions",
            generic_method_size,
            method_pointer_size,
            false,
            spec_count,
            pointer_count,
            &mut entries,
        ) {
            Some(false) => return None,
            Some(true) => read_any = true,
            None => {}
        }

        match Self::read_v108_table(
            metadata,
            "genericMethodFunctionsDefinitionsWithAdjustor",
            generic_method_size,
            method_pointer_size,
            true,
            spec_count,
            pointer_count,
            &mut entries,
        ) {
            Some(false) => return None,
            Some(true) => read_any = true,
            None => {}
        }

        if read_any { Some(entries) } else { None }
    }

    #[allow(clippy::too_many_arguments)]
    fn read_v108_table(
        metadata: &GlobalMetadata,
        table_name: &str,
        spec_index_size: i32,
        ptr_index_size: i32,
        has_adjustor: bool,
        max_specs: i32,
        max_pointers: u64,
        output: &mut Vec<(i32, i32)>,
    ) -> Option<bool> {
        let table = metadata.try_get_table(table_name)?;
        if table.size <= 0 || table.extra_fields.is_empty() || table.extra_fields[0] <= 0 {
            return None;
        }

        let count = table.extra_fields[0];
        if table.size % count != 0 {
            return Some(false);
        }

        let stride = table.size / count;
        let trailing = stride - spec_index_size - ptr_index_size;
        // 无 adjustor 尾随 invokerIndex (1/2/4B)；带 adjustor 尾随 invokerIndex (1/2/4B) + adjustorThunkIndex (1/2/4B)。
        let valid_trailing = if has_adjustor {
            matches!(trailing, 2 | 3 | 4 | 5 | 6 | 8)
        } else {
            matches!(trailing, 1 | 2 | 4)
        };
        let slice = match metadata.try_get_table_slice(table_name) {
            Ok(Some(slice)) => slice,
            _ => return Some(false),
        };
        let needed = (count as i64).checked_mul(stride as i64);
        if !valid_trailing || needed.is_none_or(|n| (slice.len() as i64) < n) {
            return Some(false);
        }

        for i in 0..count {
            let at = i * stride;
            let spec = Self::read_index(slice, at, spec_index_size);
            let pointer = Self::read_index(slice, at + spec_index_size, ptr_index_size);
            if spec < 0
                || spec >= max_specs
                || pointer < -1
                || (pointer >= 0 && (pointer as u64) >= max_pointers)
            {
                return Some(false);
            }

            output.push((spec, pointer));
        }

        Some(true)
    }

    fn index_size(count: i32) -> i32 {
        if count <= u8::MAX as i32 {
            1
        } else if count <= u16::MAX as i32 {
            2
        } else {
            4
        }
    }

    fn read_index(span: &[u8], offset: i32, size: i32) -> i32 {
        let at = offset as usize;
        match size {
            1 => {
                let byte = span[at];
                if byte == u8::MAX { -1 } else { byte as i32 }
            }
            2 => {
                let pair = u16::from_le_bytes([span[at], span[at + 1]]);
                if pair == u16::MAX { -1 } else { pair as i32 }
            }
            _ => i32::from_le_bytes([span[at], span[at + 1], span[at + 2], span[at + 3]]),
        }
    }

    /// 表项：`{ int32 genericMethodIndex; int32 methodIndex; int32 invokerIndex; int32 adjustorThunkIndex }`，16 字节。
    /// 步长与位移按目标自己验：每一项的 spec 下标都在 methodSpecs 里、指针下标都在 genericMethodPointers 里（-1 是没有代码）才认。
    fn read_entries(
        image: &ElfImage,
        table: RegistrationTable,
        spec_count: i32,
        pointer_count: u64,
    ) -> Option<Vec<(i32, i32)>> {
        // 同时支持 Unity 2020/v24-27 (12B: genericMethodIndex+methodIndex+invokerIndex)、
        // Unity 2021.2-2022/6000 (16B: 含 adjustorThunkIndex) 以及 64 位对齐变体 (24B)。
        for (stride, pointer_offset) in [(16i32, 4i32), (12, 4), (24, 8)] {
            if table.count > (i32::MAX / stride) as u64 {
                return None;
            }

            let byte_count = (table.count as i32).checked_mul(stride)?;
            let span = match image.read_bytes(table.address, byte_count) {
                Ok(bytes) => bytes,
                Err(_) => continue,
            };

            let mut entries: Vec<(i32, i32)> = Vec::with_capacity(table.count as usize);
            let mut valid = true;
            let mut index = 0i32;
            while index < table.count as i32 && valid {
                let base = (index * stride) as usize;
                let spec = i32::from_le_bytes([
                    span[base],
                    span[base + 1],
                    span[base + 2],
                    span[base + 3],
                ]);
                let at = base + pointer_offset as usize;
                let pointer =
                    i32::from_le_bytes([span[at], span[at + 1], span[at + 2], span[at + 3]]);
                valid = spec >= 0
                    && spec < spec_count
                    && pointer >= -1
                    && (pointer < 0 || (pointer as u64) < pointer_count);
                entries.push((spec, pointer));
                index += 1;
            }

            if valid {
                return Some(entries);
            }
        }

        None
    }

    fn inst_types(facts: &FactDb, inst_index: i32) -> Vec<i32> {
        if inst_index >= 0
            && let Some(inst) = facts.generic_insts().get(&inst_index)
        {
            return inst.value.type_indices.clone();
        }
        Vec::new()
    }

    fn arguments(facts: &FactDb, naming: &MetadataTypeNaming, inst_index: i32) -> String {
        let types = Self::inst_types(facts, inst_index);
        if types.is_empty() {
            return String::new();
        }
        let rendered: Vec<String> = types
            .iter()
            .map(|&ty| match naming.node(ty) {
                Some(node) => Self::dumper_name(naming, &node),
                None => "object".to_string(),
            })
            .collect();
        format!("<{}>", rendered.join(", "))
    }

    /// Il2CppDumper 写实参的方式：不带命名空间、基元用关键字、嵌套类型 `Outer.Inner`、泛型实例 `Name<实参>`。
    pub fn dumper_name(naming: &MetadataTypeNaming, node: &Il2CppTypeNode) -> String {
        if node.kind == SZ_ARRAY
            && let Some(element) = &node.element
        {
            return Self::dumper_name(naming, element) + "[]";
        }
        if node.kind == ARRAY
            && let Some(element) = &node.element
        {
            let commas = ",".repeat((node.array_rank.max(1) - 1) as usize);
            return format!("{}[{commas}]", Self::dumper_name(naming, element));
        }
        if node.kind == PTR
            && let Some(element) = &node.element
        {
            return Self::dumper_name(naming, element) + "*";
        }
        if (node.kind == CLASS || node.kind == VALUE_TYPE)
            && let Some(definition) = node.type_definition_index
        {
            let rendered = naming.render_node(node);
            return if rendered == naming.definition_name(definition, true, true) {
                naming.definition_name(definition, false, false)
            } else {
                rendered
            };
        }
        if node.kind == GENERIC_INSTANCE
            && let Some(generic) = node.type_definition_index
        {
            let rendered_args: Vec<String> = node
                .arguments()
                .iter()
                .map(|argument| Self::dumper_name(naming, argument))
                .collect();
            return naming.definition_name(generic, false, false)
                + "<"
                + &rendered_args.join(", ")
                + ">";
        }
        naming.render_node(node)
    }
}

/// C# `checked(pointers.Address + (ulong)pointerIndex * (ulong)image.PointerSize)`。
/// 溢出时返回 `None`（调用方跳过该项）；C# 的 `OverflowException` 在此处无处可抛且地址必然已损坏。
fn checked_pointer_slot(base: u64, pointer_index: i32, image: &ElfImage) -> Option<u64> {
    let pointer_size = image.pointer_size() as u64;
    base.checked_add((pointer_index as u64).checked_mul(pointer_size)?)
}
