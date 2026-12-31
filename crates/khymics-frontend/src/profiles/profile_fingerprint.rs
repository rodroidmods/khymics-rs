//! Port of `Khymics.Decompiler/Profiles/ProfileFingerprint.cs`。
//!
//! 画像对不对，问目标自己。codegen 的类初始化守卫
//! `if (!klass->cctor_finished_or_no_cctor) il2cpp_codegen_runtime_class_init(klass)`
//! 编成 `ldr wT, [xK, #off]; cbz / cbnz wT; …; bl thunk`，thunk 是一条
//! `b Runtime::ClassInit`——与导出的 `il2cpp_runtime_class_init` 跳到同一个实现
//! （2021–6000 都是这样）。目标里统计到的 off 就是这个字段的真实偏移。
//!
//! 画像只能由使用者指定，又常按 metadata 版本去挑：Unity 6000.0 与 2022.3 都是
//! metadata v31，Il2CppClass 的这个字段却一个在 0xe4、一个在 0xe0
//! （Il2CppDelegate、MulticastDelegate 的布局也不同），挑错了类初始化、委托调用
//! 的识别就整片失效。偏移对不上时，在画像同目录里找同一 metadata 版本、
//! 偏移吻合的那份改用，并记诊断；找不到就照原样用、只记诊断。
//!
//! NOTE(port) — `HelperSymbolBinder.TryFollowUnconditionalBranch` 缝：规范实现在
//! `khymics-passes`（`khymics_frontend` 不能反向依赖它），故此处按其算法本地复刻
//! （AArch64 无条件 `b`、1–2 条前导提示、目标落在可执行段）。接线时若 binder 被
//! 移入 frontend，只需把 [`try_follow_unconditional_branch`] 改为转发调用。
//!
//! `RegistrationReader` 已落盘（`crate::metadata::registration_reader`），
//! [`ProfileFingerprint::observed_rgctx_uses_data_pointer`] 直接接其引用。
//!
//! 哈希说明：内容哈希的计算/校验全部走已落盘的
//! `super::source_profile_json::SourceProfileJson`（其内部自带 SHA-256，frontend
//! 无 `sha2` 依赖），本文件不另设 `Sha256Provider` 缝。

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;

use crate::binary::elf_image::ElfImage;
use crate::binary::elf_models::ElfMachine;
use crate::metadata::fact_models::{RegistrationTable, il2cpp_rgctx_data_type};
use crate::metadata::registration_reader::RegistrationReader;

use super::compiled_layout_lookup::CompiledLayoutLookup;
use super::il2cpp_runtime_layout::Il2CppRuntimeLayout;
use super::portable_registration_layout::PortableRegistrationLayout;
use super::source_profile_json::SourceProfileJson;
use super::source_profile_models::{SourceProfileBundle, schemas};
use super::unity_version_comparer::UnityVersionComparer;

const SAMPLE_METHODS: usize = 4000;
const WORDS_PER_METHOD: usize = 96;
const MINIMUM_VOTES: i32 = 3;

/// Mirrors `ProfileFingerprint`（C# 静态类）。
pub struct ProfileFingerprint;

impl ProfileFingerprint {
    /// 在这些方法入口里统计类初始化守卫读的偏移，取票数最多的；票太少或认不出
    /// ClassInit 返回 `None`。
    pub fn observed_class_init_offset(image: &ElfImage, method_starts: &[u64]) -> Option<i64> {
        if crate::disasm::call_abi::current_architecture()
            != khymics_core::model::TargetArchitecture::Arm64
        {
            return None;
        }
        let api = image
            .dynamic_symbols
            .iter()
            .find(|symbol| symbol.name == "il2cpp_runtime_class_init" && symbol.value != 0)?;
        let implementation = try_follow_unconditional_branch(image, api.value)?;

        let mut class_init_cache: HashMap<u64, bool> = HashMap::new();
        let is_class_init = |target: u64, cache: &mut HashMap<u64, bool>| -> bool {
            if let Some(&known) = cache.get(&target) {
                return known;
            }
            let known = target == implementation
                || try_follow_unconditional_branch(image, target) == Some(implementation);
            cache.insert(target, known);
            known
        };

        let mut votes: IndexMap<i64, i32> = IndexMap::new();
        for &start in method_starts.iter().take(SAMPLE_METHODS) {
            let (words, count) = read_words(image, start);

            for index in 0..count.saturating_sub(2) {
                // 同时支持 LDR Wt, [Xn, #imm12*4]（v29+/Unity 2021.2+ uint32 及
                // 2020.1–2021.1 cctor_finished@224 uint32）与 LDRB Wt, [Xn, #imm12]
                //（排除 Unity 2020.1–2021.1 紧邻其前的 1 字节位域 has_cctor@303/307
                // 抢走 cctor_finished 票数）。
                let load = words[index];
                let field: i64;
                if load & 0xFFC0_0000 == 0xB940_0000 {
                    field = ((load >> 10) & 0xFFF) as i64 * 4;
                } else if load & 0xFFC0_0000 == 0x3940_0000 {
                    field = ((load >> 10) & 0xFFF) as i64;
                    if field >= 280 {
                        continue;
                    }
                } else {
                    continue;
                }

                let register = load & 31;
                let mut test_index: Option<usize> = None;
                for probe in index + 1..usize::min(count, index + 4) {
                    let test = words[probe];
                    // cbz/cbnz wT (0x34/0x35) 或 tbz/tbnz wT/xT, #bit (0x36/0x37)
                    let is_cbz = matches!(test & 0x7F00_0000, 0x3400_0000 | 0x3500_0000)
                        && test & 0x8000_0000 == 0;
                    let is_tbz = matches!(test & 0x7F00_0000, 0x3600_0000 | 0x3700_0000);
                    if (is_cbz || is_tbz) && test & 31 == register {
                        test_index = Some(probe);
                        break;
                    }
                }
                let Some(test_index) = test_index else {
                    continue;
                };

                for call in test_index + 1..usize::min(count, test_index + 5) {
                    let word = words[call];
                    if word & 0xFC00_0000 != 0x9400_0000 {
                        continue;
                    }

                    let at = start.wrapping_add((call as u64) * 4);
                    let offset = (((word & 0x03FF_FFFF) as u64) << 38) as i64 >> 36;
                    let target = at.wrapping_add(offset as u64);
                    if is_class_init(target, &mut class_init_cache) {
                        *votes.entry(field).or_default() += 1;
                    }
                    break;
                }
            }
        }

        best_vote(&votes)
    }

    /// 从目标二进制的方法机器码里直接量出 `Il2CppClass.interface_offsets_count`
    /// 偏移（uint16_t，2020.1=294、2020.2–2022.1=298、2022.3–6000.4/6000.6=302、
    /// 6000.5=310）：内联接口派发恒以 `ldrh wN, [xK, #ifaceCnt]` 与同一基址的
    /// `ldr xM, [xK, #interfaceOffsets]`（偏移 152..224）成对出现。
    /// 彻底区分同 metadata 版本且同 `cctor=0xE0` 的 Unity 2021.3/2022.1
    ///（ifaceCnt=298）与 2022.3（ifaceCnt=302）。
    pub fn observed_interface_offsets_count(
        image: &ElfImage,
        method_starts: &[u64],
    ) -> Option<i64> {
        if crate::disasm::call_abi::current_architecture()
            != khymics_core::model::TargetArchitecture::Arm64
        {
            return None;
        }
        let mut votes: IndexMap<i64, i32> = IndexMap::new();
        for &start in method_starts.iter().take(SAMPLE_METHODS) {
            let (words, count) = read_words(image, start);

            for index in 0..count {
                let load = words[index];
                // LDRH Wt, [Xn, #imm12*2]
                if load & 0xFFC0_0000 != 0x7940_0000 {
                    continue;
                }

                let field = ((load >> 10) & 0xFFF) as i64 * 2;
                if !(260..=340).contains(&field) {
                    continue;
                }

                let base_reg = (load >> 5) & 31;
                if base_reg == 31 {
                    continue;
                }

                let lo = index.saturating_sub(4);
                let hi = usize::min(count, index + 9);
                let mut paired = false;
                for probe in lo..hi {
                    if probe == index {
                        continue;
                    }

                    let other = words[probe];
                    // LDR Xt, [Xn, #imm12*8] reading klass->interfaceOffsets
                    // (152..224) from the SAME base register xK
                    if other & 0xFFC0_0000 == 0xF940_0000 && (other >> 5) & 31 == base_reg {
                        let ptr_off = ((other >> 10) & 0xFFF) as i64 * 8;
                        if (152..=224).contains(&ptr_off) {
                            paired = true;
                            break;
                        }
                    }
                }

                if paired {
                    *votes.entry(field).or_default() += 1;
                }
            }
        }

        best_vote(&votes)
    }

    /// 从目标二进制的方法机器码里直接量出 `Il2CppClass.typeHierarchyDepth` 偏移
    ///（uint8_t，2020.1=296、2020.2–2022.1=300、2022.3–6000.4/6000.6=304、6000.5=312）：
    /// 内联 `IsInstClass` 恒以对两个不同 `Il2CppClass*` 在同一偏移处连读两次
    /// `ldrb` 并紧接 `cmp` 出现。
    pub fn observed_type_hierarchy_depth(image: &ElfImage, method_starts: &[u64]) -> Option<i64> {
        if crate::disasm::call_abi::current_architecture()
            != khymics_core::model::TargetArchitecture::Arm64
        {
            return None;
        }
        let mut votes: IndexMap<i64, i32> = IndexMap::new();
        for &start in method_starts.iter().take(SAMPLE_METHODS) {
            let (words, count) = read_words(image, start);

            for index in 0..count.saturating_sub(2) {
                let first = words[index];
                // LDRB Wt, [Xn, #imm12]
                if first & 0xFFC0_0000 != 0x3940_0000 {
                    continue;
                }

                let field = ((first >> 10) & 0xFFF) as i64;
                if !(260..=340).contains(&field) {
                    continue;
                }

                let rn1 = (first >> 5) & 31;
                let rt1 = first & 31;
                if rn1 == 31 {
                    continue;
                }

                let hi = usize::min(count, index + 7);
                for probe in index + 1..hi {
                    let second = words[probe];
                    if second & 0xFFC0_0000 != 0x3940_0000 {
                        continue;
                    }

                    let field2 = ((second >> 10) & 0xFFF) as i64;
                    let rn2 = (second >> 5) & 31;
                    let rt2 = second & 31;
                    if field2 != field || rn2 == 31 || rn2 == rn1 || rt2 == rt1 {
                        continue;
                    }

                    // 紧跟 cmp wA, wB (subs wzr, wA, wB)
                    let cmp_hi = usize::min(count, probe + 5);
                    for c in probe + 1..cmp_hi {
                        let cmp = words[c];
                        if cmp & 0x7F20_001F == 0x6B00_001F {
                            let crn = (cmp >> 5) & 31;
                            let crm = (cmp >> 16) & 31;
                            if (crn == rt1 && crm == rt2) || (crn == rt2 && crm == rt1) {
                                *votes.entry(field).or_default() += 1;
                                break;
                            }
                        }
                    }

                    break;
                }
            }
        }

        best_vote(&votes)
    }

    /// 从画像的 `Il2CppRGCTXDefinition` 结构判断该 Unity 版本是否采用 16 字节指针
    /// 形态（2021.1–6000.5：`const void* data` at +8），还是 8 字节内联形态
    ///（2020.1–2020.3：`Il2CppRGCTXDefinitionData data` at +4）。
    /// v108 (6000.6+) RGCTX 迁入 metadata、无此结构时返回 `None`。
    pub fn profile_rgctx_uses_data_pointer(profile: Option<&SourceProfileBundle>) -> Option<bool> {
        let profile = profile?;
        if profile.metadata_version >= 108 {
            return None;
        }

        let raw_struct = profile
            .registration
            .structs
            .iter()
            .chain(profile.layout.structs.iter())
            .find(|item| item.name == "Il2CppRGCTXDefinition");
        if let Some(raw_data_field) = raw_struct
            .and_then(|structure| structure.fields.iter().find(|field| field.name == "data"))
        {
            return Some(raw_data_field.r#type.contains('*'));
        }

        if let Some(compiled) =
            CompiledLayoutLookup::find(Some(&profile.compiled_layouts), "Il2CppRGCTXDefinition")
            && let Some(&data_offset) = compiled.fields.get("data")
        {
            if compiled.size >= 16 && data_offset >= 8 {
                return Some(true);
            }
            if compiled.size == 8 && data_offset == 4 {
                return Some(false);
            }
        }

        None
    }

    /// 直接从目标二进制的 `CodeGenModule.rgctxs` 表实测 `Il2CppRGCTXDefinition`
    /// 是 16B 指针形态（2021.1+）还是 8B 内联形态（2020.1–2020.3），彻底区分同为
    /// metadata v27 且 `Il2CppClass` 偏移相同的 Unity 2020.3 与 2021.1。
    pub fn observed_rgctx_uses_data_pointer(
        image: &ElfImage,
        reader: &RegistrationReader<'_>,
        code_gen_modules: &RegistrationTable,
    ) -> Option<bool> {
        let mut pointer_votes = 0i32;
        let mut inline_votes = 0i32;
        let module_count = usize::min(code_gen_modules.count as usize, 64);
        let pointer_size = image.pointer_size() as u64;
        for m in 0..module_count {
            if pointer_votes >= 64 || inline_votes >= 64 {
                break;
            }

            // C# `checked(...)` 溢出与读取失败都由模块级 catch 吞掉跳过该模块。
            let module_address = (m as u64)
                .checked_mul(pointer_size)
                .and_then(|offset| code_gen_modules.address.checked_add(offset))
                .and_then(|slot| image.try_read_relocated_pointer(slot))
                .unwrap_or(0);
            if module_address == 0 {
                continue;
            }

            let module = match reader.read_code_gen_module(module_address) {
                Ok(module) => module.value,
                Err(_) => continue,
            };
            let Some(defs) = module.rgctx_definitions.filter(|table| table.count > 0) else {
                continue;
            };

            let sample = usize::min(defs.count as usize, 16);
            let is32 = pointer_size == 4;
            for i in 0..sample {
                let rgctx_type = il2cpp_rgctx_data_type::TYPE as u32;
                let rgctx_constrained = il2cpp_rgctx_data_type::CONSTRAINED as u32;
                if is32 {
                    // 32 位下两种形态均为 8 字节 [type(4B, 1..5), data(4B)]：指针形态在 +4 存在重定位或指向可读类型/方法索引。
                    let Some(entry32) = defs.address.checked_add((i as u64) * 8) else {
                        continue;
                    };
                    let Some(type32) = image.try_read_uint32(entry32) else {
                        continue;
                    };
                    if !(rgctx_type..=rgctx_constrained).contains(&type32) {
                        continue;
                    }
                    let Some(data_slot32) = entry32.checked_add(4) else {
                        continue;
                    };
                    if let Some(rel_target32) = image.try_get_relocation_target(data_slot32)
                        && rel_target32 != 0
                        && image
                            .try_read_uint32(rel_target32)
                            .is_some_and(|rel_idx32| rel_idx32 < 20_000_000)
                    {
                        pointer_votes += 2;
                    } else if image.try_get_relocation_target(data_slot32).is_none()
                        && let Some(raw_val32) = image.try_read_uint32(data_slot32)
                    {
                        if raw_val32 >= 0x1000
                            && image
                                .try_read_uint32(raw_val32 as u64)
                                .is_some_and(|target_idx32| target_idx32 < 20_000_000)
                        {
                            pointer_votes += 1;
                        } else if raw_val32 < 20_000_000 {
                            inline_votes += 2;
                        }
                    }
                    continue;
                }

                // 探测 16 字节指针形态：[type(4B, 1..5), pad(4B, == 0), const void* data(8B -> PT_LOAD)]
                if let Some(ptr_entry) = defs.address.checked_add((i as u64) * 16)
                    && let Some(p_type) = image.try_read_uint32(ptr_entry)
                    && (rgctx_type..=rgctx_constrained).contains(&p_type)
                    && let Some(p_pad_slot) = ptr_entry.checked_add(4)
                    && image.try_read_uint32(p_pad_slot) == Some(0)
                {
                    let data_slot = ptr_entry + 8;
                    if let Some(rel_target) = image.try_get_relocation_target(data_slot)
                        && rel_target != 0
                        && image
                            .try_read_uint32(rel_target)
                            .is_some_and(|rel_idx| rel_idx < 20_000_000)
                    {
                        pointer_votes += 2;
                    } else if let Some(raw_ptr) = image.try_read_uint64(data_slot)
                        && raw_ptr >= 0x1000
                        && image
                            .try_read_uint32(raw_ptr)
                            .is_some_and(|raw_idx| raw_idx < 20_000_000)
                    {
                        pointer_votes += 1;
                    }
                }

                // 探测 8 字节内联形态：[type(4B, 1..5), dataIndex(4B)]，
                // 表内不应出现数据指针重定位。
                if let Some(inline_entry) = defs.address.checked_add((i as u64) * 8)
                    && image.try_get_relocation_target(inline_entry).is_none()
                    && inline_entry
                        .checked_add(8)
                        .and_then(|slot| image.try_get_relocation_target(slot))
                        .is_none()
                    && let Some(i_type) = image.try_read_uint32(inline_entry)
                    && (rgctx_type..=rgctx_constrained).contains(&i_type)
                    && let Some(data_slot) = inline_entry.checked_add(4)
                    && let Some(i_data) = image.try_read_uint32(data_slot)
                    && i_data < 20_000_000
                {
                    // 16B 指针形态下偶项 +4 是全 0 填充，奇项 +0 是指针而非 1..5
                    // 类型枚举；非零数据或奇数槽有效即可强确认。
                    if i_data > 0 || i % 2 == 1 {
                        inline_votes += 2;
                    }
                }
            }
        }

        if pointer_votes >= 2 && pointer_votes > inline_votes * 2 {
            return Some(true);
        }
        if inline_votes >= 2 && inline_votes > pointer_votes * 2 {
            return Some(false);
        }
        None
    }

    /// 校验画像的 Il2CppClass 关键字段偏移与 RGCTX 形态是否全部吻合从二进制实测出的指纹。
    pub fn matches_observed_layout(
        layout: Option<&Il2CppRuntimeLayout>,
        observed_cctor: Option<i64>,
        observed_interface_offsets_count: Option<i64>,
        observed_type_hierarchy_depth: Option<i64>,
        profile_rgctx_uses_data_pointer: Option<bool>,
        observed_rgctx_uses_data_pointer: Option<bool>,
    ) -> bool {
        if let (Some(observed), Some(profile)) = (
            observed_rgctx_uses_data_pointer,
            profile_rgctx_uses_data_pointer,
        ) && profile != observed
        {
            return false;
        }

        let Some(layout) = layout else {
            return true;
        };

        if let Some(observed) = observed_cctor
            && let Some(expected) = layout.class_cctor_finished
            && expected != observed
        {
            return false;
        }

        if let Some(observed) = observed_interface_offsets_count
            && let Some(iface) = layout.interface_dispatch
            && iface.interface_offsets_count != observed
        {
            return false;
        }

        if let Some(observed) = observed_type_hierarchy_depth
            && let Some(expected) = layout.type_hierarchy_depth
            && expected != observed
        {
            return false;
        }

        true
    }

    /// 画像里的 cctor / Il2CppClass 偏移 / RGCTX 形态与目标观察到的不符时，在
    /// `profile_path` 所在目录里找全部吻合的最佳画像：优先精确匹配目标 metadata
    /// 版本、正式稳定版（非 alpha/beta）、以及最新 Unity 版本。
    /// 返回应当用的画像与路径；没有更合适的就原样返回。
    pub fn reconcile(
        profile: &SourceProfileBundle,
        profile_path: &Path,
        observed: Option<i64>,
        target_metadata_version: Option<i32>,
        observed_interface_offsets_count: Option<i64>,
        observed_type_hierarchy_depth: Option<i64>,
        observed_rgctx_uses_data_pointer: Option<bool>,
        pointer_size: u64,
    ) -> (SourceProfileBundle, PathBuf, Option<String>) {
        let attached_current = PortableRegistrationLayout::attach_with_pointer_size(profile, pointer_size);
        let current_layout = Il2CppRuntimeLayout::from_profile(Some(&attached_current));
        let current_rgctx_pointer = Self::profile_rgctx_uses_data_pointer(Some(profile));
        let expected = current_layout
            .as_ref()
            .and_then(|layout| layout.class_cctor_finished);
        if Self::matches_observed_layout(
            current_layout.as_ref(),
            observed,
            observed_interface_offsets_count,
            observed_type_hierarchy_depth,
            current_rgctx_pointer,
            observed_rgctx_uses_data_pointer,
        ) {
            return (profile.clone(), profile_path.to_path_buf(), None);
        }

        let note = format!(
            "Profile {} runtime layout (cctor=0x{}, ifaceCnt={}, depth={}, rgctxPtr={}) does not match the observed target (cctor={}, ifaceCnt={}, depth={}, rgctxPtr={}): the profile Unity version does not match the target.",
            profile.unity_version,
            format_hex(expected),
            format_opt_i64(current_layout.as_ref().and_then(|layout| {
                layout
                    .interface_dispatch
                    .map(|iface| iface.interface_offsets_count)
            })),
            format_opt_i64(
                current_layout
                    .as_ref()
                    .and_then(|layout| layout.type_hierarchy_depth)
            ),
            format_opt_bool(current_rgctx_pointer),
            observed
                .map(|value| format!("0x{value:X}"))
                .unwrap_or_else(|| "-".to_owned()),
            format_opt_i64(observed_interface_offsets_count),
            format_opt_i64(observed_type_hierarchy_depth),
            format_opt_bool(observed_rgctx_uses_data_pointer),
        );
        let Some(directory) = absolute(profile_path)
            .parent()
            .map(|path| path.to_path_buf())
        else {
            return (profile.clone(), profile_path.to_path_buf(), Some(note));
        };
        if !directory.is_dir() {
            return (profile.clone(), profile_path.to_path_buf(), Some(note));
        }

        let desired_metadata = target_metadata_version.unwrap_or(profile.metadata_version);
        let full_current = absolute(profile_path);
        let mut matches: Vec<(SourceProfileBundle, PathBuf)> = Vec::new();
        let Ok(entries) = std::fs::read_dir(&directory) else {
            return (profile.clone(), profile_path.to_path_buf(), Some(note));
        };
        for entry in entries.flatten() {
            let candidate_path = entry.path();
            if !candidate_path
                .file_name()
                .map(|name| name.to_string_lossy().ends_with(".profile.json"))
                .unwrap_or(false)
            {
                continue;
            }
            if absolute(&candidate_path) == full_current {
                continue;
            }

            let Ok(text) = std::fs::read_to_string(&candidate_path) else {
                continue;
            };
            let Ok(candidate) = SourceProfileJson::deserialize::<SourceProfileBundle>(&text) else {
                continue;
            };
            if candidate.schema != schemas::BUNDLE
                || !SourceProfileJson::with_content_hash(&candidate)
                    .content_hash
                    .eq_ignore_ascii_case(&candidate.content_hash)
            {
                continue;
            }

            let attached_candidate =
                PortableRegistrationLayout::attach_with_pointer_size(&candidate, pointer_size);
            let layout = Il2CppRuntimeLayout::from_profile(Some(&attached_candidate));
            if !Self::matches_observed_layout(
                layout.as_ref(),
                observed,
                observed_interface_offsets_count,
                observed_type_hierarchy_depth,
                Self::profile_rgctx_uses_data_pointer(Some(&attached_candidate)),
                observed_rgctx_uses_data_pointer,
            ) {
                continue;
            }

            // 仅接受相同 metadata 版本或相邻兼容代际（例如 v29/v31 同属 2022.3 布局）的候选。
            if candidate.metadata_version != desired_metadata
                && candidate.metadata_version != profile.metadata_version
                && (candidate.metadata_version - desired_metadata).abs() > 2
            {
                continue;
            }

            matches.push((candidate, candidate_path));
        }

        if !matches.is_empty() {
            matches.sort_by(|left, right| {
                (right.0.metadata_version == desired_metadata)
                    .cmp(&(left.0.metadata_version == desired_metadata))
                    .then_with(|| {
                        UnityVersionComparer::is_stable_release(Some(&right.0.unity_version)).cmp(
                            &UnityVersionComparer::is_stable_release(Some(&left.0.unity_version)),
                        )
                    })
                    .then_with(|| {
                        (left.0.metadata_version - desired_metadata)
                            .abs()
                            .cmp(&(right.0.metadata_version - desired_metadata).abs())
                    })
                    .then_with(|| {
                        UnityVersionComparer::compare(
                            Some(&right.0.unity_version),
                            Some(&left.0.unity_version),
                        )
                    })
            });
            let (best_profile, best_path) = matches.into_iter().next().expect("non-empty checked");
            return (
                best_profile.clone(),
                best_path,
                Some(format!(
                    "{note} 改用同目录里吻合的 {} 画像。",
                    best_profile.unity_version
                )),
            );
        }

        (
            profile.clone(),
            profile_path.to_path_buf(),
            Some(format!("{note} 同目录里没有吻合的画像，照原样用。")),
        )
    }
}

/// C# `image.TryReadUInt32(start + count * 4, out word)` 循环读前
/// `WordsPerMethod` 个字，返回缓冲与实际读到的字数。
fn read_words(image: &ElfImage, start: u64) -> ([u32; WORDS_PER_METHOD], usize) {
    let mut words = [0u32; WORDS_PER_METHOD];
    let mut count = 0usize;
    while count < WORDS_PER_METHOD {
        let address = start.wrapping_add((count as u64) * 4);
        match image.try_read_uint32(address) {
            Some(word) => {
                words[count] = word;
                count += 1;
            }
            None => break,
        }
    }
    (words, count)
}

/// C# `votes.MaxBy(pair => pair.Value)`（LINQ 取首个最大值）+ `>= MinimumVotes`。
fn best_vote(votes: &IndexMap<i64, i32>) -> Option<i64> {
    let mut best: Option<(i64, i32)> = None;
    for (&key, &value) in votes {
        match best {
            Some((_, best_value)) if value <= best_value => {}
            _ => best = Some((key, value)),
        }
    }
    match best {
        Some((key, value)) if value >= MINIMUM_VOTES => Some(key),
        _ => None,
    }
}

/// 跟一条无条件 `b target`（可带 1–2 条前导提示）；目标须落在可执行段内。
/// 见模块头 NOTE(port)：本地复刻 `HelperSymbolBinder` 的算法。
fn try_follow_unconditional_branch(image: &ElfImage, address: u64) -> Option<u64> {
    if image.machine != ElfMachine::AArch64 {
        return None;
    }
    let mut cursor = address;
    let mut instruction: u32 = 0;
    for _skip in 0..3 {
        instruction = image.try_read_uint32(cursor)?;
        if is_prologue_hint_word(instruction) {
            cursor = cursor.wrapping_add(4);
            continue;
        }
        break;
    }
    if instruction >> 26 != 0b000101 {
        return None;
    }
    let mut imm26 = (instruction & 0x03FF_FFFF) as i32;
    if imm26 & (1 << 25) != 0 {
        imm26 |= 0xFC00_0000u32 as i32;
    }
    let destination = cursor.wrapping_add((imm26 as i64 * 4) as u64);
    if !image
        .load_segments
        .iter()
        .any(|segment| segment.is_executable() && segment.contains_memory_address(destination))
    {
        return None;
    }
    Some(destination)
}

fn is_prologue_hint_word(word: u32) -> bool {
    word == 0xD503_201F // nop
        || (word & 0xFFFF_FF3F) == 0xD503_241F // bti / bti c / bti j / bti jc
        || word == 0xD503_233F // paciasp
        || word == 0xD503_237F // pacibsp
}

fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// C# 字符串插值对 `long?` 的格式化：`null` → 空串。
fn format_opt_i64(value: Option<i64>) -> String {
    value.map(|number| number.to_string()).unwrap_or_default()
}

/// C# `0x{expected:X}` 对 `long?` 的格式化：`null` → 空串（仅剩 `0x`）。
fn format_hex(value: Option<i64>) -> String {
    value
        .map(|number| format!("{number:X}"))
        .unwrap_or_default()
}

/// C# 字符串插值对 `bool?` 的格式化：`null` → 空串，`True`/`False` 原样大写。
fn format_opt_bool(value: Option<bool>) -> String {
    match value {
        Some(true) => "True".to_owned(),
        Some(false) => "False".to_owned(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles::source_profile_models::{
        AdjacentChangeProfile, HelperProfile, LayoutProfile, MetadataProfile, RegistrationProfile,
    };

    fn bundle(unity_version: &str, metadata_version: i32) -> SourceProfileBundle {
        SourceProfileBundle {
            schema: schemas::BUNDLE.to_owned(),
            unity_version: unity_version.to_owned(),
            metadata_version,
            source_hash: String::new(),
            layout: LayoutProfile {
                header_paths: Vec::new(),
                structs: Vec::new(),
            },
            metadata: MetadataProfile {
                version_source_path: String::new(),
                header_name: String::new(),
                header_path: String::new(),
                header_fields: Vec::new(),
                sections: Vec::new(),
            },
            registration: RegistrationProfile {
                header_paths: Vec::new(),
                structs: Vec::new(),
            },
            helper: HelperProfile {
                codegen_epoch: String::new(),
                header_paths: Vec::new(),
                helpers: Vec::new(),
                vm_implementations: Vec::new(),
            },
            changes: AdjacentChangeProfile {
                previous_unity_version: None,
                next_unity_version: None,
                introduced: Vec::new(),
                removed: Vec::new(),
            },
            content_hash: String::new(),
            compiled_layouts: Default::default(),
        }
    }

    #[test]
    fn matches_without_layout_is_true_except_rgctx_mismatch() {
        assert!(ProfileFingerprint::matches_observed_layout(
            None,
            Some(0xE0),
            None,
            None,
            None,
            None
        ));
        assert!(!ProfileFingerprint::matches_observed_layout(
            None,
            None,
            None,
            None,
            Some(true),
            Some(false)
        ));
    }

    #[test]
    fn rgctx_pointer_false_for_inline_struct() {
        use crate::profiles::source_profile_models::{CppFieldProfile, CppStructProfile};
        let mut bundle = bundle("2020.3.49", 27);
        bundle.registration.structs.push(CppStructProfile {
            name: "Il2CppRGCTXDefinition".to_owned(),
            source_path: "il2cpp-runtime-metadata.h".to_owned(),
            fields: vec![CppFieldProfile {
                ordinal: 1,
                name: "data".to_owned(),
                r#type: "Il2CppRGCTXDefinitionData".to_owned(),
                declaration: "Il2CppRGCTXDefinitionData data;".to_owned(),
                array_extent: None,
                bit_width: None,
                union_group: None,
                nested_fields: None,
            }],
            base_type: None,
        });
        assert_eq!(
            ProfileFingerprint::profile_rgctx_uses_data_pointer(Some(&bundle)),
            Some(false)
        );
        assert_eq!(
            ProfileFingerprint::profile_rgctx_uses_data_pointer(None),
            None
        );
    }

    #[test]
    fn reconcile_keeps_profile_when_layout_matches() {
        let bundle = bundle("2022.3.62", 29);
        let (profile, path, note) = ProfileFingerprint::reconcile(
            &bundle,
            Path::new("profiles/2022.3.62.profile.json"),
            Some(0xE0),
            None,
            None,
            None,
            None,
            8,
        );
        assert_eq!(profile.unity_version, "2022.3.62");
        assert_eq!(path, Path::new("profiles/2022.3.62.profile.json"));
        assert!(note.is_none());
    }
}
