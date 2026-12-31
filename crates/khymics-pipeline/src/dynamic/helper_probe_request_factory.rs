//! Port of `Khymics.Decompiler/Dynamic/HelperProbeRequestFactory.cs` (225 lines):
//! 由 codegen helper 的 C 签名派生探针模板，并按 Z/L/B/H 四个用例为 helper
//! 生成携带 sentinel 对象链的 `ProbeRequest`。
//!
//! NOTE(port) — 已落盘兄弟/上层签名（按签名调用，未做本地镜像）：
//! - `khymics_frontend::profiles::CodegenHelperProfile`（字段 `name`、
//!   `declaration: String`）。
//! - `crate::dynamic::probe_models`：`ProbeCase`（`Display` 输出 `Z/L/B/H`）、
//!   `ProbeSegment`（`effective_size(&self) -> u64`）、
//!   `SentinelSlot::new4(name, address, size, initial_data)`（`Writable=true`
//!   默认形态）、`ProbeRegisterValue::new(name, value)`、
//!   `ProbeRequest::create(entry_address, abi, case, segments: Vec<_>,
//!   sentinels: Option<Vec<_>>, registers: Option<Vec<_>>, image_hash,
//!   profile_hash, arm32_thumb)`。
//! - `crate::dynamic::probe_corpus::ProbeCorpus`：
//!   `scalar(ProbeCase, i32, i32) -> Result<u64, String>` 与
//!   `sentinel_bytes(ProbeCase, i32) -> Result<Vec<u8>, String>`——
//!   C# 的 `ArgumentOutOfRangeException` 抛点在此以携带同一消息的 panic
//!   对应（参数由模板/工厂内部保证合法，见模块头先例约定）。
//! - `Enum.GetValues<ProbeCase>()` 的声明序 Z/L/B/H 由本地常量数组复刻。
//!
//! NOTE(port) — 参数名正则 `[GeneratedRegex(@"(?<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$")]`
//! 在本 crate 无 regex 依赖下手工扫描（与
//! `benchmarking::script_signature_type_model::parse_parameter` 的先例同形）：
//! 自左向右逐个标识符起点尝试贪心标识符 + 可选 `[...]` + 尾随空白至串尾，
//! 首个成功者即正则的最左匹配（标识符后字符集与 `\s`/`[` 不交，回溯无增益）。
//! `create` 的 `IEnumerable<ProbeSegment>` 落为 `&[ProbeSegment]`
//! （每用例克隆一份，`ProbeSegment: Clone` 已落盘）；
//! `ArgumentNullException.ThrowIfNull(template)` 在引用参数下无对应形态。

use khymics_core::model::{TargetAbi, TargetArchitecture, TargetEndianness};
use khymics_frontend::profiles::CodegenHelperProfile;

use crate::dynamic::probe_corpus::ProbeCorpus;
use crate::dynamic::probe_models::{
    ProbeCase, ProbeRegisterValue, ProbeRequest, ProbeSegment, SentinelSlot,
};

/// C# `Enum.GetValues<ProbeCase>()`：声明序 Z/L/B/H。
const PROBE_CASES: [ProbeCase; 4] = [ProbeCase::Z, ProbeCase::L, ProbeCase::B, ProbeCase::H];

/// C# `public sealed record HelperProbeParameter(string Name, bool IsPointer,
/// int PointerDepth, int ScalarWidth)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HelperProbeParameter {
    pub name: String,
    pub is_pointer: bool,
    pub pointer_depth: i32,
    pub scalar_width: i32,
}

impl HelperProbeParameter {
    pub fn new(
        name: impl Into<String>,
        is_pointer: bool,
        pointer_depth: i32,
        scalar_width: i32,
    ) -> Self {
        Self {
            name: name.into(),
            is_pointer,
            pointer_depth,
            scalar_width,
        }
    }
}

/// C# `public sealed record HelperProbeTemplate(string HelperName,
/// ImmutableArray<HelperProbeParameter> Parameters, int MinimalObjectSize = 64)`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HelperProbeTemplate {
    pub helper_name: String,
    pub parameters: Vec<HelperProbeParameter>,
    pub minimal_object_size: i32,
}

impl HelperProbeTemplate {
    /// C# 两参构造点（`MinimalObjectSize = 64` 默认值形态）。
    pub fn new(helper_name: impl Into<String>, parameters: Vec<HelperProbeParameter>) -> Self {
        Self {
            helper_name: helper_name.into(),
            parameters,
            minimal_object_size: 64,
        }
    }
}

/// C# `public static partial class HelperProbeTemplateFactory`。
pub struct HelperProbeTemplateFactory;

impl HelperProbeTemplateFactory {
    /// C# `public static HelperProbeTemplate FromProfile(CodegenHelperProfile helper)`：
    /// 取声明首个 `(` 与末个 `)` 之间的参数列表，逐项拆分模板参数。
    pub fn from_profile(helper: &CodegenHelperProfile) -> HelperProbeTemplate {
        let declaration = &helper.declaration;
        let open = declaration.find('(');
        let close = declaration.rfind(')');
        let mut parameters = Vec::new();
        if let (Some(open), Some(close)) = (open, close) {
            if close > open {
                let items = split_parameters(&declaration[open + 1..close]);
                for (index, item) in items.iter().enumerate() {
                    let text = item.trim();
                    if text.is_empty() || text == "void" || text == "..." {
                        continue;
                    }

                    let pointer_depth =
                        text.chars().filter(|character| *character == '*').count() as i32;
                    let name = parameter_name(text).unwrap_or_else(|| format!("arg{index}"));
                    parameters.push(HelperProbeParameter::new(
                        name,
                        pointer_depth > 0,
                        pointer_depth,
                        scalar_width(text),
                    ));
                }
            }
        }

        HelperProbeTemplate::new(helper.name.clone(), parameters)
    }
}

/// C# `public sealed class HelperProbeRequestFactory(
/// ulong sentinelBase = 0x0000_0060_0000_0000)`。
pub struct HelperProbeRequestFactory {
    sentinel_base: u64,
}

impl HelperProbeRequestFactory {
    /// C# 默认 sentinel 基址 `0x0000_0060_0000_0000`。
    pub const DEFAULT_SENTINEL_BASE: u64 = 0x0000_0060_0000_0000;

    /// C# 主构造形态（显式 sentinel 基址）。
    pub fn new(sentinel_base: u64) -> Self {
        Self { sentinel_base }
    }

    /// C# `sentinelBase` 默认参数形态。
    pub fn with_default_sentinel_base() -> Self {
        Self::new(Self::DEFAULT_SENTINEL_BASE)
    }

    /// C# `public ImmutableArray<ProbeRequest> Create(...)`：
    /// 对每个探针用例（声明序）独立生成一份请求。
    pub fn create(
        &self,
        template: &HelperProbeTemplate,
        entry_address: u64,
        abi: &TargetAbi,
        segments: &[ProbeSegment],
        image_hash: &str,
        profile_hash: &str,
    ) -> Vec<ProbeRequest> {
        PROBE_CASES
            .iter()
            .map(|&probe_case| {
                self.create_case(
                    template,
                    entry_address,
                    abi,
                    segments,
                    image_hash,
                    profile_hash,
                    probe_case,
                )
            })
            .collect()
    }

    /// C# 私有 `CreateCase(...)`。
    fn create_case(
        &self,
        template: &HelperProbeTemplate,
        entry_address: u64,
        abi: &TargetAbi,
        segments: &[ProbeSegment],
        image_hash: &str,
        profile_hash: &str,
        probe_case: ProbeCase,
    ) -> ProbeRequest {
        let mut sentinels: Vec<SentinelSlot> = Vec::new();
        let mut registers: Vec<ProbeRegisterValue> = Vec::new();
        let stride_seed = i64::from(
            template
                .minimal_object_size
                .max(abi.pointer_size.wrapping_mul(2)),
        );
        let stride =
            align_up(u64::try_from(stride_seed).expect("探针步长溢出（C# checked 转换溢出）。"));
        let parameter_count = (template.parameters.len() as u64).max(1);
        let required_size = parameter_count
            .checked_mul(stride)
            .and_then(|size| size.checked_mul(8))
            .expect("sentinel 地址空间大小溢出（C# checked 溢出）。");
        let sentinel_base = self.find_free(segments, required_size);
        let register_limit: usize = if abi.architecture == TargetArchitecture::Arm64 {
            8
        } else {
            4
        };
        for index in 0..template.parameters.len().min(register_limit) {
            let parameter = &template.parameters[index];
            let register = if abi.architecture == TargetArchitecture::Arm64 {
                format!("x{index}")
            } else {
                format!("r{index}")
            };
            if !parameter.is_pointer || probe_case == ProbeCase::Z {
                // C# `ProbeCorpus.Scalar` 的越界抛点（`ScalarWidth` 由工厂
                // 保证为 8/16/32/64；手工构造模板时越界在此 panic）。
                let scalar = ProbeCorpus::scalar(probe_case, index as i32, parameter.scalar_width)
                    .unwrap_or_else(|message| panic!("{message}"));
                registers.push(ProbeRegisterValue::new(register, scalar));
                continue;
            }

            let object_address = (index as u64)
                .checked_mul(stride)
                .and_then(|offset| offset.checked_mul(4))
                .and_then(|offset| sentinel_base.checked_add(offset))
                .expect("sentinel 对象地址溢出（C# checked 溢出）。");
            let depth = parameter.pointer_depth.max(1);
            let mut current = object_address;
            for level in 0..depth {
                // C# `ProbeCorpus.SentinelBytes` 的越界抛点
                // （`MinimalObjectSize <= 0` 时在原抛点 panic）。
                let mut data =
                    ProbeCorpus::sentinel_bytes(probe_case, template.minimal_object_size)
                        .unwrap_or_else(|message| panic!("{message}"));
                if probe_case == ProbeCase::B {
                    let flip_index = (level as usize).min(data.len() - 1);
                    data[flip_index] ^= 1;
                }

                if level + 1 < depth {
                    let next = object_address
                        .checked_add((level + 1) as u64 * stride)
                        .expect("sentinel 链地址溢出（C# checked 溢出）。");
                    write_pointer(&mut data, next, abi);
                } else if probe_case == ProbeCase::H {
                    write_pointer(&mut data, object_address, abi);
                }

                sentinels.push(SentinelSlot::new4(
                    format!("{}.{}.p{level}", template.helper_name, parameter.name),
                    current,
                    data.len() as i32,
                    data,
                ));
                current = object_address
                    .checked_add((level + 1) as u64 * stride)
                    .expect("sentinel 链地址溢出（C# checked 溢出）。");
            }

            registers.push(ProbeRegisterValue::new(register, object_address));
        }

        ProbeRequest::create(
            entry_address,
            abi.clone(),
            probe_case,
            segments.to_vec(),
            Some(sentinels),
            Some(registers),
            image_hash,
            profile_hash,
            false,
        )
    }

    /// C# 私有 `FindFree(ImmutableArray<ProbeSegment> segments, ulong size)`。
    fn find_free(&self, segments: &[ProbeSegment], size: u64) -> u64 {
        let mut candidate = align_up(self.sentinel_base);
        for _attempt in 0..4096 {
            let end = candidate
                .checked_add(size)
                .expect("候选 sentinel 范围结束溢出（C# checked 溢出）。");
            if segments.iter().all(|segment| {
                end <= segment.address
                    || candidate
                        >= segment
                            .address
                            .checked_add(segment.effective_size())
                            .expect("段范围结束溢出（C# checked 溢出）。")
            }) {
                return candidate;
            }

            candidate = candidate
                .checked_add(size)
                .and_then(|next| next.checked_add(0x1000))
                .expect("候选 sentinel 范围溢出（C# checked 溢出）。");
        }

        panic!("无法为 helper 探针分配 sentinel 地址空间。");
    }
}

impl Default for HelperProbeRequestFactory {
    fn default() -> Self {
        Self::with_default_sentinel_base()
    }
}

/// C# 私有 `SplitParameters`：按 `(`/`<` 深度切分逗号（深度语义原样，
/// 含 `)`/`>` 使深度变负的畸形声明形态）。
fn split_parameters(text: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut start = 0usize;
    let mut depth: i32 = 0;
    for (index, character) in text.char_indices() {
        depth += match character {
            '(' | '<' => 1,
            ')' | '>' => -1,
            _ => 0,
        };
        if character == ',' && depth == 0 {
            result.push(text[start..index].to_string());
            start = index + 1;
        }
    }

    result.push(text[start..].to_string());
    result
}

/// C# 私有 `ScalarWidth`：按声明文本（不区分大小写）包含关系定宽。
fn scalar_width(declaration: &str) -> i32 {
    let lowered = declaration.to_lowercase();
    if lowered.contains("int8") || lowered.contains("char") {
        8
    } else if lowered.contains("int16") || lowered.contains("short") {
        16
    } else if lowered.contains("int64") || lowered.contains("long long") {
        64
    } else {
        32
    }
}

/// C# `[GeneratedRegex(@"(?<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*$")]`
/// 的手工等价扫描：返回最左匹配的 `name` 组。
fn parameter_name(text: &str) -> Option<String> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for start in 0..chars.len() {
        let first = chars[start].1;
        if !(first.is_ascii_alphabetic() || first == '_') {
            continue;
        }

        let mut end = start + 1;
        while end < chars.len() {
            let character = chars[end].1;
            if character.is_ascii_alphanumeric() || character == '_' {
                end += 1;
            } else {
                break;
            }
        }

        let mut cursor = end;
        while cursor < chars.len() && chars[cursor].1.is_whitespace() {
            cursor += 1;
        }
        if cursor < chars.len() && chars[cursor].1 == '[' {
            let mut probe = cursor + 1;
            let mut closed = false;
            while probe < chars.len() {
                if chars[probe].1 == ']' {
                    closed = true;
                    break;
                }
                probe += 1;
            }
            if closed {
                cursor = probe + 1;
            } else {
                // 可选组回退为空后 `\s*$` 必然失配于 `[`，本起点无匹配。
                continue;
            }
        }
        while cursor < chars.len() && chars[cursor].1.is_whitespace() {
            cursor += 1;
        }
        if cursor == chars.len() {
            let name_start = chars[start].0;
            let name_end = chars[end - 1].0 + chars[end - 1].1.len_utf8();
            return Some(text[name_start..name_end].to_string());
        }
    }

    None
}

/// C# 私有静态 `WritePointer(byte[] destination, ulong value, TargetAbi abi)`。
fn write_pointer(destination: &mut [u8], value: u64, abi: &TargetAbi) {
    let width = abi.pointer_size;
    for index in 0..width {
        if index as usize >= destination.len() {
            break;
        }
        let source_index = if abi.endianness == TargetEndianness::Little {
            index
        } else {
            width - index - 1
        };
        destination[index as usize] =
            value.wrapping_shr((source_index as u32).wrapping_mul(8)) as u8;
    }
}

/// C# 私有静态 `AlignUp(ulong value) => checked((value + 0xFFF) & ~0xFFFUL)`。
fn align_up(value: u64) -> u64 {
    value
        .checked_add(0xFFF)
        .expect("sentinel 地址对齐溢出（C# checked 溢出）。")
        & !0xFFF
}
