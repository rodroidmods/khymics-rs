//! Port of `Khymics.Decompiler/Disassembly/ExceptionRegionProvider.cs`.
//!
//! 按函数入口提供异常调用点区间。区间来自 `.gcc_except_table`，是目标自带的事实，
//! 不做任何推断；查不到就返回空，调用方据此保持"无异常边"的现状。

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::binary::eh_frame_models::EhFrameFde;
use crate::binary::eh_frame_reader::EhFrameReader;
use crate::binary::elf_image::ElfImage;
use crate::binary::lsda_reader::LsdaCallSite;

/// `interface IExceptionRegionProvider`.
pub trait IExceptionRegionProvider: Send + Sync {
    /// `bool TryGetRegions(ulong, out ImmutableArray<LsdaCallSite>)`: `None` is the
    /// `false` result (the C# result is `true` exactly when the array is non-empty).
    fn try_get_regions(&self, entry_address: u64) -> Option<Vec<LsdaCallSite>>;

    /// 返回未合并的原始 LSDA 调用点表（含 `LandingPad == 0` 条目），供 CFG 按真实
    /// 指令流精确连边并避开 nounwind 间隙。
    fn try_get_raw_regions(&self, entry_address: u64) -> Option<Vec<LsdaCallSite>> {
        self.try_get_regions(entry_address)
    }
}

/// `sealed class EhFrameExceptionRegionProvider`.
///
/// 从 `.eh_frame` 的 FDE 找到函数的 LSDA 指针，再解出调用点表。按入口地址缓存，
/// 因为同一个方法会被反复分析。
pub struct EhFrameExceptionRegionProvider {
    image: Arc<ElfImage>,
    fdes_by_start: HashMap<u64, EhFrameFde>,
    cache: Mutex<HashMap<u64, Vec<LsdaCallSite>>>,
    raw_cache: Mutex<HashMap<u64, Vec<LsdaCallSite>>>,
}

impl EhFrameExceptionRegionProvider {
    fn new(image: Arc<ElfImage>, fdes_by_start: HashMap<u64, EhFrameFde>) -> Self {
        Self {
            image,
            fdes_by_start,
            cache: Mutex::new(HashMap::new()),
            raw_cache: Mutex::new(HashMap::new()),
        }
    }

    /// 带 LSDA 指针的 FDE 数量，用于对账。
    pub fn functions_with_exception_data(&self) -> usize {
        self.fdes_by_start.len()
    }

    /// C# `Create(ElfImage image)`.
    ///
    /// 去节表（section-stripped）ELF 或 LSDA 合并进 `.rodata` 的二进制没有
    /// `.gcc_except_table` 节，但 `EhFrameReader` 支持 `PT_GNU_EH_FRAME` 且
    /// `LsdaReader` 支持 `PT_LOAD` 回退——绝不能按节名短路丢弃全部 EH！
    pub fn create(image: impl Into<Arc<ElfImage>>) -> Self {
        let image: Arc<ElfImage> = image.into();
        // `Parse` 失败在 C# 里会抛出；这里退化为空表（见 port-manifest 风险）。
        let fdes = match EhFrameReader::parse(&image) {
            Ok(parsed) => parsed.fdes,
            Err(_) => Vec::new(),
        };

        // 同一起始地址重复出现时保留首个，避免歧义边。
        let mut fdes_by_start: HashMap<u64, EhFrameFde> = HashMap::new();
        for fde in fdes {
            if fde.lsda_address.is_some() {
                fdes_by_start.entry(fde.start_address).or_insert(fde);
            }
        }

        Self::new(image, fdes_by_start)
    }

    fn resolve_raw(&self, entry_address: u64) -> Vec<LsdaCallSite> {
        let Some(fde) = self.fdes_by_start.get(&entry_address) else {
            return Vec::new();
        };

        let Some(lsda_address) = fde.lsda_address else {
            return Vec::new();
        };

        let Ok(end_address) = fde.end_address() else {
            return Vec::new();
        };

        match EhFrameReader::try_read_lsda(
            &self.image,
            lsda_address,
            fde.start_address,
            end_address,
        ) {
            Some(table) => table.call_sites,
            None => Vec::new(),
        }
    }

    /// `Resolve`: 先取原始表（并回填 `_rawCache`），再合并。
    fn resolve(&self, entry_address: u64) -> Vec<LsdaCallSite> {
        let raw = self.raw_regions_locked(entry_address);
        if raw.is_empty() {
            Vec::new()
        } else {
            Self::coalesce(&raw)
        }
    }

    fn raw_regions_locked(&self, entry_address: u64) -> Vec<LsdaCallSite> {
        let mut raw_cache = self
            .raw_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = raw_cache.get(&entry_address) {
            return cached.clone();
        }

        let resolved = self.resolve_raw(entry_address);
        raw_cache.insert(entry_address, resolved.clone());
        resolved
    }

    /// 把指向同一落地点的相邻调用点并成一个区间。
    ///
    /// LSDA 的调用点表是按「可能抛异常的调用」切分的：源码里一个 `try` 块含 N 个调用，
    /// 表里就有 N 条，落地点相同。不合并的话每个调用点各自成一个 try 块，结构化只能在
    /// 它们之间用 goto 缝起来——`foreach` 那种 `try/finally` 尤其明显，循环体会被切碎。
    ///
    /// 表按地址排序，所以「列表上相邻」就意味着两条之间没有别的调用点。但若两区间之间
    /// 存在 `forbidden_gap_addresses`（例如未出现在调用点表中的 `nounwind` 调用，
    /// 或某落地点的非入口体指令），绝不能跨间隙合并，否则会给不抛调用或落地点体平添
    /// 虚假异常边。落地点为 0 的条目（会抛、但不在任何 try 里的调用）同样隔在中间阻止合并。
    /// 落地点或动作不同不能并——那是两个不同的 handler；区间重叠也不能并——那是嵌套。
    pub fn coalesce(sites: &[LsdaCallSite]) -> Vec<LsdaCallSite> {
        Self::coalesce_with_forbidden(sites, None)
    }

    pub fn coalesce_with_forbidden(
        sites: &[LsdaCallSite],
        forbidden_gap_addresses: Option<&HashSet<u64>>,
    ) -> Vec<LsdaCallSite> {
        if sites.len() < 2 {
            return sites
                .iter()
                .filter(|site| site.landing_pad != 0)
                .cloned()
                .collect();
        }

        let mut ordered = sites.to_vec();
        ordered.sort_by_key(|site| site.start);

        let landing_pads: HashSet<u64> = ordered
            .iter()
            .filter(|site| site.landing_pad != 0)
            .map(|site| site.landing_pad)
            .collect();

        let mut merged = Vec::with_capacity(ordered.len());
        let mut current = ordered[0].clone();
        for next in &ordered[1..] {
            let Some(current_end) = site_end(&current) else {
                // C# 的 checked 加法在这里会抛；无法确定边界时不合并。
                merged.push(current);
                current = next.clone();
                continue;
            };

            let swallows_landing_pad = next.start > current_end
                && landing_pads
                    .iter()
                    .any(|&pad| pad >= current_end && pad < next.start);
            let swallows_forbidden = next.start > current_end
                && forbidden_gap_addresses.is_some_and(|addresses| {
                    addresses
                        .iter()
                        .any(|&addr| addr >= current_end && addr < next.start)
                });

            if current.landing_pad != 0
                && next.landing_pad == current.landing_pad
                && next.action_offset == current.action_offset
                && next.start >= current_end
                && !swallows_landing_pad
                && !swallows_forbidden
            {
                if let Some(next_end) = site_end(next) {
                    // C# `checked(next.End - current.Start)`.
                    if let Some(length) = next_end.checked_sub(current.start) {
                        current.length = length;
                    }
                }

                continue;
            }

            merged.push(current);
            current = next.clone();
        }

        merged.push(current);
        merged.retain(|site| site.landing_pad != 0);
        merged
    }
}

/// C# `LsdaCallSite.End` (`checked(Start + Length)`); `None` on overflow.
fn site_end(site: &LsdaCallSite) -> Option<u64> {
    site.start.checked_add(site.length)
}

impl IExceptionRegionProvider for EhFrameExceptionRegionProvider {
    fn try_get_regions(&self, entry_address: u64) -> Option<Vec<LsdaCallSite>> {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if let Some(cached) = cache.get(&entry_address) {
            return (!cached.is_empty()).then(|| cached.clone());
        }

        let resolved = self.resolve(entry_address);
        cache.insert(entry_address, resolved.clone());
        (!resolved.is_empty()).then_some(resolved)
    }

    fn try_get_raw_regions(&self, entry_address: u64) -> Option<Vec<LsdaCallSite>> {
        let resolved = self.raw_regions_locked(entry_address);
        (!resolved.is_empty()).then_some(resolved)
    }
}
