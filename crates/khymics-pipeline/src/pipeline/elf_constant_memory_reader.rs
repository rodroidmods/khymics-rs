//! Port of `Khymics.Decompiler/Pipeline/ElfConstantMemoryReader.cs` (75 lines).
//!
//! 按虚拟地址从当前 ELF 读 rodata。读不到就返回 false，折叠层保持 `load.unknown`。
//!
//! Wiring (deferred NOTE(port) in `layered_benchmark_runner.rs`): the session
//! installs `resolvers.constants = ElfConstantMemoryReader::new(image)` where
//! `image: Arc<ElfImage>` and `constants` is
//! `SemanticResolverSet.constants: Option<Arc<dyn IConstantMemoryReader>>`
//! (`khymics_passes::semantics::semantic_resolvers`). This type is exactly
//! that `new(Arc<ElfImage>)` shape.

use std::sync::Arc;

use khymics_frontend::binary::elf_image::ElfImage;
use khymics_passes::semantics::semantic_resolvers::IConstantMemoryReader;

/// 按虚拟地址从当前 ELF 读 rodata（C# `ElfConstantMemoryReader(ElfImage)`）。
pub struct ElfConstantMemoryReader {
    image: Arc<ElfImage>,
    /// 镜像里第一个装载进内存的节的起点：它前面是 ELF 头和程序头表，不是程序的数据。
    /// 第一个装载段从文件偏移 0 映起，那一段「读得到」，但没有哪条指令经数据指针去读它——
    /// 落在这里的「地址」其实是空指针 / 小整数。没有节表的镜像量不出，为 0（不设限）。
    first_data: u64,
}

/// SHF_ALLOC。
const ALLOCATED: u64 = 0x2;

impl ElfConstantMemoryReader {
    pub fn new(image: Arc<ElfImage>) -> Self {
        let first_data = image
            .sections
            .iter()
            .filter(|section| section.address != 0 && (section.flags & ALLOCATED) != 0)
            .map(|section| section.address)
            .min()
            .unwrap_or(0);
        Self { image, first_data }
    }

    /// 镜像里第一个装载节的地址（C# `_firstData`）。
    pub fn first_data(&self) -> u64 {
        self.first_data
    }

    /// 镜像引用（测试与接线用）。
    pub fn image(&self) -> &Arc<ElfImage> {
        &self.image
    }
}

impl IConstantMemoryReader for ElfConstantMemoryReader {
    /// C# `TryRead(address, size, out data)`：`size <= 0`、地址落在第一个装载节之前、
    /// 或镜像读不出整段时返回 `None`。
    fn try_read(&self, address: u64, size: i32) -> Option<Vec<u8>> {
        if size <= 0 || address < self.first_data {
            return None;
        }
        let bytes = self.image.read_bytes(address, size).ok()?;
        if bytes.len() != size as usize {
            return None;
        }
        Some(bytes.to_vec())
    }

    fn try_read_u32(&self, address: u64) -> Option<u32> {
        if address < self.first_data {
            return None;
        }
        self.image.try_read_uint32(address)
    }

    fn is_read_only(&self, address: u64, size: i32) -> bool {
        if !(size > 0 && address >= self.first_data) {
            return false;
        }
        let last = address.wrapping_add(size as u64).wrapping_sub(1);
        let in_load = self.image.load_segments.iter().any(|segment| {
            !segment.is_writable()
                && segment.contains_file_address(address)
                && segment.contains_file_address(last)
        });
        let in_relro = self.image.relro_segment.as_ref().is_some_and(|relro| {
            relro.contains_file_address(address) && relro.contains_file_address(last)
        });
        in_load || in_relro
    }

    fn try_read_pointer(&self, address: u64) -> Option<u64> {
        // 有重定位项的格按重定位算（RELATIVE 的 addend 就是目标地址）；没有的按文件原文读。
        if let Some(target) = self.image.try_get_relocation_target(address) {
            return Some(target);
        }
        let bytes = self.try_read(address, 8)?;
        if bytes.len() < 8 {
            return None;
        }
        Some(u64::from_le_bytes(bytes[..8].try_into().ok()?))
    }
}
