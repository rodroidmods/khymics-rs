//! Port of `Khymics.Decompiler/Dynamic/InterpreterMemory.cs` (182 lines):
//! 解释器内存——按页范围的稀疏字节存储，支持段/sentinel 初始化、
//! 栈分配与（预算受控的）零填未映射页合成。
//!
//! NOTE(port) — 预算守卫所有权接缝：C# 中 `InterpreterMemory` 与
//! `MachineExecutionContext` 共享同一个 `ProbeBudgetGuard` 引用。Rust 侧
//! `MachineExecutionContext`（兄弟文件 `machine_execution_context`）按值持有
//! 守卫、解释器在构造后也按值持有本内存，故本类型不持有守卫，改为每个入口
//! 以 `&mut ProbeBudgetGuard` 参数接收（与兄弟文件
//! `machine_ir_interpreter` 假定的构造签名一致）：
//! - `InterpreterMemory::new(request: &ProbeRequest, config: &ProbeConfig,
//!   budget: &mut ProbeBudgetGuard) -> Self`
//! - `fn try_read(&mut self, budget: &mut ProbeBudgetGuard, address: u64,
//!   size: i32) -> Option<u64>`（C# `TryRead(ulong, int, out ulong)` 的
//!   `Option` 形态）
//! - `fn try_write(&mut self, budget: &mut ProbeBudgetGuard, address: u64,
//!   size: i32, value: u64) -> bool`
//!
//! NOTE(port) — C# 抛错面：`AddRange` 的 `"内存区域大小无效。"` 与
//! `FindFree` 的 `"无法为解释器分配隔离栈。"` 按原抛点 panic（文案一致）；
//! `checked((ulong)slot.Size)` / `checked((ulong)config.StackSizeBytes)`
//! 的负值溢出以带中文说明的 `expect` panic 对应 C# `OverflowException`
//! （与 `probe_models::SentinelSlot::contains` 的先例同形）。
//! `ReserveMemory` 失败时 C# 静默跳过该范围（不加范围、不写字节），原样保留。

use std::collections::HashMap;

use khymics_core::model::{TargetEndianness, try_add_uint64};

use crate::dynamic::probe_budget_guard::ProbeBudgetGuard;
use crate::dynamic::probe_models::{ProbeConfig, ProbeMemoryPermissions, ProbeRequest, StopReason};

/// C# `private const ulong PageSize = 4096`。
const PAGE_SIZE: u64 = 4096;

/// C# `private sealed record MemoryRange(ulong Start, ulong End, bool Writable)`。
struct MemoryRange {
    start: u64,
    end: u64,
    writable: bool,
}

/// C# `internal sealed class InterpreterMemory`。
pub struct InterpreterMemory {
    config: ProbeConfig,
    endianness: TargetEndianness,
    bytes: HashMap<u64, u8>,
    ranges: Vec<MemoryRange>,
    used_synthetic_zero_page: bool,
    stack_top: u64,
}

impl InterpreterMemory {
    /// C# 构造器：写入请求段与 sentinel，规划并分配隔离栈。
    pub fn new(
        request: &ProbeRequest,
        config: &ProbeConfig,
        budget: &mut ProbeBudgetGuard,
    ) -> Self {
        let mut memory = Self {
            config: config.clone(),
            endianness: request.abi.endianness,
            bytes: HashMap::new(),
            ranges: Vec::new(),
            used_synthetic_zero_page: false,
            stack_top: 0,
        };

        for segment in &request.segments {
            memory.add_range(
                budget,
                segment.address,
                segment.effective_size(),
                segment.permissions.contains(ProbeMemoryPermissions::WRITE),
                &segment.data,
            );
        }

        for slot in &request.sentinels {
            // C# `checked((ulong)slot.Size)`：`Size` 为负时溢出抛错。
            let size = u64::try_from(i64::from(slot.size))
                .expect("SentinelSlot.Size 不能为负（C# checked((ulong)Size) 溢出）。");
            memory.add_range(
                budget,
                slot.address,
                size,
                slot.writable,
                &slot.initial_data,
            );
        }

        // C# `checked((ulong)config.StackSizeBytes)` 后 `AlignUp`。
        let stack_raw = u64::try_from(i64::from(config.stack_size_bytes))
            .expect("StackSizeBytes 不能为负（C# checked((ulong)StackSizeBytes) 溢出）。");
        let stack_size = align_up(stack_raw);
        let preferred = if request.abi.pointer_size == 8 {
            0x0000_0070_0000_0000
        } else {
            0x7000_0000
        };
        let stack_base = memory.find_free(preferred, stack_size);
        memory.stack_top = stack_base
            .checked_add(stack_size)
            .and_then(|end| end.checked_sub(16))
            .expect("栈顶计算溢出（C# checked 溢出）。");
        memory.add_range(budget, stack_base, stack_size, true, &[]);
        memory
    }

    /// C# `public bool UsedSyntheticZeroPage { get; private set; }`。
    pub fn used_synthetic_zero_page(&self) -> bool {
        self.used_synthetic_zero_page
    }

    /// C# `public ulong StackTop { get; }`。
    pub fn stack_top(&self) -> u64 {
        self.stack_top
    }

    /// C# `public bool TryRead(ulong address, int size, out ulong value)` →
    /// `Option<u64>` 形态：映射校验失败时预算已记录失败原因，返回 `None`。
    pub fn try_read(
        &mut self,
        budget: &mut ProbeBudgetGuard,
        address: u64,
        size: i32,
    ) -> Option<u64> {
        if !self.ensure_mapped(budget, address, size, false) {
            return None;
        }

        let mut value: u64 = 0;
        for index in 0..size {
            let shift = if self.endianness == TargetEndianness::Little {
                index * 8
            } else {
                (size - index - 1) * 8
            };
            let byte = self
                .bytes
                .get(&(address + index as u64))
                .copied()
                .unwrap_or(0);
            value |= u64::from(byte) << (shift as u32);
        }

        Some(value)
    }

    /// C# `public bool TryWrite(ulong address, int size, ulong value)`。
    pub fn try_write(
        &mut self,
        budget: &mut ProbeBudgetGuard,
        address: u64,
        size: i32,
        value: u64,
    ) -> bool {
        if !self.ensure_mapped(budget, address, size, true) {
            return false;
        }

        for index in 0..size {
            let shift = if self.endianness == TargetEndianness::Little {
                index * 8
            } else {
                (size - index - 1) * 8
            };
            self.bytes
                .insert(address + index as u64, (value >> (shift as u32)) as u8);
        }

        true
    }

    /// C# `private void AddRange(ulong address, ulong size, bool writable, byte[] data)`。
    fn add_range(
        &mut self,
        budget: &mut ProbeBudgetGuard,
        address: u64,
        size: u64,
        writable: bool,
        data: &[u8],
    ) {
        if size == 0
            || size > i64::MAX as u64
            || data.len() as u64 > size
            || try_add_uint64(address, size).is_none()
        {
            panic!("内存区域大小无效。");
        }
        let end = address + size;

        if !budget.reserve_memory(size as i64) {
            return;
        }

        self.ranges.push(MemoryRange {
            start: address,
            end,
            writable,
        });
        for (index, byte) in data.iter().enumerate() {
            self.bytes.insert(address + index as u64, *byte);
        }
    }

    /// C# `private bool EnsureMapped(ulong address, int size, bool write)`。
    fn ensure_mapped(
        &mut self,
        budget: &mut ProbeBudgetGuard,
        address: u64,
        size: i32,
        write: bool,
    ) -> bool {
        if size <= 0 || size > 8 {
            return budget.fail(StopReason::InterpreterUnsupported);
        }

        if address > u64::MAX - size as u64 {
            return budget.fail(StopReason::UnmappedMemory);
        }

        let end = address + size as u64;
        let mut cursor = address;
        while cursor < end {
            // C# `_ranges.LastOrDefault(...)`：取最后一个包含 cursor 的范围。
            let found = self
                .ranges
                .iter()
                .rev()
                .find(|range| cursor >= range.start && cursor < range.end)
                .map(|range| (range.end, range.writable));
            if let Some((range_end, writable)) = found {
                if write && !writable {
                    return budget.fail(StopReason::ProtectedMemory);
                }

                cursor = end.min(range_end);
                continue;
            }

            if !self.config.allow_synthetic_zero_pages {
                return budget.fail(StopReason::UnmappedMemory);
            }

            let page = cursor & !(PAGE_SIZE - 1);
            let Some(page_end) = try_add_uint64(page, PAGE_SIZE) else {
                return budget.fail(StopReason::UnmappedMemory);
            };
            if !budget.consume_unmapped_page() || !budget.reserve_memory(PAGE_SIZE as i64) {
                return false;
            }

            self.used_synthetic_zero_page = true;
            self.ranges.push(MemoryRange {
                start: page,
                end: page_end,
                writable: true,
            });
            cursor = end.min(page_end);
        }

        true
    }

    /// C# `private ulong FindFree(ulong preferred, ulong size)`。
    fn find_free(&self, preferred: u64, size: u64) -> u64 {
        let mut candidate = preferred & !(PAGE_SIZE - 1);
        for _attempt in 0..4096 {
            let end = candidate
                .checked_add(size)
                .expect("候选内存范围结束溢出（C# checked 溢出）。");
            if self
                .ranges
                .iter()
                .all(|range| candidate >= range.end || range.start >= end)
            {
                return candidate;
            }

            candidate = candidate
                .checked_add(size)
                .and_then(|next| next.checked_add(PAGE_SIZE))
                .expect("候选内存范围溢出（C# checked 溢出）。");
        }

        panic!("无法为解释器分配隔离栈。");
    }
}

/// C# `private static ulong AlignUp(ulong value) =>
/// checked((value + PageSize - 1) & ~(PageSize - 1))`。
fn align_up(value: u64) -> u64 {
    value
        .checked_add(PAGE_SIZE - 1)
        .expect("内存地址对齐溢出（C# checked 溢出）。")
        & !(PAGE_SIZE - 1)
}
