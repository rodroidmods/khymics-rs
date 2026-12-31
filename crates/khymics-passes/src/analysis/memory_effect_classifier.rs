//! Port of `Khymics.Decompiler/Analysis/MemoryEffectClassifier.cs`.

use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::ir::{MachineOpcode, MachineOperation, MemoryRegion};

use super::memory_ssa_models::{CallMemoryEffect, OperationMemoryEffect};

pub struct MemoryEffectClassifier;

const ALL_ALIASABLE_REGIONS: [MemoryRegion; 5] = [
    MemoryRegion::UnknownHeap,
    MemoryRegion::ObjectField,
    MemoryRegion::StaticField,
    MemoryRegion::Global,
    MemoryRegion::Stack,
];

fn all_regions() -> IndexSet<MemoryRegion> {
    [
        MemoryRegion::Stack,
        MemoryRegion::ObjectField,
        MemoryRegion::StaticField,
        MemoryRegion::Global,
        MemoryRegion::UnknownHeap,
    ]
    .into_iter()
    .collect()
}

fn parse_memory_region(text: &str) -> Option<MemoryRegion> {
    [
        MemoryRegion::Stack,
        MemoryRegion::ObjectField,
        MemoryRegion::StaticField,
        MemoryRegion::Global,
        MemoryRegion::UnknownHeap,
    ]
    .into_iter()
    .find(|region| region.as_str().eq_ignore_ascii_case(text))
}

impl MemoryEffectClassifier {
    pub fn classify(
        operation: &MachineOperation,
        call_effects: Option<&dyn Fn(&MachineOperation) -> Option<CallMemoryEffect>>,
    ) -> OperationMemoryEffect {
        if matches!(
            operation.opcode,
            MachineOpcode::Call | MachineOpcode::TailCall
        ) {
            if let Some(supplied) = call_effects.and_then(|effects| effects(operation)) {
                return OperationMemoryEffect {
                    reads: supplied.reads,
                    writes: supplied.writes,
                    is_clobber: !supplied.is_known,
                };
            }

            if let Some(attributed) = Self::from_attributes(operation) {
                return attributed;
            }

            // 未知调用可经参数、全局或 runtime 单例触及任意区域，必须保守破坏全部分区。
            let all_regions = all_regions();
            return OperationMemoryEffect {
                reads: all_regions.clone(),
                writes: all_regions,
                is_clobber: true,
            };
        }

        let mut reads: IndexSet<MemoryRegion> = IndexSet::new();
        let mut writes: IndexSet<MemoryRegion> = IndexSet::new();
        let region = operation.memory_region.unwrap_or(MemoryRegion::UnknownHeap);
        if operation.opcode == MachineOpcode::Load || operation.memory_input.is_some() {
            if region == MemoryRegion::UnknownHeap {
                reads.extend(ALL_ALIASABLE_REGIONS);
            } else {
                reads.insert(region);
            }
        }

        if operation.opcode == MachineOpcode::Store || operation.memory_output.is_some() {
            // UnknownHeap 写（如 `*p = v` / `store.unknown(v, x8)`）可能指向对象字段、静态字段、全局区或逃逸栈槽，
            // 必须与所有可变分区形成别名边，防止 MemorySsaBuilder 给跨写入的读分配相同 MemoryId！
            if region == MemoryRegion::UnknownHeap {
                reads.extend(ALL_ALIASABLE_REGIONS);
                writes.extend(ALL_ALIASABLE_REGIONS);
            } else {
                reads.insert(region);
                writes.insert(region);
            }
        }

        let clobber = false;
        if operation.opcode == MachineOpcode::Opaque && reads.is_empty() && writes.is_empty() {
            if let Some(attributed) = Self::from_attributes(operation) {
                return attributed;
            }

            // 内存屏障（dmb/dsb/isb）与 LSE/LL-SC 原子指令可触及任意堆/栈分区，保守覆盖全部 MemoryRegion。
            let all_regions = all_regions();
            return OperationMemoryEffect {
                reads: all_regions.clone(),
                writes: all_regions,
                is_clobber: true,
            };
        }

        OperationMemoryEffect {
            reads,
            writes,
            is_clobber: clobber,
        }
    }

    fn from_attributes(operation: &MachineOperation) -> Option<OperationMemoryEffect> {
        if let Some(summary) =
            Self::try_attribute(operation, &["memory.effects", "memoryEffects", "effects"])
        {
            if summary.eq_ignore_ascii_case("none") || summary.eq_ignore_ascii_case("pure") {
                return Some(OperationMemoryEffect {
                    reads: IndexSet::new(),
                    writes: IndexSet::new(),
                    is_clobber: false,
                });
            }

            if summary.eq_ignore_ascii_case("readonly") || summary.eq_ignore_ascii_case("read") {
                let regions =
                    Self::parse_regions(operation, &["memory.reads", "memory_reads", "reads"]);
                return Some(OperationMemoryEffect {
                    reads: if regions.is_empty() {
                        IndexSet::from([MemoryRegion::UnknownHeap])
                    } else {
                        regions
                    },
                    writes: IndexSet::new(),
                    is_clobber: false,
                });
            }
        }

        let has_reads = Self::has_attribute(operation, &["memory.reads", "memory_reads", "reads"]);
        let has_writes =
            Self::has_attribute(operation, &["memory.writes", "memory_writes", "writes"]);
        if !has_reads && !has_writes {
            return None;
        }

        let mut reads = Self::parse_regions(operation, &["memory.reads", "memory_reads", "reads"]);
        let mut writes =
            Self::parse_regions(operation, &["memory.writes", "memory_writes", "writes"]);
        if let Some(region) = operation.memory_region {
            if has_reads {
                reads.insert(region);
            }

            if has_writes {
                writes.insert(region);
            }
        }

        Some(OperationMemoryEffect {
            reads,
            writes,
            is_clobber: false,
        })
    }

    fn parse_regions(operation: &MachineOperation, keys: &[&str]) -> IndexSet<MemoryRegion> {
        let Some(text) = Self::try_attribute(operation, keys) else {
            return IndexSet::new();
        };

        let mut result: IndexSet<MemoryRegion> = IndexSet::new();
        for part in text
            .split([',', ';', '|', ' ', '\t'])
            .filter(|part| !part.is_empty())
        {
            if part.eq_ignore_ascii_case("all") {
                result.extend(all_regions());
            } else if let Some(region) = parse_memory_region(part) {
                result.insert(region);
            }
        }

        result
    }

    fn has_attribute(operation: &MachineOperation, keys: &[&str]) -> bool {
        operation
            .attributes
            .keys()
            .any(|existing| keys.iter().any(|key| existing.eq_ignore_ascii_case(key)))
    }

    fn try_attribute(operation: &MachineOperation, keys: &[&str]) -> Option<Arc<str>> {
        operation
            .attributes
            .iter()
            .find(|(key, _)| {
                keys.iter()
                    .any(|candidate| key.eq_ignore_ascii_case(candidate))
            })
            .map(|(_, value)| value.clone())
    }
}
