//! Port of `Khymics.Decompiler/Analysis/HelperMemoryEffectProvider.cs`.

use indexmap::IndexSet;
use khymics_core::ir::{MachineOperation, MemoryRegion};

use super::memory_ssa_models::CallMemoryEffect;
use crate::semantics::runtime_operations::{HelperAddressBindingTable, HelperEffect};

pub struct HelperMemoryEffectProvider {
    bindings: HelperAddressBindingTable,
}

impl HelperMemoryEffectProvider {
    pub fn new(bindings: HelperAddressBindingTable) -> Self {
        Self { bindings }
    }

    pub fn resolve(&self, operation: &MachineOperation) -> Option<CallMemoryEffect> {
        let target = Self::try_target(operation)?;
        let (helper, _) = self.bindings.try_get_fact(target)?;

        let mut reads: IndexSet<MemoryRegion> = IndexSet::new();
        let mut writes: IndexSet<MemoryRegion> = IndexSet::new();
        if helper.effects.contains(HelperEffect::READS_MEMORY) {
            reads.extend(all_regions());
        }

        if helper.effects.contains(HelperEffect::WRITES_MEMORY)
            || helper.effects.contains(HelperEffect::ALLOCATES)
            || helper.effects.contains(HelperEffect::INITIALIZES_RUNTIME)
            || helper.effects.contains(HelperEffect::INVOKES_MANAGED_CODE)
        {
            reads.extend(all_regions());
            writes.extend(all_regions());
        }

        Some(CallMemoryEffect {
            reads,
            writes,
            is_known: true,
        })
    }

    fn try_target(operation: &MachineOperation) -> Option<u64> {
        let text = operation.attributes.get("target")?;
        let digits = if text.len() >= 2 && text[..2].eq_ignore_ascii_case("0x") {
            &text[2..]
        } else {
            text.as_ref()
        };
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(digits, 16).ok()
    }
}

fn all_regions() -> [MemoryRegion; 5] {
    [
        MemoryRegion::Stack,
        MemoryRegion::ObjectField,
        MemoryRegion::StaticField,
        MemoryRegion::Global,
        MemoryRegion::UnknownHeap,
    ]
}
