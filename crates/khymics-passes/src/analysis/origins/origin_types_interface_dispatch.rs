//! Port of `Khymics.Decompiler/Analysis/Origins/OriginTypes.InterfaceDispatch.cs`
//! (partial `OriginTypes`: virtual/interface dispatch typing).

use khymics_core::ir::{BlockId, ControlFlowEdgeKind, MachineOpcode, SsaOperation, SsaValueId};
use khymics_core::model::{MethodKey, TypeKey};

use super::call_slots::CallSlots;
use super::linear_form::{LinearForm, OriginRoot, OriginRootKind};
use super::origin_analysis::{AddressKind, MemorySite};
use super::origin_types::{OriginTypesShared, RootType, RuntimeKind};
use super::ssa_dominance::SsaDominance;
use crate::semantics::runtime_operations::RuntimeOperation;

#[derive(Clone, Copy, Debug)]
pub(crate) struct DispatchTables {
    pub(crate) pair_size: i64,
    pub(crate) pair_offset: i64,
    pub(crate) table: i64,
    pub(crate) entry_size: i64,
    pub(crate) pointer_member: i64,
    pub(crate) method_member: i64,
}

fn modulo(value: i64, size: i64) -> i64 {
    ((value % size) + size) % size
}

impl OriginTypesShared {
    pub(crate) fn dispatch_layout(&self) -> Option<DispatchTables> {
        let layout = self
            .runtime
            .as_ref()
            .and_then(|runtime| runtime.runtime_layout())?;
        let dispatch = layout
            .interface_dispatch
            .filter(|dispatch| dispatch.interface_offset_pair_size > 0)?;

        let pair = layout
            .structures
            .as_ref()
            .and_then(|structures| structures.find("Il2CppRuntimeInterfaceOffsetPair"))
            .or_else(|| {
                layout
                    .structures
                    .as_ref()
                    .and_then(|structures| structures.find("Il2CppRuntimeInterfaceData"))
            });
        let entry = layout
            .structures
            .as_ref()
            .and_then(|structures| structures.find("VirtualInvokeData"));
        Some(DispatchTables {
            pair_size: dispatch.interface_offset_pair_size,
            pair_offset: pair
                .and_then(|pair| pair.member("offset"))
                .map(|member| member.offset)
                .unwrap_or(layout.pointer_size),
            table: dispatch.vtable,
            entry_size: match entry {
                Some(entry) if entry.size() > 0 => entry.size(),
                _ => 2 * layout.pointer_size,
            },
            pointer_member: entry
                .and_then(|entry| entry.member("methodPtr"))
                .map(|member| member.offset)
                .unwrap_or(0),
            method_member: entry
                .and_then(|entry| entry.member("method"))
                .map(|member| member.offset)
                .unwrap_or(layout.pointer_size),
        })
    }

    /// 指针挪 `offset` 之后还是不是同一种东西：接口位移表里的位置挪了还在表里。
    pub(crate) fn shifted(&self, ty: &RootType, offset: i64) -> Option<RootType> {
        if offset == 0 {
            return Some(ty.clone());
        }

        if ty.runtime == Some(RuntimeKind::InterfaceOffsets)
            && let Some(layout) = self.dispatch_layout()
        {
            let mut shifted = ty.clone();
            shifted.address =
                modulo((ty.address as i64).wrapping_add(offset), layout.pair_size) as u64;
            return Some(shifted);
        }

        None
    }

    /// 地址落在哪个类的接口位移表里：恰有一个根是表里的位置、系数是 1，其余各项都是整数对。
    fn interface_pair_at(&self, address: &LinearForm) -> Option<(OriginRoot, i64)> {
        if address.width() != 64 || address.is_constant() {
            return None;
        }
        let layout = self.dispatch_layout()?;

        let mut found: Option<(OriginRoot, i64)> = None;
        for (root, coefficient) in address.terms().iter() {
            if *coefficient == 1
                && found.is_none()
                && matches!(
                    root.kind,
                    OriginRootKind::Memory | OriginRootKind::Phi | OriginRootKind::Select
                )
            {
                let root_type = self.type_of(*root);
                if root_type.runtime == Some(RuntimeKind::InterfaceOffsets)
                    && let Some(klass) = root_type.anchor
                {
                    found = Some((klass, root_type.address as i64));
                    continue;
                }
            }

            if coefficient % layout.pair_size != 0 {
                return None;
            }
        }

        found.map(|(anchor, within)| {
            (
                anchor,
                modulo(within + address.constant(), layout.pair_size),
            )
        })
    }

    /// 这颗根是不是「某个接口在某个类的虚表里的起始槽号」。
    fn interface_offset_of(&self, root: OriginRoot) -> Option<(RootType, i64, i64)> {
        let mut source = root;
        let mut inner_scale: i64 = 1;
        let mut inner_constant: i64 = 0;
        if matches!(
            root.kind,
            OriginRootKind::SignExtended | OriginRootKind::ZeroExtended
        ) {
            let form = self.facts.form_of(root.value);
            if form.terms().len() != 1 {
                return None;
            }
            let (term_root, term_value) = form.terms().iter().next().unwrap();
            source = *term_root;
            inner_scale = *term_value;
            inner_constant = form.constant();
            // pair->offset 与接口槽号都是很小的非负槽号（< 65536），32 位加法 / 左移不会回绕。
            if inner_scale <= 0 || inner_constant < 0 {
                return None;
            }
        }

        if source.kind == OriginRootKind::Memory {
            let typed = self.type_of(source);
            if typed.runtime == Some(RuntimeKind::InterfaceOffset) {
                return Some((typed, inner_scale, inner_constant));
            }
        }

        None
    }

    /// 地址落在虚表的哪一格里（`VirtualInvokeData`）、那一格声明的是哪个方法。
    pub(crate) fn invoke_data_at(&self, address: &LinearForm) -> Option<(MethodKey, i64)> {
        if address.width() != 64 || address.is_constant() {
            return None;
        }
        let layout = self.dispatch_layout()?;

        if let Some((single, offset)) = address.try_single_root() {
            let owner = self.type_of(single);
            if owner.runtime == Some(RuntimeKind::InvokeData)
                && let Some(held) = owner.method.clone()
            {
                return if offset >= 0 && offset < layout.entry_size {
                    Some((held, offset))
                } else {
                    None
                };
            }

            if owner.runtime == Some(RuntimeKind::ObjectKlass)
                && let Some(receiver) = owner.subject.clone()
                && offset >= layout.table
                && let Some(virtual_method_at) = self.virtual_method_at.as_ref()
                && let Some(slotted) = virtual_method_at(
                    &receiver,
                    ((offset - layout.table) / layout.entry_size) as i32,
                )
            {
                return Some((slotted, (offset - layout.table) % layout.entry_size));
            }

            return None;
        }

        if address.terms().len() != 2
            || address.constant() < layout.table
            || self.interface_method_at.is_none()
        {
            return None;
        }

        for (root, coefficient) in address.terms().iter() {
            if *coefficient != 1
                || root.kind == OriginRootKind::EntryStack
                || self.type_of(*root).runtime != Some(RuntimeKind::ObjectKlass)
            {
                continue;
            }

            let (other, scale) = address
                .terms()
                .iter()
                .find(|(candidate, _)| *candidate != root)
                .map(|(other, scale)| (*other, *scale))
                .unwrap();
            let Some((offset_type, inner_scale, inner_constant)) = self.interface_offset_of(other)
            else {
                return None;
            };
            let (Some(itf), Some(anchor)) = (offset_type.subject.clone(), offset_type.anchor)
            else {
                return None;
            };
            if anchor != *root
                || scale * inner_scale != layout.entry_size
                || (scale * inner_constant) % layout.entry_size != 0
            {
                return None;
            }

            let added_slots = (scale * inner_constant) / layout.entry_size;
            let slot = ((address.constant() - layout.table) / layout.entry_size) + added_slots;
            return if slot >= 0 && slot < u16::MAX as i64 {
                self.interface_method_at
                    .as_ref()
                    .and_then(|interface_method_at| interface_method_at(&itf, slot as i32))
                    .map(|declared| {
                        (
                            declared,
                            (address.constant() - layout.table) % layout.entry_size,
                        )
                    })
            } else {
                None
            };
        }

        None
    }

    /// 读的是这两张表里按下标算出来的一格时的定性；地址不在这两张表里为空（照常规走）。
    pub(crate) fn dispatch_cell(
        &self,
        site: &MemorySite,
        address: &LinearForm,
    ) -> Option<RootType> {
        let layout = self.dispatch_layout()?;

        if let Some((klass, inner)) = self.interface_pair_at(address) {
            // 一对的 offset：是哪个接口的，看读它的地方受哪次判断支配。
            if inner != layout.pair_offset {
                return Some(RootType::unknown("via:interface-pair"));
            }

            return match self.guarding_interface(site, &address.offset(-layout.pair_offset)) {
                Some(itf) => Some(RootType::of_runtime(
                    RuntimeKind::InterfaceOffset,
                    Some(itf),
                    None,
                    0,
                    Some(klass),
                )),
                None => Some(RootType::unknown("via:interface-offset-unguarded")),
            };
        }

        if address.terms().len() == 2
            && let Some((method, within)) = self.invoke_data_at(address)
        {
            return Some(if within == layout.method_member {
                RootType::of_runtime(RuntimeKind::VirtualMethod, None, Some(method), 0, None)
            } else {
                RootType::unknown("via:invoke-data")
            });
        }

        None
    }

    /// 读一对的 `offset` 的地方受判断支配时，那个接口。
    fn guarding_interface(&self, read: &MemorySite, pair: &LinearForm) -> Option<TypeKey> {
        let equalities = self.equalities();
        if equalities.is_empty() {
            return None;
        }

        let mut found: Option<TypeKey> = None;
        for (left, right, entered) in &equalities {
            let dominates = {
                let mut state = self.state.borrow_mut();
                if state.dominance.is_none() {
                    state.dominance = Some(SsaDominance::new(self.facts.method()));
                }
                state
                    .dominance
                    .as_ref()
                    .unwrap()
                    .dominates(*entered, read.block)
            };
            if !dominates {
                continue;
            }
            let Some(itf) = self
                .compared_pair_type(*left, *right, pair)
                .or_else(|| self.compared_pair_type(*right, *left, pair))
            else {
                continue;
            };

            if found.is_some_and(|seen| seen != itf) {
                return None;
            }

            found = Some(itf);
        }

        found
    }

    fn compared_pair_type(
        &self,
        loaded: SsaValueId,
        klass: SsaValueId,
        pair: &LinearForm,
    ) -> Option<TypeKey> {
        let (cell, moved) = self.facts.form_of(loaded).try_single_root()?;
        if moved != 0 || cell.kind != OriginRootKind::Memory {
            return None;
        }
        let site = self.facts.load_of(cell.value)?;
        if site.values.len() != 1 || site.size != 8 {
            return None;
        }
        if self.through(&site.address) != *pair {
            return None;
        }
        let compared = self
            .facts
            .classify(&self.through(&self.facts.form_of(klass)));
        if compared.kind != AddressKind::Rooted || compared.offset != 0 {
            return None;
        }
        let compared_type = self.type_of(compared.base);
        if compared_type.runtime == Some(RuntimeKind::Klass) {
            compared_type.subject.clone()
        } else {
            None
        }
    }

    fn equalities(&self) -> Vec<(SsaValueId, SsaValueId, BlockId)> {
        if let Some(cached) = self.state.borrow().equalities.clone() {
            return cached;
        }
        let computed = self.compute_equalities();
        self.state.borrow_mut().equalities = Some(computed.clone());
        computed
    }

    /// 方法里所有「两颗 64 位值相等时进某个块」的边。
    fn compute_equalities(&self) -> Vec<(SsaValueId, SsaValueId, BlockId)> {
        let mut found: Vec<(SsaValueId, SsaValueId, BlockId)> = Vec::new();
        for block in self.facts.method().blocks.values() {
            let Some(branch) = block.operations.iter().rev().find(|operation| {
                !matches!(operation.opcode, MachineOpcode::Nop | MachineOpcode::Phi)
            }) else {
                continue;
            };
            let mnemonic = branch
                .attributes
                .as_ref()
                .and_then(|attributes| attributes.get("mnemonic"))
                .map(|value| value.as_ref());
            if branch.opcode != MachineOpcode::ConditionalBranch
                || branch.inputs.is_empty()
                || block.edges.is_empty()
                || !matches!(mnemonic, Some("b.eq" | "b.ne"))
            {
                continue;
            }
            let Some((compare, _)) = self
                .facts
                .definition_of(branch.inputs[0])
                .map(|(operation, index)| (operation.clone(), index))
            else {
                continue;
            };
            if compare.opcode != MachineOpcode::Compare
                || compare.inputs.len() != 2
                || compare
                    .attributes
                    .as_ref()
                    .and_then(|attributes| attributes.get("mnemonic"))
                    .map(|value| value.as_ref())
                    != Some("cmp")
                || compare
                    .attributes
                    .as_ref()
                    .and_then(|attributes| attributes.get("comparison-operation"))
                    .is_some()
                || compare.inputs.iter().any(|input| {
                    self.facts
                        .method()
                        .values
                        .get(input)
                        .is_none_or(|value| value.width != 64)
                })
            {
                continue;
            }

            let taken: Vec<Option<BlockId>> = block
                .edges
                .iter()
                .filter(|edge| edge.kind == ControlFlowEdgeKind::True)
                .map(|edge| edge.target)
                .collect();
            let fallthrough: Vec<Option<BlockId>> = block
                .edges
                .iter()
                .filter(|edge| edge.kind == ControlFlowEdgeKind::False)
                .map(|edge| edge.target)
                .collect();
            let (when_true, when_false) = match (taken.as_slice(), fallthrough.as_slice()) {
                ([Some(when_true)], [Some(when_false)]) => (*when_true, *when_false),
                _ => continue,
            };
            if when_true == when_false {
                continue;
            }

            let entered = if mnemonic == Some("b.eq") {
                when_true
            } else {
                when_false
            };
            if self
                .facts
                .method()
                .blocks
                .get(&entered)
                .is_some_and(|target| target.predecessors.len() == 1)
            {
                found.push((compare.inputs[0], compare.inputs[1], entered));
            }
        }

        found
    }

    /// 接口派发的查询 helper 交回的那一格声明的方法。
    pub(crate) fn interface_lookup_result(&self, call: &SsaOperation) -> Option<MethodKey> {
        let interface_method_at = self.interface_method_at.as_ref()?;
        let helper = self
            .helper_of
            .as_ref()
            .and_then(|helper_of| helper_of(call))?;
        if helper.operation != RuntimeOperation::Interface
            || helper.argument_map.len() < 3
            || helper.name.as_ref() == "InterfaceInvoker"
        {
            return None;
        }
        let slots = CallSlots::registers(call)?;
        let argument = |register: i32| -> Option<SsaValueId> {
            if !(0..=7).contains(&register) {
                return None;
            }
            let name = format!("x{}", register);
            let index = slots.iter().position(|slot| slot.as_ref() == name)?;
            if index < call.inputs.len() {
                Some(call.inputs[index])
            } else {
                None
            }
        };
        let klass = argument(helper.argument_map[1])?;
        let slot = argument(helper.argument_map[2])?;

        let number = self.facts.form_of(slot);
        if !number.is_constant() || number.constant() < 0 || number.constant() >= u16::MAX as i64 {
            return None;
        }
        let passed = self
            .facts
            .classify(&self.through(&self.facts.form_of(klass)));
        if passed.kind != AddressKind::Rooted || passed.offset != 0 {
            return None;
        }
        let passed_type = self.type_of(passed.base);
        if passed_type.runtime != Some(RuntimeKind::Klass) {
            return None;
        }
        let itf = passed_type.subject.clone()?;
        interface_method_at(&itf, number.constant() as i32)
    }

    /// 经 invoker 协议调的方法是从虚表的一格里取的，而那一格的地址是汇合出来的：那个汇合。
    pub(crate) fn invoked_through_join(&self, call: &SsaOperation) -> Option<SsaValueId> {
        let target = CallSlots::target_input(call)?;
        let (holder, _) = self.member_read(call.inputs[target as usize])?;
        if holder.kind != OriginRootKind::Memory {
            return None;
        }
        let site = self.facts.load_of(holder.value)?;
        let (entry, _) = self.through(&site.address).try_single_root()?;
        if entry.kind == OriginRootKind::Phi
            && self.type_of(entry).runtime == Some(RuntimeKind::InvokeData)
        {
            Some(entry.value)
        } else {
            None
        }
    }

    /// 这个访存点读的是运行时自己的结构里的一格。
    pub(crate) fn reads_runtime_structure(&self, site: &MemorySite) -> bool {
        let address = self.through(&site.address);
        if site.is_store || address.width() != 64 {
            return false;
        }

        for (root, coefficient) in address.terms().iter() {
            if *coefficient == 1
                && root.kind != OriginRootKind::EntryStack
                && !matches!(
                    self.type_of(*root).runtime,
                    None | Some(RuntimeKind::StaticStorage | RuntimeKind::ValuePointer)
                )
            {
                return true;
            }
        }

        false
    }

    /// 间接调用的目标是虚表一格里的 `methodPtr`：那一格声明的方法。
    pub(crate) fn called_through_invoke_data(&self, call: &SsaOperation) -> Option<MethodKey> {
        let layout = self.dispatch_layout()?;
        let target = CallSlots::target_input(call)?;
        let (pointer, moved) = self
            .facts
            .form_of(call.inputs[target as usize])
            .try_single_root()?;
        if moved != 0 || pointer.kind != OriginRootKind::Memory {
            return None;
        }
        let site = self.facts.load_of(pointer.value)?;
        let (method, inner) = self.invoke_data_at(
            &self
                .through(&site.address)
                .offset(Self::lane_offset(&site, pointer.value)),
        )?;
        if inner == layout.pointer_member {
            Some(method)
        } else {
            None
        }
    }
}
