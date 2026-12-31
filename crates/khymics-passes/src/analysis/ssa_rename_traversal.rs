//! Port of `Khymics.Decompiler/Analysis/SsaRenameTraversal.cs`
//! (partial `SsaRenamer` traversal).

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, ControlFlowEdgeKind, MachineOpcode, MachineOperation, SsaValue, SsaValueId,
    TypeConstraint,
};

use super::ssa_analysis_models::{
    MutableSsaOperation, PlannedUse, SsaDefinition, SsaDefinitionKind,
};
use super::ssa_renamer::{OperationRef, PERSONALITY_REGISTERS, SsaRenamer};

impl<'a> SsaRenamer<'a> {
    pub(crate) fn visit(&mut self, block: BlockId, recurse: bool) {
        // 支配树按深度递归会栈溢出（无法捕获）。改用手写栈做等价遍历：先序进入 / 后序弹出。
        let mut work: Vec<(BlockId, Option<Vec<Arc<str>>>)> = vec![(block, None)];
        while let Some((current, exiting)) = work.pop() {
            if let Some(exiting) = exiting {
                for variable in exiting.iter().rev() {
                    self.stacks.get_mut(variable).unwrap().pop();
                }
                continue;
            }

            if !self.visited.insert(current) {
                continue;
            }

            let pushed = self.process_block(current);
            if recurse
                && let Some(children) = self.dominance.dominator_tree().get(&current).cloned()
            {
                work.push((current, Some(pushed)));
                for child in children.iter().rev() {
                    work.push((*child, None));
                }
                continue;
            }

            for variable in pushed.iter().rev() {
                self.stacks.get_mut(variable).unwrap().pop();
            }
        }
    }

    /// 处理单个块（φ、落地点寄存器、操作数与后继 φ 回填），返回本块压栈的变量。
    fn process_block(&mut self, block: BlockId) -> Vec<Arc<str>> {
        let mut pushed: Vec<Arc<str>> = Vec::new();
        let mut output: Vec<OperationRef> = Vec::new();
        let mut phi_variables: Vec<Arc<str>> = self.phis[&block].keys().cloned().collect();
        phi_variables.sort();
        for variable in phi_variables {
            let width = self.infer_width(&variable);
            let value = self.new_value(
                &variable,
                width,
                TypeConstraint::Unknown {
                    evidence: EvidenceSet::empty(),
                },
                EvidenceSet::empty(),
                None,
            );
            let source_operation = {
                let phi = self
                    .phis
                    .get_mut(&block)
                    .unwrap()
                    .get_mut(&variable)
                    .unwrap();
                phi.outputs.push(value);
                phi.source_operation
            };
            self.push_variable(variable.clone(), value, &mut pushed);
            self.definitions.insert(
                value,
                SsaDefinition {
                    value,
                    kind: SsaDefinitionKind::Phi,
                    block,
                    operation: Some(source_operation),
                    variable: variable.clone(),
                },
            );
            output.push(OperationRef::Phi(variable));
        }

        // Itanium ABI：落地点入口的 x0 是异常对象指针、x1 是 selector，都是 unwinder 交来的。
        // 其余 caller-saved 也一样在落地点另起版本。
        let is_landing_pad = self.landing_pads().contains(&block);
        if is_landing_pad
            && crate::cached_env!("IL2CPP_DISABLE_LANDING_PAD_REGS") != Some("1")
        {
            // NOTE(port): Arm64LiftContext::caller_saved_registers() in
            // khymics-frontend, inlined (see type_constraint_propagation).
            for (variable, register_width) in caller_saved_register_widths() {
                let personality = PERSONALITY_REGISTERS.contains(&variable.as_ref());
                // 与 SsaBuilder.CollectDefinitionBlocks 保持同一追踪集合。
                if !personality
                    && (!self.stacks.contains_key(&variable)
                        || (!self.tracked_variables.is_empty()
                            && !self.tracked_variables.contains(&variable)))
                {
                    continue;
                }

                let value = self.new_value(
                    &variable,
                    if personality { 64 } else { register_width },
                    TypeConstraint::Unknown {
                        evidence: EvidenceSet::empty(),
                    },
                    EvidenceSet::empty(),
                    Some(block),
                );
                self.push_variable(variable.clone(), value, &mut pushed);
                self.definitions.insert(
                    value,
                    SsaDefinition {
                        value,
                        kind: SsaDefinitionKind::Undef,
                        block,
                        operation: None,
                        variable,
                    },
                );
            }
        }

        // 找出异常边对应的抛出点（本块最后一次 Call/TailCall）：其 Outputs 与 caller-saved Kills
        // 均不应流向着陆点 φ 输入，而应在抛出点压栈之前快照版本。
        let exception_successors: Option<indexmap::IndexSet<BlockId>> =
            self.machine.blocks.get(&block).map(|machine_block| {
                machine_block
                    .successors
                    .iter()
                    .filter(|edge| edge.kind == ControlFlowEdgeKind::Exception)
                    .filter_map(|edge| edge.target)
                    .filter(|target| self.graph.blocks().contains(target))
                    .collect()
            });
        let mut throw_site_index: i32 = -1;
        if exception_successors
            .as_ref()
            .is_some_and(|successors| !successors.is_empty())
        {
            let planned_ops = &self.plan[&block];
            for index in (0..planned_ops.len()).rev() {
                if matches!(
                    planned_ops[index].opcode,
                    MachineOpcode::Call | MachineOpcode::TailCall
                ) {
                    throw_site_index = index as i32;
                    break;
                }
            }
        }

        let mut pre_throw_snapshot: Option<IndexMap<Arc<str>, SsaValueId>> = None;
        let block_plan = self.plan[&block].clone();
        for (op_index, planned) in block_plan.iter().enumerate() {
            if op_index as i32 == throw_site_index {
                let mut snapshot: IndexMap<Arc<str>, SsaValueId> = IndexMap::new();
                for successor in exception_successors.as_ref().unwrap() {
                    let exc_variables: Vec<Arc<str>> = match self.phis.get(successor) {
                        Some(exc_phis) => exc_phis.keys().cloned().collect(),
                        None => continue,
                    };
                    for variable in exc_variables {
                        if !snapshot.contains_key(&variable) {
                            let current = self.current(&variable);
                            snapshot.insert(variable, current);
                        }
                    }
                }
                pre_throw_snapshot = Some(snapshot);
            }

            let promoted = self.mem2_reg.is_promoted(planned.source.id);
            let mut operation = MutableSsaOperation::new(
                planned.source.id,
                planned.opcode,
                planned.source.evidence.clone(),
                Some(planned.source.attributes.as_ref().clone()),
            );
            operation.memory_input = if promoted {
                None
            } else {
                planned.source.memory_input
            };
            operation.memory_output = if promoted {
                None
            } else {
                planned.source.memory_output
            };
            operation.address = planned.source.address;
            operation.memory_region = if promoted {
                None
            } else {
                planned.source.memory_region
            };
            operation.input_modifier = planned.source.input_modifier;
            for use_item in planned.uses.iter() {
                let resolved = self.resolve_use(block, &planned.source, use_item);
                operation.inputs.push(resolved);
            }

            for definition in planned.definitions.iter() {
                let width = definition
                    .machine_value
                    .and_then(|machine_value| self.machine.values.get(&machine_value))
                    .map(|details| details.width)
                    .unwrap_or_else(|| self.infer_width(&definition.variable));
                let value = self.new_value(
                    &definition.variable,
                    width,
                    Self::type_for_operation(&planned.source, &definition.variable, width),
                    planned.source.evidence.clone(),
                    None,
                );
                if definition.is_kill {
                    operation.kills.push(value);
                } else {
                    operation.outputs.push(value);
                }

                self.push_variable(definition.variable.clone(), value, &mut pushed);
                if crate::cached_env!("IL2CPP_TRACE_STACKSLOT") == Some("2")
                    && definition.variable.starts_with("stack:")
                {
                    eprintln!(
                        "[ssapush] {}\t{}\t{:?}\tvar={}\tblock={}",
                        self.machine.method,
                        planned.source.id,
                        planned.source.opcode,
                        definition.variable,
                        block
                    );
                }
                self.definitions.insert(
                    value,
                    SsaDefinition {
                        value,
                        // kill 只是把寄存器打成未定义，读到它应当渲染成 unknown。
                        kind: if definition.is_kill {
                            SsaDefinitionKind::Undef
                        } else {
                            SsaDefinitionKind::Operation
                        },
                        block,
                        operation: Some(planned.source.id),
                        variable: definition.variable.clone(),
                    },
                );
                if let Some(machine_value) = definition.machine_value
                    && !self.machine_values.contains_key(&machine_value)
                {
                    self.machine_values.insert(machine_value, value);
                } else if definition.machine_value.is_some()
                    && self.machine_values.get(&definition.machine_value.unwrap()) != Some(&value)
                    && self
                        .machine_values
                        .contains_key(&definition.machine_value.unwrap())
                {
                    self.machine.diagnostics.warn(
                        "SSA005",
                        Arc::from(format!(
                            "Machine value {} 被多个定义覆盖，保留首次映射。",
                            definition.machine_value.unwrap()
                        )),
                        Some(planned.source.address),
                    );
                }
            }

            output.push(OperationRef::Operation(operation));
        }

        self.operations.insert(block, output);
        for successor in self.graph.successors_of(block).to_vec() {
            let use_snapshot = pre_throw_snapshot.is_some()
                && exception_successors
                    .as_ref()
                    .is_some_and(|successors| successors.contains(&successor));
            let variables: Vec<Arc<str>> = self.phis[&successor].keys().cloned().collect();
            for variable in variables {
                let incoming = if use_snapshot
                    && pre_throw_snapshot
                        .as_ref()
                        .is_some_and(|snapshot| snapshot.contains_key(&variable))
                {
                    pre_throw_snapshot.as_ref().unwrap()[&variable]
                } else {
                    self.current(&variable)
                };
                self.phis
                    .get_mut(&successor)
                    .unwrap()
                    .get_mut(&variable)
                    .unwrap()
                    .phi_inputs
                    .insert(block, incoming);
            }
        }

        pushed
    }

    fn resolve_use(
        &mut self,
        block: BlockId,
        operation: &MachineOperation,
        use_item: &PlannedUse,
    ) -> SsaValueId {
        // 变量版本栈是唯一按支配序压弹的结构，寄存器读一律以它为准。
        let stack_top = self
            .stacks
            .get(&use_item.variable)
            .and_then(|stack| stack.last().copied());
        if let Some(top) = stack_top {
            // 诊断：提升的栈槽读到种子（version 0）——该变量在支配路径上从未被写过。
            if crate::cached_env!("IL2CPP_TRACE_STACKSLOT") == Some("2")
                && use_item.variable.starts_with("stack:")
                && self
                    .values
                    .get(&top)
                    .is_some_and(|top_value| top_value.version == 0)
            {
                eprintln!(
                    "[ssainit] {}\t{}\t{:?}\tvar={}\tblock={}",
                    self.machine.method, operation.id, operation.opcode, use_item.variable, block
                );
            }
            return top;
        }

        if let Some(direct) = use_item.direct_value
            && let Some(mapped) = self.machine_values.get(&direct).copied()
            && let Some(definition) = self.definitions.get(&mapped).cloned()
            && (definition.kind == SsaDefinitionKind::Constant
                || definition.block == block
                || self.dominance.dominates(definition.block, block))
        {
            return mapped;
        }

        if let Some(missing) = use_item.direct_value {
            self.machine.diagnostics.warn(
                "SSA006",
                Arc::from(format!(
                    "{} 使用的 {} 尚无可支配定义；回退到变量栈。",
                    operation.id, missing
                )),
                Some(operation.address),
            );
        }

        if use_item.variable.starts_with("stack:")
            && crate::cached_env!("IL2CPP_TRACE_STACKSLOT") == Some("2")
        {
            eprintln!(
                "[ssaunbound] {}\t{}\t{:?}\tvar={}\tblock={}",
                self.machine.method, operation.id, operation.opcode, use_item.variable, block
            );
        }

        self.current(&use_item.variable)
    }

    fn current(&mut self, variable: &Arc<str>) -> SsaValueId {
        if let Some(top) = self
            .stacks
            .get(variable)
            .and_then(|stack| stack.last().copied())
        {
            return top;
        }

        // 规划阶段应已为所有变量建种子；此分支只防御损坏输入。
        let width = self.infer_width(variable);
        let id = SsaValueId(self.next_value);
        self.next_value += 1;
        let evidence = EvidenceSet::empty();
        self.values.insert(
            id,
            SsaValue::new(
                id,
                width,
                TypeConstraint::Unknown {
                    evidence: evidence.clone(),
                },
                variable.clone(),
                0,
                evidence,
            ),
        );
        self.versions.insert(variable.clone(), 0);
        self.stacks.insert(variable.clone(), vec![id]);
        self.definitions.insert(
            id,
            SsaDefinition {
                value: id,
                kind: SsaDefinitionKind::Undef,
                block: self.graph.entry(),
                operation: None,
                variable: variable.clone(),
            },
        );
        id
    }

    pub(crate) fn new_value(
        &mut self,
        variable: &Arc<str>,
        width: i32,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        landing_pad_block: Option<BlockId>,
    ) -> SsaValueId {
        let version = self.versions.get(variable).copied().unwrap_or(0) + 1;
        self.versions.insert(variable.clone(), version);
        let id = SsaValueId(self.next_value);
        self.next_value += 1;
        let mut value = SsaValue::new(id, width, ty, variable.clone(), version, evidence);
        value.landing_pad_block = landing_pad_block;
        self.values.insert(id, value);
        id
    }

    fn push_variable(&mut self, variable: Arc<str>, value: SsaValueId, pushed: &mut Vec<Arc<str>>) {
        self.stacks.entry(variable.clone()).or_default().push(value);
        pushed.push(variable);
    }

    pub(crate) fn complete_missing_phi_inputs(&mut self) {
        for block in self.graph.blocks().to_vec() {
            let variables: Vec<Arc<str>> = self.phis[&block].keys().cloned().collect();
            for variable in variables {
                for predecessor in self.graph.predecessors_of(block).to_vec() {
                    let missing = !self.phis[&block][&variable]
                        .phi_inputs
                        .contains_key(&predecessor);
                    if missing {
                        let current = self.current(&variable);
                        self.phis
                            .get_mut(&block)
                            .unwrap()
                            .get_mut(&variable)
                            .unwrap()
                            .phi_inputs
                            .insert(predecessor, current);
                        self.machine.diagnostics.warn(
                            "SSA007",
                            Arc::from(format!(
                                "{} 的 {} phi 缺少来自 {} 的定义，填入入口 undef。",
                                block, variable, predecessor
                            )),
                            None,
                        );
                    }
                }
            }
        }
    }
}

/// AAPCS64 caller-saved (canonical name, width): x0–x18, x30, v0–v7, v16–v31, NZCV.
/// Mirrors `Arm64LiftContext.caller_saved_registers()` (khymics-frontend).
fn caller_saved_register_widths() -> Vec<(Arc<str>, i32)> {
    let mut registers: Vec<(Arc<str>, i32)> = Vec::new();
    for index in 0..19 {
        registers.push((Arc::from(format!("x{}", index).as_str()), 64));
    }
    registers.push((Arc::from("x30"), 64));
    for index in 0..8 {
        registers.push((Arc::from(format!("v{}", index).as_str()), 128));
    }
    for index in 16..32 {
        registers.push((Arc::from(format!("v{}", index).as_str()), 128));
    }
    registers.push((Arc::from("nzcv"), 4));
    registers
}
