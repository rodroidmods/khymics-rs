//! Port of `Khymics.Decompiler/Analysis/InvariantVerifier.cs`.
//!
//! The `Verify(SsaPassContext)` overload is deferred until `SsaPassContext`
//! is ported with `SsaPassInfrastructure`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, MachineOpcode, OperationId, SsaMethod, SsaValueId};

use super::control_flow_graph::ControlFlowGraph;
use super::dominance_analysis::{DominanceAnalysis, DominanceInfo};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvariantViolation {
    pub code: Arc<str>,
    pub message: Arc<str>,
    pub block: Option<BlockId>,
    pub operation: Option<OperationId>,
}

impl InvariantViolation {
    pub fn new(
        code: impl Into<Arc<str>>,
        message: impl Into<Arc<str>>,
        block: Option<BlockId>,
        operation: Option<OperationId>,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            block,
            operation,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerificationResult {
    pub violations: Arc<[InvariantViolation]>,
}

impl VerificationResult {
    pub fn new(violations: Vec<InvariantViolation>) -> Self {
        Self {
            violations: Arc::from(violations),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.violations.is_empty()
    }
}

#[derive(Clone, Copy, Debug)]
struct Producer {
    block: BlockId,
    operation_index: i32,
    #[allow(dead_code)]
    operation: OperationId,
}

pub struct InvariantVerifier;

impl InvariantVerifier {
    pub fn verify(method: &SsaMethod) -> VerificationResult {
        Self::verify_ssa(method, &IndexSet::new())
    }

    pub(crate) fn verify_ssa(
        method: &SsaMethod,
        extra_roots: &IndexSet<SsaValueId>,
    ) -> VerificationResult {
        let mut errors: Vec<InvariantViolation> = Vec::new();
        Self::verify_ssa_edges(method, &mut errors);
        let graph = ControlFlowGraph::from_ssa(method);
        let dominance = DominanceAnalysis::compute(graph);
        let mut producers: IndexMap<SsaValueId, Producer> = IndexMap::new();
        let mut roots: IndexSet<SsaValueId> = method
            .values
            .values()
            .filter(|value| value.version == 0)
            .map(|value| value.id)
            .collect();
        roots.extend(extra_roots.iter().copied());

        // 异常处理落地点入口由 unwinder 提供的寄存器版本（SsaValue.LandingPadBlock 非空）：
        // 视作该落地点块入口（索引 -1）的合法定义，既不误报 SSA014，又继续校验其支配所有使用点。
        for value in method.values.values() {
            if let Some(lp_block) = value.landing_pad_block
                && method.blocks.contains_key(&lp_block)
            {
                producers.entry(value.id).or_insert(Producer {
                    block: lp_block,
                    operation_index: -1,
                    operation: OperationId(0),
                });
            }
        }

        for block in method.blocks.values() {
            for (operation_index, operation) in block.operations.iter().enumerate() {
                // kill 与 output 一样是该变量的一次定义（只是值未定义），
                // 否则用到它的地方会被当成“无生产者”。
                for output in operation.outputs.iter().chain(operation.kills.iter()) {
                    if !method.values.contains_key(output) {
                        errors.push(InvariantViolation::new(
                            "SSA009",
                            Arc::from(format!("输出 {} 不在值表中。", output)),
                            Some(block.id),
                            Some(operation.source_operation),
                        ));
                    } else if producers
                        .insert(
                            *output,
                            Producer {
                                block: block.id,
                                operation_index: operation_index as i32,
                                operation: operation.source_operation,
                            },
                        )
                        .is_some()
                    {
                        errors.push(InvariantViolation::new(
                            "SSA010",
                            Arc::from(format!("{} 有多个定义。", output)),
                            Some(block.id),
                            Some(operation.source_operation),
                        ));
                    }
                }

                Self::verify_phi_alignment(block, operation, &mut errors);
            }
        }

        for block in method.blocks.values() {
            for (operation_index, operation) in block.operations.iter().enumerate() {
                for input_index in 0..operation.inputs.len() {
                    Self::verify_use(
                        method,
                        &dominance,
                        &producers,
                        &roots,
                        operation.inputs[input_index],
                        block.id,
                        operation_index as i32,
                        None,
                        operation.source_operation,
                        &mut errors,
                    );
                }

                for input in operation.phi_inputs.iter() {
                    Self::verify_use(
                        method,
                        &dominance,
                        &producers,
                        &roots,
                        input.value,
                        block.id,
                        operation_index as i32,
                        Some(input.predecessor),
                        operation.source_operation,
                        &mut errors,
                    );
                }
            }
        }

        VerificationResult::new(errors)
    }

    fn verify_ssa_edges(method: &SsaMethod, errors: &mut Vec<InvariantViolation>) {
        if !method.blocks.contains_key(&method.entry_block) {
            errors.push(InvariantViolation::new(
                "CFG001",
                "SSA 入口块不存在。",
                Some(method.entry_block),
                None,
            ));
        }

        for (key, block) in &method.blocks {
            if key != &block.id {
                errors.push(InvariantViolation::new(
                    "CFG002",
                    "块字典键与块 Id 不一致。",
                    Some(*key),
                    None,
                ));
            }

            let predecessors_unique: IndexSet<BlockId> =
                block.predecessors.iter().copied().collect();
            let successors_unique: IndexSet<BlockId> = block.successors.iter().copied().collect();
            if predecessors_unique.len() != block.predecessors.len()
                || successors_unique.len() != block.successors.len()
            {
                errors.push(InvariantViolation::new(
                    "CFG005",
                    "predecessor/successor 中存在重复块。",
                    Some(block.id),
                    None,
                ));
            }

            for successor in block.successors.iter() {
                let has_reverse = method
                    .blocks
                    .get(successor)
                    .is_some_and(|target| target.predecessors.contains(&block.id));
                if !has_reverse {
                    errors.push(InvariantViolation::new(
                        "CFG006",
                        "successor 缺少反向 predecessor。",
                        Some(block.id),
                        None,
                    ));
                }
            }

            for predecessor in block.predecessors.iter() {
                let has_forward = method
                    .blocks
                    .get(predecessor)
                    .is_some_and(|source| source.successors.contains(&block.id));
                if !has_forward {
                    errors.push(InvariantViolation::new(
                        "CFG007",
                        "predecessor 缺少正向 successor。",
                        Some(block.id),
                        None,
                    ));
                }
            }
        }
    }

    fn verify_phi_alignment(
        block: &khymics_core::ir::SsaBlock,
        operation: &khymics_core::ir::SsaOperation,
        errors: &mut Vec<InvariantViolation>,
    ) {
        if operation.opcode == MachineOpcode::Phi {
            let incoming: Vec<BlockId> = operation
                .phi_inputs
                .iter()
                .map(|input| input.predecessor)
                .collect();
            if incoming.as_slice() != block.predecessors.as_ref() {
                errors.push(InvariantViolation::new(
                    "SSA011",
                    "phi incoming 必须按 predecessor 顺序一一对齐。",
                    Some(block.id),
                    Some(operation.source_operation),
                ));
            }
        } else if !operation.phi_inputs.is_empty() {
            errors.push(InvariantViolation::new(
                "SSA012",
                "非 phi 操作携带了 phi incoming。",
                Some(block.id),
                Some(operation.source_operation),
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_use(
        method: &SsaMethod,
        dominance: &DominanceInfo,
        producers: &IndexMap<SsaValueId, Producer>,
        roots: &IndexSet<SsaValueId>,
        value: SsaValueId,
        use_block: BlockId,
        use_index: i32,
        phi_predecessor: Option<BlockId>,
        operation: OperationId,
        errors: &mut Vec<InvariantViolation>,
    ) {
        if !method.values.contains_key(&value) {
            errors.push(InvariantViolation::new(
                "SSA013",
                Arc::from(format!("使用 {}，但值表中不存在。", value)),
                Some(use_block),
                Some(operation),
            ));
            return;
        }

        if roots.contains(&value) {
            return;
        }

        let Some(producer) = producers.get(&value) else {
            errors.push(InvariantViolation::new(
                "SSA014",
                Arc::from(format!("使用 {}，但没有定义。", value)),
                Some(use_block),
                Some(operation),
            ));
            return;
        };

        let endpoint = phi_predecessor.unwrap_or(use_block);
        let dominates = producer.block == endpoint || dominance.dominates(producer.block, endpoint);
        if !dominates
            || (phi_predecessor.is_none()
                && producer.block == use_block
                && producer.operation_index >= use_index)
        {
            errors.push(InvariantViolation::new(
                "SSA015",
                Arc::from(format!("{} 的定义不支配该使用。", value)),
                Some(use_block),
                Some(operation),
            ));
        }
    }
}
