//! x86-64 machine analysis stage (`X64MachineAnalysisStage`), mirroring
//! `Arm32MachineAnalysisStage`: decode with `X64InstructionDecoder` and lift
//! with `X64Lifter` / `X64LiftOptions`.

use std::sync::Arc;

use khymics_core::ir::MachineMethod;
use khymics_core::model::{CancellationToken, TargetAbi, TargetArchitecture};
use khymics_frontend::disasm::arm64_control_flow_graph::ControlFlowGraphOptions;
use khymics_frontend::disasm::instruction_model::IInstructionDecoder;
use khymics_frontend::disasm::method_boundaries::IMethodBoundaryProvider;
use khymics_frontend::disasm::tail_unmerging::TailUnmergePlan;
use khymics_frontend::disasm::x64::abi::X64Abi;
use khymics_frontend::disasm::x64::decoder::X64InstructionDecoder;
use khymics_frontend::disasm::x64::lift::{X64LiftOptions, X64Lifter};

use super::pipeline_contracts::{
    IMachineAnalysisStage, MethodAnalysisRequest, PipelineError, PipelineResult, throw_if_cancelled,
};

pub struct X64MachineAnalysisStage {
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    lifter: X64Lifter,
}

impl X64MachineAnalysisStage {
    pub fn new(decoder: Arc<dyn IInstructionDecoder + Send + Sync>) -> Self {
        Self {
            decoder,
            lifter: X64Lifter::new(None),
        }
    }

    pub fn with_abi(
        decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
        abi: &TargetAbi,
    ) -> Self {
        Self {
            decoder,
            lifter: X64Lifter::new(Some(X64Abi::new(abi))),
        }
    }

    pub fn with_x64_decoder() -> Self {
        Self::new(Arc::new(X64InstructionDecoder::new()))
    }
}

fn clone_graph_options(options: &ControlFlowGraphOptions) -> ControlFlowGraphOptions {
    ControlFlowGraphOptions {
        treat_targets_outside_method_as_tail_calls: options
            .treat_targets_outside_method_as_tail_calls,
        treat_register_branches_as_tail_calls: options.treat_register_branches_as_tail_calls,
        no_return_targets: options.no_return_targets.clone(),
        exception_regions: options.exception_regions.clone(),
        outlined_thunks: options.outlined_thunks.clone(),
        call_clones: options.call_clones.clone(),
        jump_tables: options.jump_tables.clone(),
        jump_table_registry: options.jump_table_registry.clone(),
    }
}

impl IMachineAnalysisStage for X64MachineAnalysisStage {
    fn analyze(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MachineMethod> {
        if request.abi.architecture != TargetArchitecture::X64 {
            return Err(PipelineError::not_supported(format!(
                "X64MachineAnalysisStage 不支持 {:?}。",
                request.abi.architecture
            )));
        }
        throw_if_cancelled(cancellation_token)?;
        let decoded = self
            .decoder
            .decode(&request.bytes, request.entry_address, 0);
        throw_if_cancelled(cancellation_token)?;
        let context = request.arm64_context();
        let boundaries: Option<Arc<dyn IMethodBoundaryProvider>> = context
            .as_ref()
            .and_then(|context| context.boundaries.clone())
            .map(|arc| {
                let coerced: Arc<dyn IMethodBoundaryProvider> = arc;
                coerced
            });
        let graph_options = context
            .as_ref()
            .and_then(|context| context.graph_options.as_deref())
            .map(clone_graph_options);
        let empty_unmerge: Vec<TailUnmergePlan> = Vec::new();
        let unmerge = context
            .as_ref()
            .map(|context| context.unmerge.as_ref().clone())
            .unwrap_or(empty_unmerge);
        let options = X64LiftOptions {
            abi: Some(request.abi.clone()),
            boundaries,
            graph_options,
            unmerge,
            returns_void: false,
        };
        Ok(self.lifter.lift_decoded(
            request.method.clone(),
            request.entry_address,
            &decoded,
            Some(&options),
        ))
    }
}
