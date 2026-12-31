//! AArch32 machine analysis stage (`Arm32MachineAnalysisStage`) and the
//! architecture dispatcher (`ArchMachineAnalysisStage`) that picks between
//! the arm64 and arm32 stages from `request.abi.architecture`.

use std::sync::Arc;

use khymics_core::ir::MachineMethod;
use khymics_core::model::{CancellationToken, TargetArchitecture};
use khymics_frontend::disasm::aarch32::decoder::ExarmoArm32Decoder;
use khymics_frontend::disasm::aarch32::lifter::Arm32Lifter;
use khymics_frontend::disasm::instruction_model::IInstructionDecoder;

use super::arm64_machine_analysis_stage::{Arm64AnalysisContext, Arm64MachineAnalysisStage};
use super::pipeline_contracts::{
    IMachineAnalysisStage, MethodAnalysisRequest, PipelineError, PipelineResult, throw_if_cancelled,
};

pub struct Arm32MachineAnalysisStage {
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    lifter: Arm32Lifter,
}

impl Arm32MachineAnalysisStage {
    pub fn new(decoder: Arc<dyn IInstructionDecoder + Send + Sync>) -> Self {
        Self {
            decoder,
            lifter: Arm32Lifter::new(None),
        }
    }

    pub fn with_exarmo_decoder() -> Self {
        Self::new(Arc::new(ExarmoArm32Decoder::new()))
    }
}

impl IMachineAnalysisStage for Arm32MachineAnalysisStage {
    fn analyze(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MachineMethod> {
        if request.abi.architecture != TargetArchitecture::Arm32 {
            return Err(PipelineError::not_supported(format!(
                "Arm32MachineAnalysisStage 不支持 {:?}。",
                request.abi.architecture
            )));
        }
        throw_if_cancelled(cancellation_token)?;
        let context = request.arm64_context();
        let thumb = context
            .as_ref()
            .and_then(|context| context.boundaries.as_ref())
            .and_then(|boundaries| boundaries.try_get_method(request.entry_address))
            .map(|boundary| boundary.thumb)
            .unwrap_or(false);
        // The decoder picks A32/T32 from bit 0 of the entry address.
        let entry = request.entry_address | u64::from(thumb);
        let decoded = self.decoder.decode(&request.bytes, entry, 0);
        throw_if_cancelled(cancellation_token)?;
        let boundaries_ref = context
            .as_ref()
            .and_then(|context| context.boundaries.as_ref())
            .map(|arc| &**arc as &dyn khymics_frontend::disasm::method_boundaries::IMethodBoundaryProvider);
        let graph_options_ref = context
            .as_ref()
            .and_then(|context| context.graph_options.as_deref());
        let empty_unmerge: Vec<khymics_frontend::disasm::tail_unmerging::TailUnmergePlan> =
            Vec::new();
        let lifted = self.lifter.lift_decoded(
            request.method.clone(),
            request.entry_address,
            &decoded,
            boundaries_ref,
            graph_options_ref,
            context
                .as_ref()
                .and_then(|context| context.read_instruction.clone()),
            context
                .as_ref()
                .and_then(|context| context.read_constant.clone()),
            context
                .as_ref()
                .map(|context| context.unmerge.as_slice())
                .unwrap_or(&empty_unmerge),
            context
                .as_ref()
                .and_then(|context| context.classify_empty_ret.clone()),
        );
        Ok(lifted)
    }
}

/// Picks the arm64, arm32, or x64 machine analysis stage from the request's ABI.
pub struct ArchMachineAnalysisStage {
    arm64: Arc<Arm64MachineAnalysisStage>,
    arm32: Arc<Arm32MachineAnalysisStage>,
    x64: Arc<super::x64_machine_analysis_stage::X64MachineAnalysisStage>,
}

impl ArchMachineAnalysisStage {
    pub fn new(
        arm64: Arc<Arm64MachineAnalysisStage>,
        arm32: Arc<Arm32MachineAnalysisStage>,
        x64: Arc<super::x64_machine_analysis_stage::X64MachineAnalysisStage>,
    ) -> Self {
        Self { arm64, arm32, x64 }
    }
}

impl IMachineAnalysisStage for ArchMachineAnalysisStage {
    fn analyze(
        &self,
        request: &MethodAnalysisRequest,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<MachineMethod> {
        match request.abi.architecture {
            TargetArchitecture::Arm32 => self.arm32.analyze(request, cancellation_token),
            TargetArchitecture::X64 => self.x64.analyze(request, cancellation_token),
            _ => self.arm64.analyze(request, cancellation_token),
        }
    }
}

#[allow(dead_code)]
fn _uses_context(_: &Arm64AnalysisContext) {}
