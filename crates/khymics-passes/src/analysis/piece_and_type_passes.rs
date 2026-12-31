//! Port of `Khymics.Decompiler/Analysis/PieceAndTypePasses.cs`.

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{MachineOpcode, OperationId, SsaOperation, SsaValueId};

use super::constant_folding::ssa_attribute;
use super::ssa_pass_infrastructure::{SsaPass, SsaPassContext};

pub struct PieceSubpieceSimplificationPass;

impl SsaPass for PieceSubpieceSimplificationPass {
    fn name(&self) -> &str {
        "piece-subpiece"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        let mut producers: IndexMap<SsaValueId, SsaOperation> = IndexMap::new();
        for operation in context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            for output in operation.outputs.iter() {
                producers
                    .entry(*output)
                    .or_insert_with(|| operation.clone());
            }
        }
        let mut replacements: IndexMap<OperationId, SsaValueId> = IndexMap::new();
        for operation in context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.opcode == MachineOpcode::Piece
                && operation.inputs.len() == 1
                && operation.outputs.len() == 1
            {
                replacements.insert(operation.source_operation, operation.inputs[0]);
                continue;
            }

            // `dup vd.4s, vn.s[i]` 也是 Subpiece，但目的寄存器的每一条 lane 都是那个元素。
            // `smov`（sign-extend="true"）和窄 `umov`（element-width < outputWidth）也不能收成原样拷贝。
            if operation.opcode != MachineOpcode::Subpiece
                || operation.inputs.is_empty()
                || operation.outputs.len() != 1
                || ssa_attribute(operation, "vector-splat") == Some("true")
            {
                continue;
            }

            let output_width = context.method().values[&operation.outputs[0]].width;
            let source = context.source_of(operation);
            let is_sign_extending_subpiece = ssa_attribute(operation, "sign-extend")
                == Some("true")
                || source.is_some_and(|source| {
                    source
                        .attributes
                        .get("sign-extend")
                        .is_some_and(|value| value.as_ref() == "true")
                });
            let element_width_text = ssa_attribute(operation, "element-width")
                .map(|value| value.to_string())
                .or_else(|| {
                    source.and_then(|source| {
                        source
                            .attributes
                            .get("element-width")
                            .map(|value| value.to_string())
                    })
                });
            let narrows_element = element_width_text
                .and_then(|text| text.trim().parse::<i32>().ok())
                .is_some_and(|element_width| element_width > 0 && element_width < output_width);
            if is_sign_extending_subpiece || narrows_element {
                continue;
            }

            let offset = Self::offset(context, operation);
            let input = operation.inputs[0];
            if offset == 0 && context.method().values[&input].width == output_width {
                replacements.insert(operation.source_operation, input);
                continue;
            }

            if offset >= 0
                && let Some(piece) = producers.get(&input).filter(|piece| {
                    piece.opcode == MachineOpcode::Piece
                        && ssa_attribute(piece, "vector-insert") != Some("true")
                        && ssa_attribute(piece, "preserve-other-bits") != Some("true")
                        && context.source_of(piece).is_none_or(|source| {
                            source
                                .attributes
                                .get("preserve-other-bits")
                                .is_none_or(|value| value.as_ref() != "true")
                        })
                })
                && let Some(selected) = Self::select_piece(context, piece, offset * 8, output_width)
            {
                replacements.insert(operation.source_operation, selected);
            }
        }

        if replacements.is_empty() {
            return false;
        }

        context.rewrite_operations(&|_, operation| match replacements
            .get(&operation.source_operation)
        {
            Some(input) => {
                let mut updated = operation.clone();
                updated.opcode = MachineOpcode::Copy;
                updated.inputs = std::sync::Arc::from(vec![*input]);
                updated.phi_inputs = std::sync::Arc::from(Vec::new());
                updated
            }
            None => operation.clone(),
        });
        true
    }
}

impl PieceSubpieceSimplificationPass {
    fn select_piece(
        context: &SsaPassContext,
        piece: &SsaOperation,
        bit_offset: i32,
        output_width: i32,
    ) -> Option<SsaValueId> {
        let mut cursor: i32 = 0;
        for index in (0..piece.inputs.len()).rev() {
            let input = piece.inputs[index];
            let width = context.method().values[&input].width;
            if cursor == bit_offset && width == output_width {
                return Some(input);
            }

            cursor += width;
        }

        None
    }

    fn offset(context: &SsaPassContext, operation: &SsaOperation) -> i32 {
        if operation.inputs.len() > 1
            && let Some(constant) = context.constants().get(&operation.inputs[1])
            && *constant <= i32::MAX as u64
        {
            return *constant as i32;
        }

        let source = context.source_of(operation);
        let text = source.and_then(|source| {
            source
                .attributes
                .iter()
                .find(|(key, _)| {
                    key.eq_ignore_ascii_case("offset")
                        || key.eq_ignore_ascii_case("subpiece.offset")
                })
                .map(|(_, value)| value.clone())
        });
        text.and_then(|text| text.trim().parse::<i32>().ok())
            .unwrap_or(-1)
    }
}

// IndexSet retained for signature parity with sibling passes.
#[allow(dead_code)]
fn _indexset_marker(_: &IndexSet<SsaValueId>) {}
