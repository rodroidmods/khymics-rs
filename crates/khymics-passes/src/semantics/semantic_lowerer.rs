//! Port of `Khymics.Decompiler/Semantics/SemanticLowerer.cs` (77 lines).
//!
//! 将 SSA 降到稳定的语义 IR。所有外部地址知识均由解析接口注入。
//!
//! NOTE(port): C# 的 `OriginTrace.Remember` 签名 `(method, model, resolvers)`；
//! Rust 侧签名为 `(method, model, resolvers: Arc<...>, lookup)`，故此处构造
//! `Arc::new(resolvers.clone())` 并把实例字段适配器一并传入（见 `lower`）。

use std::sync::Arc;

use khymics_core::ir::{SemanticMethod, Signedness, SsaMethod, SsaValueId, TypeConstraint};

use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::runtime_operations::HelperAddressBindingTable;
use super::semantic_lowering_session::SemanticLoweringSession;
use super::semantic_resolvers::{ISemanticTypeModel, SemanticMethodModel, SemanticResolverSet};
use crate::analysis::origins::origin_trace::OriginTrace;

/// `IL2CPP_TRACE_SSA=1`：降层前把 SSA 逐条打出来（每颗值带寄存器、版本、宽度和类型），查定型 / 宽度从哪来时用。
fn trace_ssa_enabled() -> bool {
    crate::cached_env!("IL2CPP_TRACE_SSA") == Some("1")
}

pub struct SemanticLowerer {
    type_model: Arc<dyn ISemanticTypeModel>,
    resolvers: SemanticResolverSet,
    helper_bindings: HelperAddressBindingTable,
    jump_tables: Option<khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry>,
}

pub(crate) static C_LOWER_DESCRIBE: crate::prof::Counter = crate::prof::Counter::new("lower.describe");
pub(crate) static C_SESSION_NEW: crate::prof::Counter = crate::prof::Counter::new("lower.session_all");

impl SemanticLowerer {
    pub fn new(
        type_model: Arc<dyn ISemanticTypeModel>,
        resolvers: Option<SemanticResolverSet>,
        helper_bindings: Option<HelperAddressBindingTable>,
        jump_tables: Option<khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry>,
    ) -> Self {
        Self {
            type_model,
            resolvers: resolvers.unwrap_or_default(),
            helper_bindings: helper_bindings.unwrap_or_default(),
            jump_tables,
        }
    }

    /// 方法的签名模型（形参占哪些入口寄存器、隐藏实参）。来源引擎给根定性时用。
    pub fn describe(&self, method: &SsaMethod) -> SemanticMethodModel {
        C_LOWER_DESCRIBE.time(|| self.type_model.describe_method(method))
    }

    /// 降层用的解析器集合（调用目标、metadata usage……）。
    pub fn resolvers(&self) -> &SemanticResolverSet {
        &self.resolvers
    }

    pub fn lower(&self, method: &SsaMethod) -> SemanticMethod {
        if trace_ssa_enabled() {
            Self::dump_ssa(method);
        }

        if OriginTrace::enabled() {
            OriginTrace::remember(
                method,
                FullySharedGenericAbi::with_private_return_buffer(
                    method,
                    self.type_model.describe_method(method),
                ),
                Arc::new(self.resolvers.clone()),
                self.resolvers.fields_adapter(),
            );
        }

        C_SESSION_NEW.time(|| {
            SemanticLoweringSession::new(
                method,
                self.type_model.as_ref(),
                &self.resolvers,
                &self.helper_bindings,
                self.jump_tables.clone(),
            )
            .lower()
        })
    }

    fn dump_ssa(method: &SsaMethod) {
        fn value(method: &SsaMethod, id: SsaValueId) -> String {
            match method.values.get(&id) {
                Some(value) => format!(
                    "{}#{}:w{}:{}",
                    value.variable,
                    value.id.0,
                    value.width,
                    type_name(&value.ty),
                ),
                None => format!("?{}", id.0),
            }
        }
        fn type_name(ty: &TypeConstraint) -> String {
            match ty {
                TypeConstraint::Integer {
                    width, signedness, ..
                } => format!(
                    "i{}{}",
                    width,
                    match signedness {
                        Signedness::Signed => "s",
                        Signedness::Unsigned => "u",
                        _ => "",
                    },
                ),
                TypeConstraint::Float { width, .. } => format!("f{width}"),
                TypeConstraint::Unknown { .. } => "?".to_string(),
                other => format!("{other:?}"),
            }
        }

        eprintln!("[ssa] {}", method.method);
        let mut blocks: Vec<_> = method.blocks.values().collect();
        blocks.sort_by_key(|block| block.id.0);
        for block in blocks {
            eprintln!("[ssa] block {}", block.id.0);
            for operation in block.operations.iter() {
                let mnemonic = operation
                    .attributes
                    .as_ref()
                    .and_then(|attrs| attrs.get("mnemonic"));
                let phis = if operation.phi_inputs.is_empty() {
                    String::new()
                } else {
                    format!(
                        " φ({})",
                        operation
                            .phi_inputs
                            .iter()
                            .map(|input| format!(
                                "b{}:{}",
                                input.predecessor.0,
                                value(method, input.value)
                            ))
                            .collect::<Vec<_>>()
                            .join(", "),
                    )
                };
                eprintln!(
                    "[ssa]   {} = {}{:?}({}){}",
                    operation
                        .outputs
                        .iter()
                        .map(|output| value(method, *output))
                        .collect::<Vec<_>>()
                        .join(", "),
                    format!("{:?}", operation.opcode),
                    mnemonic.map(|name| format!("/{name}")).unwrap_or_default(),
                    operation
                        .inputs
                        .iter()
                        .map(|input| value(method, *input))
                        .collect::<Vec<_>>()
                        .join(", "),
                    phis,
                );
            }
        }
    }
}
