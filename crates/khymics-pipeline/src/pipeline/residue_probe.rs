//! 残留探针工厂适配器（依赖倒置落点，HANDOFF §13.4）：真探针
//! `khymics_emit::csharp_residue_probe::CSharpResidueProbe` 在 emit crate，
//! passes 不能反向依赖 emit；本适配器经 passes 侧 `ResidueProbeFactory`
//! trait 由会话装进 `StructuringOptions`，打分点与 C# 同口径（试发计数）。
//! 无工厂时结构化器回退近似桩（旧计数：每个 `RuntimeIntrinsic` 节点都计）。

use std::sync::Arc;

use khymics_core::ir::SemanticMethod;
use khymics_emit::csharp_residue_probe::CSharpResidueProbe;
use khymics_passes::structuring::structured_ast::StructuredStatement;
use khymics_passes::structuring::structuring_options::{ResidueProbe, ResidueProbeFactory};

/// C# `new CSharpResidueProbe(method)` 的工厂面（会话在 `StructuringOptions`
/// 上装本适配器；探针按方法构造、与 C# 一样每方法一份）。
pub struct EmitResidueProbeFactory;

impl ResidueProbeFactory for EmitResidueProbeFactory {
    fn probe_for(&self, method: &SemanticMethod) -> Arc<dyn ResidueProbe> {
        Arc::new(EmitResidueProbe(CSharpResidueProbe::new(method)))
    }
}

struct EmitResidueProbe(CSharpResidueProbe);

impl ResidueProbe for EmitResidueProbe {
    fn count(&self, statement: &StructuredStatement) -> i32 {
        self.0.count(statement)
    }
}
