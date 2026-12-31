//! Port of `Khymics.Decompiler/Analysis/Origins/MethodOriginState.cs`.
//!
//! 一次方法分析期间的来源事实与根的定性：同一份 SSA 只算一份，重新提升之后是另一份 SSA，旧的弃掉。

use std::hash::{Hash, Hasher};

use khymics_core::ir::{SsaMethod, SsaOperation};

use super::origin_analysis::OriginFacts;
use super::origin_types::OriginTypes;

pub struct MethodOriginState {
    method_id: Option<usize>,
    /// 内容指纹：重提升时同一个 `SsaMethod` 变量的地址不变（`*ssa = build(...)`），
    /// 只看地址会误把旧 SSA 的事实当成新 SSA 的（C# 换的是对象引用，引用相等能认出来）。
    method_fingerprint: Option<u64>,
    facts: Option<OriginFacts>,
    types: Option<OriginTypes>,
}

fn hash_operation(operation: &SsaOperation, hasher: &mut impl Hasher) {
    operation.source_operation.0.hash(hasher);
    operation.opcode.hash(hasher);
    operation.address.hash(hasher);
    operation.inputs.len().hash(hasher);
    for input in operation.inputs.iter() {
        input.0.hash(hasher);
    }
    operation.outputs.len().hash(hasher);
    for output in operation.outputs.iter() {
        output.0.hash(hasher);
    }
    operation.kills.len().hash(hasher);
    for kill in operation.kills.iter() {
        kill.0.hash(hasher);
    }
    operation.phi_inputs.len().hash(hasher);
    for phi in operation.phi_inputs.iter() {
        phi.predecessor.0.hash(hasher);
        phi.value.0.hash(hasher);
    }
    operation.memory_input.map(|memory| memory.0).hash(hasher);
    operation.memory_output.map(|memory| memory.0).hash(hasher);
    match &operation.attributes {
        Some(attributes) => {
            attributes.len().hash(hasher);
            for (key, value) in attributes.iter() {
                key.hash(hasher);
                value.hash(hasher);
            }
        }
        None => 0usize.hash(hasher),
    }
}

fn method_fingerprint(method: &SsaMethod) -> u64 {
    let mut hasher = rustc_hash::FxHasher::default();
    method.method.declaring_type.namespace.hash(&mut hasher);
    method.method.declaring_type.name.hash(&mut hasher);
    method.method.name.hash(&mut hasher);
    method.entry_block.0.hash(&mut hasher);
    method.entry_address.hash(&mut hasher);
    method.blocks.len().hash(&mut hasher);
    for (id, block) in &method.blocks {
        id.0.hash(&mut hasher);
        block.operations.len().hash(&mut hasher);
        for operation in block.operations.iter() {
            hash_operation(operation, &mut hasher);
        }
        block.predecessors.len().hash(&mut hasher);
        for predecessor in block.predecessors.iter() {
            predecessor.0.hash(&mut hasher);
        }
        block.successors.len().hash(&mut hasher);
        for successor in block.successors.iter() {
            successor.0.hash(&mut hasher);
        }
    }
    method.values.len().hash(&mut hasher);
    for (id, value) in &method.values {
        id.0.hash(&mut hasher);
        value.width.hash(&mut hasher);
        value.variable.hash(&mut hasher);
        value.version.hash(&mut hasher);
    }
    hasher.finish()
}

impl MethodOriginState {
    pub fn new() -> Self {
        Self {
            method_id: None,
            method_fingerprint: None,
            facts: None,
            types: None,
        }
    }

    /// 这份 SSA 的事实与定性；`types` 按事实造定性（没有布局查询时给空）。
    pub fn for_method<'s>(
        &'s mut self,
        method: &'s SsaMethod,
        types: impl FnOnce(&OriginFacts) -> Option<OriginTypes>,
    ) -> (&'s OriginFacts, Option<&'s OriginTypes>) {
        let method_id = method as *const SsaMethod as usize;
        let fingerprint = method_fingerprint(method);
        if self.facts.is_none()
            || self.method_id != Some(method_id)
            || self.method_fingerprint != Some(fingerprint)
        {
            let facts = OriginFacts::run(method);
            self.types = types(&facts);
            self.facts = Some(facts);
            self.method_id = Some(method_id);
            self.method_fingerprint = Some(fingerprint);
        }

        (self.facts.as_ref().unwrap(), self.types.as_ref())
    }
}

impl Default for MethodOriginState {
    fn default() -> Self {
        Self::new()
    }
}
