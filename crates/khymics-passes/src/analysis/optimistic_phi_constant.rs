//! Port of `Khymics.Decompiler/Analysis/OptimisticPhiConstantPass.cs`.
//!
//! 乐观的 φ 常量传播（Wegman–Zadeck 的 φ 规则，不剪不可达边）。这里沿 φ 与可折叠运算的依赖图求不动点：
//! 值先当「还没定下来」，φ 的输入里没定下来的不算、定下来的都等于同一个常量，φ 就是那个常量；
//! 可折叠运算按 `ConstantFoldingPass::try_evaluate_with` 在格上求值；别的定义、没有定义的值都是变化值。

use std::collections::VecDeque;
use std::sync::OnceLock;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{MachineOpcode, SsaOperation, SsaValueId};

use super::constant_folding::ConstantFoldingPass;
use super::ssa_pass_infrastructure::{SsaPass, SsaPassContext};

pub struct OptimisticPhiConstantPass;

fn disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| crate::cached_env!("IL2CPP_NO_OPTIMISTIC_PHI") == Some("1"))
}

impl SsaPass for OptimisticPhiConstantPass {
    fn name(&self) -> &str {
        "optimistic-phi-constant"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        if disabled() {
            return false;
        }

        let phis: Vec<SsaOperation> = context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .filter(|operation| {
                operation.opcode == MachineOpcode::Phi
                    && operation.outputs.len() == 1
                    && operation.memory_output.is_none()
                    && !operation.phi_inputs.is_empty()
                    && !context.constants().contains_key(&operation.outputs[0])
            })
            .cloned()
            .collect();
        if phis.is_empty() {
            return false;
        }

        let roots: Vec<SsaValueId> = phis.iter().map(|operation| operation.outputs[0]).collect();
        let solved = Self::solve(context, &roots);
        let found: IndexMap<SsaValueId, u64> = phis
            .iter()
            .filter_map(|operation| {
                solved
                    .get(&operation.outputs[0])
                    .map(|value| (operation.outputs[0], *value))
            })
            .collect();
        if found.is_empty() {
            return false;
        }

        context.update_constants(&found);
        context.rewrite_operations(&|_, operation| {
            if operation.opcode == MachineOpcode::Phi
                && operation.outputs.len() == 1
                && found.contains_key(&operation.outputs[0])
            {
                SsaPassContext::folded_constant(operation)
            } else {
                operation.clone()
            }
        });
        true
    }
}

impl OptimisticPhiConstantPass {
    /// 从 `roots` 往回的依赖图上求格不动点，返回定为常量的值。
    fn solve(context: &SsaPassContext, roots: &[SsaValueId]) -> IndexMap<SsaValueId, u64> {
        let mut definitions: IndexMap<SsaValueId, SsaOperation> = IndexMap::new();
        for operation in context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            for output in operation.outputs.iter() {
                definitions
                    .entry(*output)
                    .or_insert_with(|| operation.clone());
            }
        }

        let known = context.constants();
        let mut slice: IndexSet<SsaValueId> = IndexSet::new();
        let mut users: IndexMap<SsaValueId, Vec<SsaValueId>> = IndexMap::new();
        let mut pending: Vec<SsaValueId> = roots.to_vec();
        while let Some(value) = pending.pop() {
            if !slice.insert(value) || known.contains_key(&value) {
                continue;
            }
            let Some(definition) = definitions.get(&value) else {
                continue;
            };

            for input in Self::inputs(definition) {
                users.entry(input).or_default().push(value);
                pending.push(input);
            }
        }

        // 缺席 = 还没定下来；null = 变化值。
        let mut state: IndexMap<SsaValueId, Option<u64>> = IndexMap::new();
        for value in &slice {
            if let Some(constant) = known.get(value) {
                state.insert(*value, Some(*constant));
            }
        }

        let mut work: VecDeque<SsaValueId> = slice
            .iter()
            .copied()
            .filter(|value| !known.contains_key(value))
            .collect();
        let mut queued: IndexSet<SsaValueId> = work.iter().copied().collect();
        while let Some(value) = work.pop_front() {
            queued.shift_remove(&value);
            let (settled, next) = match definitions.get(&value) {
                Some(definition) => Self::evaluate(context, definition, &state),
                None => (true, None),
            };
            if !settled || state.get(&value) == Some(&next) {
                continue;
            }

            // 只往下走：未定 → 常量 → 变化值；常量改成另一个常量也是变化值。
            let new_state = if state.contains_key(&value) {
                None
            } else {
                next
            };
            state.insert(value, new_state);
            if let Some(value_users) = users.get(&value).cloned() {
                for user in value_users {
                    if !known.contains_key(&user)
                        && state.get(&user) != Some(&None)
                        && queued.insert(user)
                    {
                        work.push_back(user);
                    }
                }
            }
        }

        state
            .iter()
            .filter_map(|(key, value)| {
                value.and_then(|constant| {
                    if known.contains_key(key) {
                        None
                    } else {
                        Some((*key, constant))
                    }
                })
            })
            .collect()
    }

    fn inputs(operation: &SsaOperation) -> Vec<SsaValueId> {
        if operation.opcode == MachineOpcode::Phi {
            operation
                .phi_inputs
                .iter()
                .map(|input| input.value)
                .collect()
        } else if Self::evaluable(operation) {
            operation.inputs.to_vec()
        } else {
            Vec::new()
        }
    }

    fn evaluable(operation: &SsaOperation) -> bool {
        operation.outputs.len() == 1
            && operation.memory_output.is_none()
            && ConstantFoldingPass::is_foldable(operation.opcode)
    }

    /// (Settled=false) 还有输入没定下来；Value=null 是变化值。
    fn evaluate(
        context: &SsaPassContext,
        operation: &SsaOperation,
        state: &IndexMap<SsaValueId, Option<u64>>,
    ) -> (bool, Option<u64>) {
        if operation.opcode == MachineOpcode::Phi {
            if operation.memory_output.is_some() {
                return (true, None);
            }

            let mut agreed: Option<u64> = None;
            for input in operation.phi_inputs.iter() {
                let Some(value) = state.get(&input.value) else {
                    continue;
                };

                match value {
                    None => return (true, None),
                    Some(v) => {
                        if agreed.is_some_and(|agreed| agreed != *v) {
                            return (true, None);
                        }
                        agreed = Some(*v);
                    }
                }
            }

            return match agreed {
                None => (false, None),
                Some(v) => (true, Some(v)),
            };
        }

        if !Self::evaluable(operation) {
            return (true, None);
        }

        let mut inputs: IndexMap<SsaValueId, u64> = IndexMap::new();
        for input in operation.inputs.iter() {
            let Some(value) = state.get(input) else {
                return (false, None);
            };

            match value {
                None => return (true, None),
                Some(v) => {
                    inputs.insert(*input, *v);
                }
            }
        }

        match ConstantFoldingPass::try_evaluate_with(context, operation, &inputs) {
            Some(result) => (true, Some(result)),
            None => (true, None),
        }
    }
}
