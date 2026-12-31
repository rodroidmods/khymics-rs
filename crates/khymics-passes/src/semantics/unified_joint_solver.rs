//! Port of `Khymics.Decompiler/Semantics/JointSolver/UnifiedJointSolver.cs`.
//!
//! 统一 SSA / 语义层联合求解（Phase 2C）：
//! 1. 线性求解 Alloca 地址（`JointAnalysisState`）
//! 2. 帧字字段 / FGS 实参 / 动态 Alloca 转发（`ByteExactFrameAndAllocaForwarder`）
//! 3. 返回寄存器绑定收尾（`CallResultRegisterBinding` + `LateSecondReturnLaneFolding`）
//! 4. 位片/寄存器格收尾（`BitSliceRegisterLattice`）
//! 一轮里 newRegisterReturns>0 时再跑一轮位片层；最多 4 轮，直到一轮无折叠。
//!
//! NOTE(port): 跨族约定签名（见报告）：
//! - F6 `CallResultRegisterBinding.apply(method, abi, fields) -> (SemanticMethod, i32 bound)`
//! - F6 `LateSecondReturnLaneFolding.apply(method, abi, finalize) -> LateSecondReturnLaneFoldingResult{method, folded}`
//! - F8 `DeadLocalElimination.apply(method) -> DeadLocalEliminationResult{method, ..}`

use std::sync::Arc;

use khymics_core::ir::SemanticMethod;

use super::bit_slice_register_lattice::BitSliceRegisterLattice;
use super::byte_exact_frame_and_alloca_forwarder::ByteExactFrameAndAllocaForwarder;
use super::joint_analysis_state::JointAnalysisState;
use super::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup};

use crate::analysis::byte_partitioned_memory_ssa::BytePartitionedMemorySsa;

#[derive(Clone, Debug)]
pub struct UnifiedJointSolveResult {
    pub method: SemanticMethod,
    pub folded: i32,
    pub rounds: i32,
}

impl UnifiedJointSolveResult {
    pub fn new(method: SemanticMethod, folded: i32, rounds: i32) -> Self {
        Self {
            method,
            folded,
            rounds,
        }
    }
}

pub struct UnifiedJointSolver;

const MAX_ROUNDS: i32 = 4;

impl UnifiedJointSolver {
    pub fn solve(
        method: SemanticMethod,
        fields: Option<Arc<dyn IInstanceFieldLookup>>,
        abi: Option<Arc<dyn AbiLayoutClassifier>>,
        memory_ssa: Option<Arc<BytePartitionedMemorySsa>>,
        include_first_word: bool,
        finalize_late_returns: bool,
    ) -> UnifiedJointSolveResult {
        let mut current = super::delegate_begin_invoke::DelegateBeginInvoke::recover_arguments(
            method,
            fields.as_deref(),
        );
        let mut total_folded = 0i32;
        let mut rounds = 0i32;

        for round in 0..MAX_ROUNDS {
            rounds += 1;
            let mut round_folded = 0i32;

            // 1. 线性求解 alloca 地址 + 帧字转发 / alloca 转发。
            let state = JointAnalysisState::build(
                current.clone(),
                fields.clone(),
                abi.clone(),
                memory_ssa.clone(),
            );
            let (after_frame, frame_folded) = ByteExactFrameAndAllocaForwarder::apply(&state);
            if frame_folded > 0 {
                current = super::dead_local_elimination::DeadLocalElimination::apply(after_frame);
                round_folded += frame_folded;
            }

            // 2. 返回寄存器绑定收尾（HFA / 9-16B 两寄存器返回）。
            let mut new_register_returns = 0i32;
            let bound_result =
                super::call_result_register_binding::CallResultRegisterBinding::apply(
                    current.clone(),
                    abi.as_deref(),
                    fields.as_deref(),
                );
            if bound_result.bound > 0 {
                current = bound_result.method;
                round_folded += bound_result.bound;
                new_register_returns += bound_result.bound;
            }

            let late_returns =
                super::late_second_return_lane_folding::LateSecondReturnLaneFolding::apply(
                    current.clone(),
                    abi.as_deref(),
                    finalize_late_returns && round == MAX_ROUNDS - 1,
                );
            if late_returns.folded > 0 {
                current = late_returns.method;
                round_folded += late_returns.folded;
                new_register_returns += late_returns.folded;
            }

            // 3. 位片收尾（load.compound_part 标量化 + Nullable 载荷 + 首词/整寄存器浮点读取）。
            let (after_bits, bits_folded) = BitSliceRegisterLattice::apply(
                &current,
                fields.as_deref(),
                include_first_word && round == 0,
                new_register_returns > 0,
            );
            if bits_folded > 0 {
                current = super::dead_local_elimination::DeadLocalElimination::apply(after_bits);
                round_folded += bits_folded;
            }

            total_folded += round_folded;
            if round_folded == 0 {
                break;
            }
        }

        // 收尾：迟到的第二返回 lane 归并后补一趟位片层。
        if finalize_late_returns {
            let final_late =
                super::late_second_return_lane_folding::LateSecondReturnLaneFolding::apply(
                    current.clone(),
                    abi.as_deref(),
                    true,
                );
            let changed = final_late.folded > 0 || !std::ptr::eq(&final_late.method, &current);
            if changed {
                current = final_late.method;
                if final_late.folded > 0 {
                    let (post_final, post_folded) =
                        BitSliceRegisterLattice::apply(&current, fields.as_deref(), false, true);
                    current = if post_folded > 0 {
                        super::dead_local_elimination::DeadLocalElimination::apply(post_final)
                    } else {
                        post_final
                    };
                    total_folded += final_late.folded + post_folded;
                }
            }
        }

        current = super::delegate_end_invoke::DelegateEndInvoke::fold_unbox(
            current,
            fields.as_deref(),
        );
        UnifiedJointSolveResult::new(current, total_folded, rounds)
    }
}
