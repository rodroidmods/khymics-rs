//! Port of `Khymics.Decompiler/Semantics/OriginSemanticFrame.cs`.
//!
//! 帧模型（`FrameContents`）配上语义层此刻已解出的调用：机器层解不出目标的调用（接口 / 虚分派的 blr、经 RGCTX 取方法指针的调用）
//! 在语义层解出之后，它的返回类型和形参类型就是事实（`OriginTypes.FrameWith`）。各处消费者都问同一份，
//! 按语义方法的实例缓存；缓存归当前方法的环境所有（`OriginScope.FramesOf`），离开环境即清。
//!
//! NOTE(port): C# 的 `Dictionary<SsaOperation, Call>`（引用相等）改用 `operation_match_key`
//! 的值身份（跨克隆边界同一条运算）。调用表与解析闭包由 `FrameContents` 自己持有（`Arc`），
//! 随环境清空一起释放（以前用 `Box::leak` 桥接生命周期，每方法漏掉整张调用表）。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    MachineOpcode, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SsaOperation,
};
use khymics_frontend::disasm::tail_unmerging::TailUnmerging;

use crate::analysis::origins::frame_contents::FrameContents;
use crate::analysis::origins::origin_analysis::OriginFacts;
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::origins::origin_types::OriginTypes;
use crate::analysis::specialization::runtime_specializer::{
    OperationMatchKey, operation_match_key,
};

pub struct OriginSemanticFrame;

pub type SemanticCallMap = IndexMap<OperationMatchKey, Arc<SemanticExpression>>;

impl OriginSemanticFrame {
    /// 语义层的调用结点按调用指令索引：结点的证据里正好一条调用指令的才认；同一条指令对上几个结点时取第一个。
    pub fn calls(facts: &OriginFacts, method: &SemanticMethod) -> SemanticCallMap {
        let mut calls: SemanticCallMap = IndexMap::default();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                    if matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
                        for operation in facts.calls_in(&expression.evidence) {
                            calls
                                .entry(operation_match_key(&operation))
                                .or_insert_with(|| Arc::new(expression.clone()));
                        }
                    }
                });
            }
        }

        // 拆尾拷贝（TailUnmerging）产生的同源机器调用可能已被派发折叠从语义层摘掉，但仍在机器 SSA 中存在：
        // 若同一原始指令地址在语义层只对应同一个方法签名，把该调用信息同步补给已折叠的拷贝，使帧模型各路径一致。
        let mut by_original: IndexMap<u64, Option<Arc<SemanticExpression>>> = IndexMap::new();
        for (key, call) in calls.iter() {
            let address = key.0;
            if address == 0 {
                continue;
            }
            let physical = TailUnmerging::original_address(address);
            match by_original.get(&physical) {
                None => {
                    by_original.insert(physical, Some(call.clone()));
                }
                Some(Some(seen)) => {
                    let seen_method = call_method(seen);
                    if seen_method != call_method(call) {
                        by_original.insert(physical, None);
                    }
                }
                Some(None) => {}
            }
        }

        for block in facts.method().blocks.values() {
            for operation in block.operations.iter() {
                if operation.opcode != MachineOpcode::Call {
                    continue;
                }
                let key = operation_match_key(operation);
                if calls.contains_key(&key) {
                    continue;
                }
                let Some(agreed) =
                    by_original.get(&TailUnmerging::original_address(operation.address))
                else {
                    continue;
                };
                if let Some(agreed) = agreed {
                    calls.insert(key, agreed.clone());
                }
            }
        }

        calls
    }

    /// 这个语义方法此刻的帧内容。不在这份事实的环境里问（没有地方记）就每次现算。
    /// NOTE(port): 返回 `Rc` 共享缓存项，避免每次调用 `shallow_clone` 整份帧。
    pub fn for_frame(
        facts: &OriginFacts,
        types: &OriginTypes,
        method: &SemanticMethod,
    ) -> std::rc::Rc<FrameContents<'static>> {
        if let Some(contents) = OriginScope::with_frame(facts, method, |frame| frame.clone()) {
            return contents;
        }

        let calls: Arc<SemanticCallMap> = Arc::new(Self::calls(facts, method));
        let resolved: Arc<dyn Fn(&SsaOperation) -> Option<SemanticExpression> + 'static> =
            Arc::new(move |operation: &SsaOperation| {
                calls
                    .get(&operation_match_key(operation))
                    .map(|call| (**call).clone())
            });
        let frame = std::rc::Rc::new(types.frame_with(resolved));
        OriginScope::put_frame(facts, method, frame.clone());
        frame
    }
}

fn call_method(call: &SemanticExpression) -> Option<khymics_core::model::MethodKey> {
    match &call.kind {
        SemanticExpressionKind::Call { method, .. } => method.clone(),
        _ => None,
    }
}
