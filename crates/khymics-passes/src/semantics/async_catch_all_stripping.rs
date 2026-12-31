//! Port of `Khymics.Decompiler/Semantics/AsyncCatchAllStripping.cs`.
//!
//! async 状态机的 `MoveNext` 整段裹在编译器的 `catch (Exception ex) { state = -2; builder.SetException(ex); }` 里。
//! 源码里没有这层：异常从 async 方法体里抛出去，就是交给返回的 Task。用户自己的 finally / catch 再抛时，经异常边落到的
//! 正是这层 catch-all，于是「再抛」在 IR 里不是方法出口——finally 落地点、leave 目标分派的折叠都按出口认它，认不出来。
//!
//! 在这些折叠之前把指向编译器 catch-all 落地点（沿正常流走到 state = -2 再把异常交给 builder 的那种）的异常边摘掉，用户区域的形状就与普通
//! 方法一样。只作用于状态机类型上的 MoveNext。落地点块本身留着（变成不可达），折回宿主时
//! 由 `AsyncStateMachineGraph` 按入口重走，不会再走进去。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{SemanticBlock, SemanticMethod};

use super::async_state_machine_graph::AsyncStateMachineGraph;
use super::display_class_lambda_folding::DisplayClassLambdaFolding;

#[derive(Clone, Debug)]
pub struct AsyncCatchAllStrippingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct AsyncCatchAllStripping;

impl AsyncCatchAllStripping {
    pub fn apply(method: SemanticMethod) -> AsyncCatchAllStrippingResult {
        // Cross-family (F3): `DisplayClassLambdaFolding.IsStateMachineName`.
        let declaring_name = &method.method.declaring_type.name;
        let is_move_next =
            method.method.name.as_ref() == "MoveNext" || method.method.name.ends_with(".MoveNext");
        if !DisplayClassLambdaFolding::is_state_machine_name(Some(declaring_name)) || !is_move_next
        {
            return AsyncCatchAllStrippingResult { method, folded: 0 };
        }

        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let pads = AsyncStateMachineGraph::find_compiler_catch_all_pads(&blocks);
        if pads.is_empty() {
            return AsyncCatchAllStrippingResult { method, folded: 0 };
        }

        let mut folded: i32 = 0;
        let mut result = method.clone();
        result.blocks = method
            .blocks
            .iter()
            .map(|block| {
                if block.exception_successors.is_empty()
                    || !block
                        .exception_successors
                        .iter()
                        .any(|pad| pads.contains(pad))
                {
                    block.clone()
                } else {
                    folded += 1;
                    SemanticBlock {
                        id: block.id,
                        statements: block.statements.clone(),
                        exception_successors: Arc::from(
                            block
                                .exception_successors
                                .iter()
                                .copied()
                                .filter(|pad| !pads.contains(pad))
                                .collect::<Vec<i32>>(),
                        ),
                    }
                }
            })
            .collect();

        AsyncCatchAllStrippingResult {
            method: result,
            folded,
        }
    }
}

// Keep `HashSet` referenced for parity with the C# `HashSet<int>` pads type.
#[allow(dead_code)]
fn _pads_type(_: &HashSet<i32>) {}
