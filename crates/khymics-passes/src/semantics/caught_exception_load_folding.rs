//! Port of `Khymics.Decompiler/Semantics/Types/CaughtExceptionLoadFolding.cs`.
//!
//! il2cpp 2020–6000 都是 `throw Il2CppExceptionWrapper(ex)`，包装只有一个成员 `Il2CppException* ex`（偏移 0）。
//! `__cxa_begin_catch` 返回包装地址，所以 `load(w, 0)` 就是被捕获的托管异常本身。
//! 发射侧已经把包装与 caught.exception 都写成 catch 变量 `e`；这里把那次读改成 caught.exception，
//! 不再留成 `load.unknown(x0)`。w 必须是 begin_catch 本身，或每次定义都是 begin_catch 的局部。
//! 要在落地点识别之后跑：早期的落地点趟按"包装是无类型局部"认 rethrow 形状。
//!
//! begin_catch / caught.wrapper / caught.exception 的名字与构造统一走
//! `structuring::structured_cxx_personality::StructuredCxxPersonality`（本文件只做转发）。
//! `SemanticCfg`（Wave 0）后继在本文件以终结语句+异常后继本地展开（见报告）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
pub use crate::structuring::structured_cxx_personality::{
    CAUGHT_EXCEPTION_NAME, CAUGHT_WRAPPER_NAME,
};

use crate::structuring::structured_cxx_personality::StructuredCxxPersonality;

/// C# `StructuredCxxPersonality.CaughtException(evidence)`。
pub fn caught_exception(evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(StructuredCxxPersonality::caught_exception(evidence))
}

/// C# `StructuredCxxPersonality.IsBeginCatch(expression)`。
pub fn is_begin_catch(expression: &SemanticExpression) -> bool {
    StructuredCxxPersonality::is_begin_catch(expression)
}

/// C# `StructuredCxxPersonality.IsCaughtWrapper(expression)`。
pub fn is_caught_wrapper(expression: &SemanticExpression) -> bool {
    StructuredCxxPersonality::is_caught_wrapper(expression)
}

pub fn is_wrapper_source(expression: &SemanticExpression) -> bool {
    is_begin_catch(expression) || is_caught_wrapper(expression)
}

fn try_integer(expression: &SemanticExpression) -> Option<i64> {
    // NOTE(port): `AccessPathFacts.TryInteger` 本地等价（精确整数常量）。
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return None;
    };
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::U64(v) => Some(*v as i64),
        ConstValue::Char(v) => Some(*v as u32 as i64),
        _ => None,
    }
}

fn is_null_or_zero(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        }
    ) || try_integer(expression) == Some(0)
}

fn is_offset_zero(load: &SemanticExpression) -> bool {
    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
        return false;
    };
    arguments.len() == 1 || (arguments.len() == 2 && try_integer(&arguments[1]) == Some(0))
}

/// `SemanticFlow.ByRefLocals` 的本地等价（Wave 0 foundation 落地后切换）。
fn by_ref_locals(expression: &SemanticExpression) -> Vec<i32> {
    let mut result = Vec::new();
    for item in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
        match &item.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => {
                for (index, argument) in arguments.iter().enumerate() {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                        && (parameter_types.is_empty()
                            || index >= parameter_types.len()
                            || matches!(
                                parameter_types[index],
                                TypeConstraint::ManagedByRef { .. }
                            ))
                    {
                        result.push(*id);
                    }
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("call.") => {
                for argument in arguments.iter() {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                        result.push(*id);
                    }
                }
            }
            _ => {}
        }
    }
    result
}

/// 块的后继（正常边 + 落地点异常边），与 `SemanticCfg.SuccessorsOf(id, includeExceptions: true)` 对齐。
fn successors(block: &SemanticBlock) -> Vec<i32> {
    let mut result = Vec::new();
    if let Some(last) = block.statements.last() {
        match &last.kind {
            SemanticStatementKind::Branch { target_block } => result.push(*target_block),
            SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            } => {
                result.push(*true_block);
                result.push(*false_block);
            }
            _ => {}
        }
    }
    result.extend(block.exception_successors.iter().copied());
    result
}

pub struct CaughtExceptionLoadFolding;

impl CaughtExceptionLoadFolding {
    pub fn apply(method: SemanticMethod) -> super::access_path_folding::AccessPathFoldingResult {
        let mut unsafe_locals: HashSet<i32> =
            super::semantic_definitions::SemanticDefinitions::by_ref_arguments(&method, None)
                .into_iter()
                .collect();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    match &expr.kind {
                        SemanticExpressionKind::AddressOf { target }
                            if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                unsafe_locals.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Lambda { .. } => {
                            for captured in SemanticExpressionWalk::all(Some(&expr)) {
                                if let SemanticExpressionKind::Local { id, .. } = &captured.kind {
                                    unsafe_locals.insert(*id);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // 流敏感前向必达（MUST）数据流：
        // 仅当某局部在读取点处沿所有到达路径均必为 __cxa_begin_catch 包装指针（或经拷贝链传来的包装指针）时，
        // 才把 load.unknown(w, 0) 折成 caught.exception。
        let mut preds: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            for succ in successors(block) {
                preds.entry(succ).or_default().push(block.id);
            }
        }
        let has_unresolved_indirect = method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
        });

        let mut in_wrappers: HashMap<i32, HashSet<i32>> = HashMap::new();
        let mut out_wrappers: HashMap<i32, HashSet<i32>> = HashMap::new();
        let entry_id = method.entry_block_id;
        in_wrappers.insert(entry_id, HashSet::new());

        let mut changed = true;
        for _round in 0..64 {
            if !changed {
                break;
            }
            changed = false;
            for block in &method.blocks {
                let entry_set: HashSet<i32> = if block.id == entry_id
                    || (has_unresolved_indirect
                        && block.id != entry_id
                        && !preds.contains_key(&block.id))
                {
                    HashSet::new()
                } else if let Some(incoming) = preds.get(&block.id)
                    && !incoming.is_empty()
                {
                    let mut inter: Option<HashSet<i32>> = None;
                    for pred in incoming {
                        if let Some(pred_out) = out_wrappers.get(pred) {
                            match &mut inter {
                                None => inter = Some(pred_out.clone()),
                                Some(current) => {
                                    current.retain(|item| pred_out.contains(item));
                                }
                            }
                        }
                    }
                    inter.unwrap_or_default()
                } else {
                    HashSet::new()
                };

                let prev_in_changed = in_wrappers
                    .get(&block.id)
                    .is_some_and(|prev| *prev != entry_set)
                    || !in_wrappers.contains_key(&block.id);
                if prev_in_changed {
                    in_wrappers.insert(block.id, entry_set.clone());
                    changed = true;
                }

                let mut current = entry_set;
                for statement in block.statements.iter() {
                    Self::transfer_statement(statement, &mut current, &unsafe_locals);
                }

                let prev_out_changed = out_wrappers
                    .get(&block.id)
                    .is_some_and(|prev| *prev != current)
                    || !out_wrappers.contains_key(&block.id);
                if prev_out_changed {
                    out_wrappers.insert(block.id, current);
                    changed = true;
                }
            }
        }

        let folded = std::cell::Cell::new(0i32);
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut current: HashSet<i32> = in_wrappers.get(&block.id).cloned().unwrap_or_default();
            let mut next_statements: Vec<SemanticStatement> =
                Vec::with_capacity(block.statements.len());
            let mut block_changed = false;
            for statement in block.statements.iter() {
                let current_snapshot = current.clone();
                let rewritten = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression| {
                        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } =
                            &expression.kind
                            && name.as_ref() == "load.unknown"
                            && is_offset_zero(&expression)
                        {
                            let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                                &expression.kind
                            else {
                                return expression;
                            };
                            let is_wrapper = is_wrapper_source(&arguments[0])
                                || matches!(
                                    &arguments[0].kind,
                                    SemanticExpressionKind::Local { id, .. }
                                        if current_snapshot.contains(id)
                                );
                            if is_wrapper {
                                folded.set(folded.get() + 1);
                                return caught_exception(&expression.evidence.clone());
                            }
                        }
                        expression
                    },
                    false,
                );
                block_changed |= rewritten != *statement;
                next_statements.push(rewritten);
                Self::transfer_statement(statement, &mut current, &unsafe_locals);
            }
            blocks.push(if block_changed {
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(next_statements),
                    block.exception_successors.clone(),
                )
            } else {
                block.clone()
            });
        }

        if folded.get() == 0 {
            super::access_path_folding::AccessPathFoldingResult { method, folded: 0 }
        } else {
            super::access_path_folding::AccessPathFoldingResult {
                method: super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks),
                folded: folded.get(),
            }
        }
    }

    fn transfer_statement(
        statement: &SemanticStatement,
        current: &mut HashSet<i32>,
        unsafe_locals: &HashSet<i32>,
    ) {
        for expr in SemanticExpressionWalk::all_statement(statement) {
            for by_ref_id in by_ref_locals(&expr) {
                current.remove(&by_ref_id);
            }
        }

        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
        {
            if unsafe_locals.contains(target_id) {
                current.remove(target_id);
            } else if is_wrapper_source(value)
                || (matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if current.contains(id)))
            {
                current.insert(*target_id);
            } else {
                current.remove(target_id);
            }
        }
    }
}

#[allow(dead_code)]
fn _null_or_zero_marker(expr: &SemanticExpression) -> bool {
    is_null_or_zero(expr)
}

#[allow(dead_code)]
fn _index_map_marker(_m: &IndexMap<i32, i32>) {}
