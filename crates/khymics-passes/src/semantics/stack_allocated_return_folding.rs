//! Port of `Khymics.Decompiler/Semantics/StackAllocatedReturnFolding.cs` (224 lines).
//!
//! 把「在栈上构造值类型再返回 default」收成 `return new T(arg)`。
//!
//! NOTE(port): C# `matchedStores` 用引用相等收集语句对象；Rust 无语句级引用身份，
//! 改按语句值多重集删除（匹配到的每条 store 删除一次，计数与 C# 一致）。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::float_to_int_sentinel::FloatToIntSentinel;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

#[derive(Debug)]
pub struct StackAllocatedReturnFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct StackAllocatedReturnFolding;

impl StackAllocatedReturnFolding {
    pub fn apply(method: SemanticMethod) -> StackAllocatedReturnFoldingResult {
        let TypeConstraint::ManagedValue { ty: returned, .. } = &method.return_type else {
            return StackAllocatedReturnFoldingResult { method, folded: 0 };
        };
        if Self::is_void(returned) {
            return StackAllocatedReturnFoldingResult { method, folded: 0 };
        }
        let returned = returned.clone();

        let Some((argument, matched_stores)) = Self::try_find_ctor_argument(&method) else {
            return StackAllocatedReturnFoldingResult { method, folded: 0 };
        };

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let Some(value) = (match &statements[index].kind {
                    SemanticStatementKind::Return { value: Some(v) } => Some(v.clone()),
                    _ => None,
                }) else {
                    continue;
                };
                if !Self::is_broken_return_placeholder(&value) {
                    continue;
                }
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(Arc::new(SemanticExpression::new(
                            SemanticExpressionKind::NewObject {
                                object_type: returned.clone(),
                                arguments: Arc::from(vec![argument.clone()]),
                                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                                members: Arc::from(Vec::<FieldKey>::new()),
                                collection_items: Arc::from(Vec::<
                                    khymics_core::ir::CollectionInitializerItem,
                                >::new(
                                )),
                            },
                            method.return_type.clone(),
                            statements[index].evidence.clone(),
                        ))),
                    },
                    evidence: statements[index].evidence.clone(),
                };
                changed = true;
                folded += 1;
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            return StackAllocatedReturnFoldingResult { method, folded: 0 };
        }

        let base = if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let cleaned = Self::drop_matched_stack_ctor_stores(base, &matched_stores);
        StackAllocatedReturnFoldingResult {
            method: cleaned,
            folded,
        }
    }

    /// 仅删除本次实际匹配并折入 `new T(arg)` 的负偏移 `sp` 构造存储。
    fn drop_matched_stack_ctor_stores(
        method: SemanticMethod,
        matched_stores: &[SemanticStatement],
    ) -> SemanticMethod {
        let mut remaining: Vec<SemanticStatement> = matched_stores.to_vec();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                if let Some(position) = remaining.iter().position(|s| s == statement) {
                    remaining.remove(position);
                } else {
                    kept.push(statement.clone());
                }
            }
            if kept.len() != block.statements.len() {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(kept),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn try_find_ctor_argument(
        method: &SemanticMethod,
    ) -> Option<(SemanticExpression, Vec<SemanticStatement>)> {
        let mut matched_stores: Vec<SemanticStatement> = Vec::new();
        let mut found: Option<SemanticExpression> = None;
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind else {
                continue;
            };
            let Some(value) = Self::is_negative_sp_stack_store(statement) else {
                continue;
            };
            if Self::is_zero_or_broken_placeholder(&value) {
                continue;
            }
            if let Some(found_value) = &found
                && !FloatToIntSentinel::same_value(found_value, &value)
            {
                return None;
            }
            found = Some(value);
            matched_stores.push(statement.clone());
        }

        match &found {
            Some(
                value @ (SemanticExpression {
                    kind: SemanticExpressionKind::Parameter { .. },
                    ..
                }
                | SemanticExpression {
                    kind: SemanticExpressionKind::Local { .. },
                    ..
                }),
            ) => Some((value.clone(), matched_stores)),
            _ => None,
        }
    }

    /// 基址显式源于 `sp` 且偏移为负的栈存储；返回写入的值。
    fn is_negative_sp_stack_store(store: &SemanticStatement) -> Option<SemanticExpression> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return None;
        };
        match (name.as_ref(), arguments.len()) {
            ("store.unknown", 3)
                if Self::is_explicit_stack_pointer(&arguments[1])
                    && SemanticConstants::try_int64(&arguments[2]).is_some_and(|o| o < 0) =>
            {
                Some(arguments[0].clone())
            }
            ("store.compound", 4)
                if Self::is_explicit_stack_pointer(&arguments[2])
                    && SemanticConstants::try_int64(&arguments[3]).is_some_and(|o| o < 0) =>
            {
                Self::meaningful_lane(&arguments[0], &arguments[1])
            }
            _ => None,
        }
    }

    fn meaningful_lane(
        first: &SemanticExpression,
        second: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        if !Self::is_zero_or_broken_placeholder(first) {
            return Some(first.clone());
        }
        if Self::is_zero_or_broken_placeholder(second) {
            None
        } else {
            Some(second.clone())
        }
    }

    fn is_explicit_stack_pointer(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unknown { reason, .. } => reason.contains("sp"),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_explicit_stack_pointer(left) || Self::is_explicit_stack_pointer(right)
            }
            _ => false,
        }
    }

    /// 只有无法还原的 Unknown（或外包 `abi.return_cast`）才是被破坏的占位返回值。
    fn is_broken_return_placeholder(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
                Self::is_broken_return_placeholder(&arguments[0])
            }
            _ => false,
        }
    }

    fn is_zero_or_broken_placeholder(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::Constant { value, .. } => matches!(
                value,
                ConstValue::Null
                    | ConstValue::I8(0)
                    | ConstValue::I16(0)
                    | ConstValue::I32(0)
                    | ConstValue::I64(0)
                    | ConstValue::U8(0)
                    | ConstValue::U16(0)
                    | ConstValue::U32(0)
                    | ConstValue::U64(0)
            ),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                name.as_ref() == "Default"
                    || (name.as_ref() == "abi.return_cast"
                        && arguments.len() == 1
                        && Self::is_zero_or_broken_placeholder(&arguments[0]))
            }
            _ => false,
        }
    }

    fn is_void(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void"
    }
}
