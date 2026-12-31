//! Port of `Khymics.Decompiler/Semantics/LoopCounterSinking.cs`.
//!
//! clang 常把循环计数的 `i = i + 1` 提到循环体中间：后面还有经游标的读写和游标自己的前进。
//! 夹在中间的访问看到的已经是 i+1，按计数器配下标就会差一。
//! 自增后面紧跟的经游标的写和游标簿记都不读不写计数器：把自增挪到它们后面，语义不变，
//! 访问和游标前进都落到自增之前。块有异常后继时不动（落地块可能读到计数器）。
//! 按元素体积走的字节游标同理（`p = arr + off; …; off += 12; str s, [p, #52]`：那次写用的还是这一圈的元素）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::straight_line_merge::keep_reachable;

#[derive(Clone, Debug)]
pub struct LoopCounterSinkingResult {
    pub method: SemanticMethod,
    pub moved: i32,
}

pub struct LoopCounterSinking;

impl LoopCounterSinking {
    pub fn apply(method: SemanticMethod) -> LoopCounterSinkingResult {
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut moved: i32 = 0;
        // 条件已经折进分支之后还留着的标志局部（`nzcv = i compare n`）没人读，不算用了计数器。
        let read: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(|statement| match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionWalk::all(Some(value))
                }
                _ => SemanticExpressionWalk::all_statement(statement),
            })
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();

        for block in &method.blocks {
            if !block.exception_successors.is_empty() {
                continue;
            }

            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            // 每句自增最多挪一次；只有步长 1 的计数器才越过别的步进（游标前进），游标前进之间不换先后。
            let mut settled: HashSet<usize> = HashSet::new();
            let mut index = 0usize;
            while index < statements.len() {
                if settled.contains(&index) {
                    index += 1;
                    continue;
                }
                let Some(counter) = Self::is_counter_step(&statements[index]) else {
                    index += 1;
                    continue;
                };

                let step = statements[index].clone();
                settled.insert(index);
                let mut target = index;
                while target + 1 < statements.len()
                    && (Self::is_unread_flags(&statements[target + 1], &read)
                        || Self::is_cursor_traffic(&statements[target + 1])
                            && (!matches!(Self::is_counter_step(&statements[target + 1]), Some(_))
                                || Self::is_unit_step(&step)
                                    && !Self::is_unit_step(&statements[target + 1]))
                            && !Self::mentions(&statements[target + 1], counter))
                {
                    target += 1;
                }

                if target == index {
                    index += 1;
                    continue;
                }

                statements.remove(index);
                statements.insert(target, step);
                // C# 抄回索引后 `index--`，再由循环 `index++` 复位；我们这里
                // 保持同样的已结算集合语义：原语句的下标右移一位。
                let mut shifted: HashSet<usize> = HashSet::new();
                for &entry in &settled {
                    shifted.insert(if entry == index {
                        target
                    } else if entry > index && entry <= target {
                        entry - 1
                    } else {
                        entry
                    });
                }
                settled = shifted;
                changed = true;
                moved += 1;
                // index 不前进：回到原位置看下一句（等价于 C# 的 index-- + index++）。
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

        if moved == 0 {
            LoopCounterSinkingResult { method, moved: 0 }
        } else {
            LoopCounterSinkingResult {
                method: keep_reachable(&method, &rewritten),
                moved,
            }
        }
    }

    fn is_unread_flags(statement: &SemanticStatement, read: &HashSet<i32>) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
            if matches!(&target.kind, SemanticExpressionKind::Local { id, preferred_name: Some(name), .. }
                if name.as_ref() == "nzcv" && !read.contains(id)))
    }

    /// `i = i + k` / `i = k + i` / `i = i - k`，k 是非零常数：往下数的计数器也是计数器
    /// （trench LTUtility.reverse 两端对换，右端下标 `sub x8, x8, #1` 夹在右端那两次经游标的写前面）。
    fn is_counter_step(statement: &SemanticStatement) -> Option<i32> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            return None;
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "-") {
            return None;
        }
        let steps_itself = Self::is_local_with_id(left, *target_id) && Self::is_step(right)
            || operator.as_ref() == "+"
                && Self::is_local_with_id(right, *target_id)
                && Self::is_step(left);
        steps_itself.then_some(*target_id)
    }

    fn is_local_with_id(expression: &Arc<SemanticExpression>, id: i32) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
    }

    fn is_step(expression: &SemanticExpression) -> bool {
        matches!(try_int64(expression), Some(value) if value != 0)
    }

    /// 循环计数器（步长 ±1）。
    fn is_unit_step(statement: &SemanticStatement) -> bool {
        if Self::is_counter_step(statement).is_none() {
            return false;
        }
        let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Binary { left, right, .. } = &value.kind else {
            return false;
        };
        matches!(try_int64(left), Some(v) if v.abs() == 1)
            || matches!(try_int64(right), Some(v) if v.abs() == 1)
    }

    /// 只越过经游标的写和游标簿记（地址加减、回写）：别的语句（调用、浮点运算、上界重读）留在原位，
    /// 不改动循环轮转后的形状。
    fn is_cursor_traffic(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => !arguments
                .iter()
                .flat_map(|argument| SemanticExpressionWalk::all(Some(&Arc::new(argument.clone()))))
                .any(|node| Self::is_call(&node)),
            SemanticStatementKind::Assign { target, value } => {
                matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && Self::is_address_arithmetic(value)
            }
            _ => false,
        }
    }

    fn is_address_arithmetic(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "arm64.store_writeback" | "arm64.address_writeback"
            ) =>
            {
                arguments.iter().all(|argument| {
                    matches!(
                        argument.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Constant { .. }
                            | SemanticExpressionKind::Field { .. }
                    )
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                matches!(
                    left.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. }
                ) && matches!(
                    right.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. }
                )
            }
            _ => false,
        }
    }

    fn is_call(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
        ) || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
    }

    fn mentions(statement: &SemanticStatement, local: i32) -> bool {
        SemanticExpressionWalk::all_statement(statement).iter().any(
            |node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local),
        )
    }
}

/// 转发到已移植的 `SemanticConstants.TryInt64`（签名一致：常量节点 → Option<i64>）。
pub(crate) fn try_int64(expression: &SemanticExpression) -> Option<i64> {
    super::semantic_constants::SemanticConstants::try_int64(expression)
}

pub(crate) fn const_int64(value: &ConstValue) -> Option<i64> {
    super::semantic_constants::SemanticConstants::try_int64_value(value)
}
