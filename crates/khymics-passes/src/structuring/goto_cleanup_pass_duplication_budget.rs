//! Port of `Khymics.Decompiler/Structuring/GotoCleanupPass.DuplicationBudget.cs`
//! (86 lines): 尾巴内联按本方法的累计额度挑选（`WithinCumulativeBudget`）。
//!
//! NOTE(port): C# `StructuredDuplicationBudget`（`StructuredDuplicationBudget.cs`,
//! 111 行）尚未在本仓移植——它以 `ConditionalWeakTable<StructuredResugaringContext,
//! StructuredDuplicationBudget>` 按上下文身份缓存预算（同方法多趟共用一份额度）。
//! 此处 `StructuredDuplicationBudget` 为等价面 stub：`For/TrySpend/Deny/Charge/Count/
//! Remaining/Baseline/Allowance/Spent` 签名与原式逐字对应，`Count` 原式照抄；
//! 区别仅在身份缓存——`Rewrite` 每趟新建一份（基线同为首次 Flatten 后的方法体），
//! 同一 `StructuredResugaringContext` 若被重复传入 `Rewrite`，额度会重置
//! （C# 为同一预算累计）。待 `StructuredDuplicationBudget.cs` 移植落地后，
//! 本类型应归位到其模块并改为按上下文缓存，本文件的 `WithinCumulativeBudget`
//! 调用面不变。`Trace` 环境开关（`IL2CPP_TRACE_DUPBUDGET=1`）C# 为进程静态一次读，
//! 此处每次 `Deny` 现读，行为等价（运行中改环境变量除外）。

use std::cell::Cell;
use std::sync::Arc;

use indexmap::IndexMap;

use super::goto_cleanup_pass::GotoCleanupPass;
use super::structured_ast::StructuredStatement;
use super::structuring_options::StructuredResugaringContext;

/// C# `internal sealed class StructuredDuplicationBudget` 的等价面 stub
/// （见文件头 NOTE(port)）。
pub(crate) struct StructuredDuplicationBudget {
    baseline: i32,
    allowance: i32,
    spent: Cell<i32>,
    method: String,
}

impl StructuredDuplicationBudget {
    const MINIMUM_ALLOWANCE: i32 = 8;

    fn new(baseline: i32, method: String) -> Self {
        Self {
            baseline,
            allowance: (baseline / 4).max(Self::MINIMUM_ALLOWANCE),
            spent: Cell::new(0),
            method,
        }
    }

    /// C# `For(context, body)`：首次取额度时以方法体语句数为基线。
    /// NOTE(port): 无 `ConditionalWeakTable` 等价面，每次调用新建（见文件头 NOTE）。
    pub(crate) fn for_context(
        context: &StructuredResugaringContext,
        body: &StructuredStatement,
    ) -> Self {
        Self::new(Self::count(body), context.semantic.method.to_string())
    }

    #[allow(dead_code)] // C# 公共面镜像，待 StructuredDuplicationBudget.fs 落地后接线
    pub(crate) fn baseline(&self) -> i32 {
        self.baseline
    }

    #[allow(dead_code)] // C# 公共面镜像，待 StructuredDuplicationBudget.fs 落地后接线
    pub(crate) fn allowance(&self) -> i32 {
        self.allowance
    }

    #[allow(dead_code)] // C# 公共面镜像，待 StructuredDuplicationBudget.fs 落地后接线
    pub(crate) fn spent(&self) -> i32 {
        self.spent.get()
    }

    pub(crate) fn remaining(&self) -> i32 {
        self.allowance - self.spent.get()
    }

    /// 净增长放得下就记账并返回真；不增长的改写（只有一个入口、原处删掉）不占额度。
    pub(crate) fn try_spend(&self, growth: i32) -> bool {
        if growth <= 0 {
            return true;
        }

        if growth > self.remaining() {
            self.deny(growth);
            return false;
        }

        self.spent.set(self.spent.get() + growth);
        true
    }

    /// 挑选阶段放弃一次抄写时调用，只用于追踪。
    pub(crate) fn deny(&self, growth: i32) {
        if crate::cached_env!("IL2CPP_TRACE_DUPBUDGET") == Some("1") {
            eprintln!(
                "[dupbudget] {} baseline={} spent={}/{} denied={}",
                self.method,
                self.baseline,
                self.spent.get(),
                self.allowance,
                growth
            );
        }
    }

    /// 事后按实测增长记账（估算与实测有出入时以实测为准，可能略超额度）。
    pub(crate) fn charge(&self, growth: i32) {
        if growth > 0 {
            self.spent.set(self.spent.get() + growth);
        }
    }

    /// C# `Count(statement)` 原式照抄（Try 走 AllBlocks）。
    pub(crate) fn count(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(Self::count).sum()
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                1 + Self::count(then)
                    + otherwise
                        .as_ref()
                        .map_or(0, |otherwise| Self::count(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => 1 + Self::count(body),
            StructuredStatement::Switch { cases, default, .. } => {
                1 + cases
                    .iter()
                    .map(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return 0;
                        };
                        Self::count(body)
                    })
                    .sum::<i32>()
                    + Self::count(default)
            }
            StructuredStatement::Try { .. } => {
                1 + GotoCleanupPass::try_all_blocks(statement)
                    .iter()
                    .map(Self::count)
                    .sum::<i32>()
            }
            _ => 1,
        }
    }
}

impl GotoCleanupPass {
    /// 尾巴内联按本方法的累计额度（`StructuredDuplicationBudget`）挑选。
    ///
    /// 每条尾巴估一个净增长：入口数 × 尾长，减去被替换掉的 goto，再减去原处删掉的那一份。
    /// 便宜的先收，收到额度用完为止。展开之后按实测增长记账；实测超出剩余额度时只保留
    /// 估算不增长的那些（单入口），仍超就整趟不做，goto 如实留下。
    pub(crate) fn within_cumulative_budget<TTail, FSize, FRemove, FExpand>(
        block: &StructuredStatement,
        tails: &IndexMap<Arc<str>, TTail>,
        incoming: &IndexMap<Arc<str>, i32>,
        size: &FSize,
        removes_original: &FRemove,
        budget: Option<&StructuredDuplicationBudget>,
        expand: &FExpand,
    ) -> StructuredStatement
    where
        TTail: Clone,
        FSize: Fn(&TTail) -> i32,
        FRemove: Fn(&TTail) -> bool,
        FExpand: Fn(&IndexMap<Arc<str>, TTail>) -> StructuredStatement,
    {
        let Some(budget) = budget else {
            return expand(tails);
        };

        let mut estimates: IndexMap<Arc<str>, i32> = IndexMap::new();
        for (name, tail) in tails.iter() {
            let copies = incoming.get(&**name).copied().unwrap_or(0);
            let length = size(tail);
            estimates.insert(
                name.clone(),
                copies * length
                    - copies
                    - if removes_original(tail) {
                        length + 1
                    } else {
                        0
                    },
            );
        }

        let mut remaining = budget.remaining();
        let mut selected: IndexMap<Arc<str>, TTail> = IndexMap::new();
        // OrderBy(Value).ThenBy(Key, Ordinal)。
        let mut ordered: Vec<(Arc<str>, i32)> = estimates
            .iter()
            .map(|(name, growth)| (name.clone(), *growth))
            .collect();
        ordered.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
        for (name, growth) in ordered.iter() {
            if *growth > 0 && *growth > remaining {
                budget.deny(*growth);
                continue;
            }

            selected.insert(
                name.clone(),
                tails.get(&**name).expect("checked above").clone(),
            );
            remaining -= (*growth).max(0);
        }

        if selected.is_empty() {
            return block.clone();
        }

        let before = StructuredDuplicationBudget::count(block);
        let mut result = expand(&selected);
        let mut actual = StructuredDuplicationBudget::count(&result) - before;
        if actual > budget.remaining() {
            let mut free: IndexMap<Arc<str>, TTail> = IndexMap::new();
            for (name, tail) in selected.iter() {
                if estimates.get(&**name).copied().unwrap_or(0) <= 0 {
                    free.insert(name.clone(), tail.clone());
                }
            }

            budget.deny(actual);
            if free.is_empty() || free.len() == selected.len() {
                return block.clone();
            }

            result = expand(&free);
            actual = StructuredDuplicationBudget::count(&result) - before;
            if actual > budget.remaining() {
                return block.clone();
            }
        }

        budget.charge(actual);
        result
    }
}
