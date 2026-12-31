//! Port of `Khymics.Decompiler/Structuring/StructuredDuplicationBudget.cs` (111 lines):
//! 每个方法一份「抄尾巴」的累计额度。
//!
//! 共享 goto 尾巴内联、continue 尾巴内联、skip-goto 把 rest 推进各臂、switch 私有标签内联，
//! 都是把同一段语句抄进多个入口。单次改写各有上限，可 <see cref="GotoCleanupPass"/> 一个方法要跑七八趟，
//! 每趟都在上一趟抄出来的副本上再抄，层层叠起来能把几十句的方法抄成上千句。
//!
//! 基线是第一次取额度时（原始结构化之后、第一趟抄写之前）方法体的语句数。所有抄写的累计净增长
//! 不超过基线的 1/4，小方法至少留 <see cref="MinimumAllowance"/> 句；超出就把 goto 如实留下。
//! 额度挂在本方法的 <see cref="StructuredResugaringContext"/> 上，换方法（包括嵌套 lambda 的块图）就是新的一份。
//! 判据只数语句，跟 Unity / metadata 版本无关。
//!
//! NOTE(port): 本文件不重复定义 `StructuredDuplicationBudget` 结构体——它已随
//! `GotoCleanupPass.DuplicationBudget.cs` 的移植落在
//! `goto_cleanup_pass_duplication_budget.rs`（`pub(crate) struct
//! StructuredDuplicationBudget`，跨模块 `impl` 在 Rust 合法）。逐成员核对 C# 全文：
//! `MinimumAllowance` 常量、`Baseline`/`Allowance`/`Spent`/`Remaining`、`For`、
//! `TrySpend`、`Deny`、`Charge`、`Count` 在那边均已存在且签名/逻辑逐字对应
//! （`for_context`/`baseline`/`allowance`/`spent`/`remaining`/`try_spend`/`deny`/
//! `charge`/`count`），无缺失成员可补。本文件仅承载下方空的追加 `impl` 块作为
//! 归位锚点。已知的两处口径差异（身份缓存 `ConditionalWeakTable` 无等价面、
//! `Trace` 由进程静态一次读改为每次 `Deny` 现读环境变量）见
//! `goto_cleanup_pass_duplication_budget.rs` 的文件头 NOTE(port)，不在此重复。
//! C# 本文件没有类外的自由函数。

use super::goto_cleanup_pass_duplication_budget::StructuredDuplicationBudget;

/// C# `StructuredDuplicationBudget` 的成员正本在
/// `goto_cleanup_pass_duplication_budget.rs`（见文件头 NOTE(port)）；此处不补任何成员。
impl StructuredDuplicationBudget {}
