//! Port of `Khymics.Decompiler/Semantics/VirtualDispatchFolding.StackArguments.cs`
//! (77 lines; partial sibling of `virtual_dispatch_folding.rs`).
//!
//! NOTE(port): C# keeps the stack-argument state in instance fields
//! (`t_stackArguments` / `t_outgoing` / `t_stackSite` / `t_stackTrace`) on the
//! `VirtualDispatchFolding` run object. The Rust main struct
//! (`virtual_dispatch_folding.rs`) has no such fields and is lead-owned, so
//! the state lives here as an explicit [`StackArgumentSite`] value threaded
//! through the two entry points below, mirroring the C# field-for-field:
//! `collect_outgoing_stack_arguments` ↔ `CollectOutgoingStackArguments`,
//! `stack_argument` ↔ `StackArgument`. Callers in the main pass hold the site
//! and pass it in; `t_instanceFields` is read from `self.instance_fields`.

use std::collections::HashMap;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{SemanticBlock, SemanticExpression, SemanticMethod, TypeConstraint};

use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::AbiLayoutClassifier;
use super::stack_argument_binding::{OutgoingArea, OutgoingCell, StackArgumentBinding};
use super::virtual_dispatch_folding::VirtualDispatchFolding;

/// C# `t_stackArguments`: 出参区格表（offset 自 sp，≥0）。
pub type StackArguments = HashMap<i64, OutgoingCell>;

/// C# 的 `t_stackSite` 元组（方法对象身份以地址代替 `ReferenceEquals`）。
pub struct StackArgumentSite {
    /// `t_outgoing`（`OutgoingArea` 缓存，跨调用点复用）。
    pub outgoing: Option<OutgoingArea>,
    /// `t_stackArguments`（当前调用点的出参区格表）。
    pub arguments: Option<StackArguments>,
    /// `t_stackSite`：方法身份 + 调用点块 + 调用点前的语句下标 + 唯一前驱表。
    pub method_identity: usize,
    pub block: Option<SemanticBlock>,
    pub before_index: usize,
    pub unique_predecessors: HashMap<i32, SemanticBlock>,
    /// `t_stackTrace`（仅 `IL2CPP_TRACE_ABIBIND` 时非空）。
    pub trace: Option<String>,
}

impl Default for StackArgumentSite {
    fn default() -> Self {
        Self {
            outgoing: None,
            arguments: None,
            method_identity: 0,
            block: None,
            before_index: 0,
            unique_predecessors: HashMap::new(),
            trace: None,
        }
    }
}

impl VirtualDispatchFolding {
    /// `IL2CPP_TRACE_ABIBIND`（C# `s_traceAbiBind`，VirtualDispatchFolding.cs:5290）。
    pub fn trace_abi_bind() -> bool {
        matches!(
            crate::cached_env!("IL2CPP_TRACE_ABIBIND"),
            Some("1" | "2")
        )
    }

    /// 收集调用点前的栈实参格（C# `CollectOutgoingStackArguments`）。
    pub fn collect_outgoing_stack_arguments(
        site: &mut StackArgumentSite,
        method: &SemanticMethod,
        block: &SemanticBlock,
        before_index: usize,
    ) -> Option<StackArguments> {
        let cells =
            OutgoingArea::cells_before(method, block, before_index, &mut site.outgoing, false)
                .map(|(cells, why)| (cells, why));
        let (mut cells, mut why) = match cells {
            Some((cells, why)) => (Some(cells), why),
            None => {
                // C# `CellsBefore` 的两条早退 why（StackArgumentBinding.cs:1813、1824）；
                // 空出参区那条的完整串在 `cells_before` 里算好、空时被丢弃，这里按同一形状重建（缺入口后缀，见回执）。
                let why = if before_index >= block.statements.len()
                    || StackArgumentBinding::calls_in(&block.statements[before_index]) != 1
                {
                    format!("块 {} 第 {} 条不是恰好一次调用", block.id, before_index)
                } else {
                    match site.outgoing.as_ref().and_then(|area| {
                        StackArgumentBinding::call_stack_pointer(false, area.body_sp)
                    }) {
                        Some(sp) => format!("sp={sp}，调用前出参区有 0 格"),
                        None => String::from("方法里没有认出开槽根"),
                    }
                };
                (None, why)
            }
        };
        let (definitions, body_sp) = match &site.outgoing {
            Some(area) => (area.definitions.clone(), area.body_sp),
            None => (SemanticDefinitions::collect(method), None),
        };
        if let Some(moved) = StackArgumentBinding::moved_stack_pointer_cells(
            block,
            before_index,
            &definitions,
            body_sp,
        ) && !moved.is_empty()
        {
            why = format!("alloca/动态 sp 移动后出参区 {} 格", moved.len());
            cells = Some(moved);
        }

        let identity = method as *const SemanticMethod as usize;
        if site.method_identity != identity {
            site.unique_predecessors = StackArgumentBinding::unique_predecessors(method);
            site.method_identity = identity;
        }
        site.block = Some(block.clone());
        site.before_index = before_index;
        site.trace = Self::trace_abi_bind().then_some(why);
        site.arguments = cells.clone();
        cells
    }

    /// 取出参区里的一个栈实参（C# `StackArgument`）。
    pub fn stack_argument(
        &self,
        site: &StackArgumentSite,
        declared: &TypeConstraint,
        offset: i32,
        size: i32,
        abi: Option<&dyn AbiLayoutClassifier>,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let stack = site.arguments.as_ref()?;
        let wide_lane: Option<Box<dyn Fn(&OutgoingCell, i64, i32) -> Option<SemanticExpression>>> =
            match (&site.block, &site.outgoing) {
                (Some(block), Some(area)) => {
                    let definitions = area.definitions.clone();
                    let previous = site.unique_predecessors.clone();
                    let before_index = site.before_index;
                    let evidence = evidence.clone();
                    Some(Box::new(
                        move |cell: &OutgoingCell, delta: i64, element: i32| {
                            // C# `WideReadLane(block, beforeIndex, area.Definitions,
                            // uniquePredecessors, cell, delta, element, evidence)`
                            // —— lookup / declared 为默认（null）。
                            StackArgumentBinding::wide_read_lane(
                                block,
                                before_index,
                                &definitions,
                                &previous,
                                cell,
                                delta,
                                element,
                                &evidence,
                                None,
                                None,
                            )
                        },
                    ))
                }
                _ => None,
            };
        // C# `ValueAt(declared, offset, size, stack, t_instanceFields, abi,
        // evidence, wideLane)`：Rust 的 `value_at` 只收 lookup（ABI 分类经
        // lookup 的 `AbiLayoutClassifier` 超 trait），`abi` 参数在此丢弃。
        let _ = abi;
        StackArgumentBinding::value_at(
            declared,
            offset,
            size,
            stack,
            self.instance_fields.as_deref(),
            evidence,
            wide_lane.as_deref(),
        )
    }
}
