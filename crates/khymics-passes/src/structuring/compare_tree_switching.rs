//! Port of `Khymics.Decompiler/Structuring/CompareTreeSwitching.cs` (356 lines):
//! 同一选择子上的比较树，在块图上收成一处多路分发。
//!
//! clang 把稀疏的 `switch` 编成二分查找：关系枢轴（`x > 13`）劈值域，叶子上是相等比较。几条路常常走到同一块——
//! 多个标签共用的 case 体，或者 default（枢轴两边各有一条没中的路到它）。照条件一层层按 if 归约时，这些共用的块不是任何一条 if 的
//! 汇合点：区域归约收不成，整个方法退到支配树形态，体被抄成几份或留下 goto（`while (true) { switch (c) { … } }` 的解析循环几乎都是）。
//! 这里在归约之前把整棵树换成一条间接分支加一张登记表——和机器层读出来的紧凑跳转表同一种表示（`ResolvedJumpTable.sparse_label`），
//! 后面的图变换、尾巴复制、区域归约都照 switch 对待它：每个去处只是一条 case 臂，几个值到同一块就是几个标签。
//!
//! 树：根是一条「选择子与整数常量比较」的条件分支（选择子是局部 / 形参 / 字段；根的载荷里 `s = e` 时，节点直接拿 `e` 比也算），
//! 内部节点是只有这样一条分支、别无语句、唯一前驱在树里的块。沿树把值域一路劈下去，走出树的每个块得到一个值集合。
//! 收的条件：至少两个节点；恰好一个去处的值集合列不完（default），其余去处都是有限个值、每个值都被树里的相等比较点过名
//! （只由区间圈出来的值不算——那可能是源码写的范围判断）；有限的去处至少两个（只有一个时是 `a == 1 || a == 2`，留给条件合并），
//! 树里没有关系枢轴时至少三个（两句连着的相等判断多半是源码里的提前返回）。
//! 循环头上带着出环边的比较是循环条件，不当根；紧凑跳转表的上界守卫留给它自己的表。
//! 判据只看块图与比较，跟脚本、Unity 版本无关。
//!
//! 收了不一定更好：几条 case 臂共用一段有调用的体（尾部合并）时，照 switch 归约会留下 goto，而照 if 归约失败后支配树那一路会把它抄进各臂，
//! 再由语法树上的几趟收成 switch。所以结构化那边两份都做（`ControlFlowStructurer::structure`），取跳转更少、其次语句更少的。
//!
//! NOTE(port): C# 的 `SelectorValues` / `SelectorTests`（`SelectorValues.cs`，218 行）尚未
//! 在 Rust 侧落地文件；本文件按同一份 C# 原文就地内联这两者的完整面（值域区间集与
//! 选择子比较判定），待 `SelectorValues.cs` 波次落地后应把内联面迁回独立文件、
//! 这里改为引用。`SemanticMethod` 在 Rust 侧无 `Clone` 派生，`apply` 按 C#
//! `Apply(SemanticMethod, …) -> SemanticMethod` 的引用入参面实现：入参借用、
//! 返回新建的 owned 方法（子树未收时返回原样重建的等价方法）；调用方在 C# 靠
//! `ReferenceEquals` 判“改没改”，Rust 侧对应面是 `try_apply` 的 `Option`
//! （`None` = 没改，含登记表为空时）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSourceKind};
use khymics_core::ir::{
    BlockId, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, TypeConstraint,
};
use khymics_frontend::disasm::arm64_jump_table_resolver::{JumpTableRegistry, ResolvedJumpTable};

use crate::semantics::integer_width_masks::IntegerWidthMasks;
use crate::semantics::semantic_constants::SemanticConstants;

use super::control_flow_analysis::ControlFlowAnalysis;
use super::control_flow_graph::{ControlFlowGraph, StructuredEdgeKind};
use super::flow_equivalence::StructuralEquality;

const MAXIMUM_LABELS: usize = 256;
const MAXIMUM_LABELS_PER_CASE: i32 = 64;
const MAXIMUM_NODES: usize = 512;

/// C# `CompareTreeSwitching`（internal static）。
pub struct CompareTreeSwitching;

impl CompareTreeSwitching {
    /// 方法里有没有够格的比较树（不改图、不登记表）：有的话结构化那边照 switch 再归约一遍，和不收的那份比着取。
    /// C# `HasTrees` —— `ControlFlowStructurer` 以 `compareTrees: false` 先归约一遍，
    /// 这里回来 `true` 时再以 `compareTrees: true` 走结构化、两份比着取。
    pub fn has_trees(
        method: &SemanticMethod,
        graph: &ControlFlowGraph,
        registry: Option<&JumpTableRegistry>,
    ) -> bool {
        registry.is_some() && !Self::find(method, graph).is_empty()
    }

    /// C# `Apply`：把够格的比较树收成间接分支 + 登记表；没有够格的树（或无登记表）时
    /// 返回原样的方法。`ControlFlowStructurer` 在 `compareTrees: true` 那一遍调用，
    /// 并以引用相等判改没改——Rust 侧用 `try_apply` 的面判。
    pub fn apply(
        method: &SemanticMethod,
        graph: &ControlFlowGraph,
        registry: Option<&JumpTableRegistry>,
    ) -> SemanticMethod {
        Self::try_apply(method, graph, registry).unwrap_or_else(|| clone_method(method))
    }

    /// `Apply` 的“改没改”面：`None` 对应 C# 返回同一引用的两条路（无登记表 / 无够格的树）。
    pub fn try_apply(
        method: &SemanticMethod,
        graph: &ControlFlowGraph,
        registry: Option<&JumpTableRegistry>,
    ) -> Option<SemanticMethod> {
        let registry = registry?;
        let trees = Self::find(method, graph);
        if trees.is_empty() {
            return None;
        }

        let mut removed: HashSet<i32> = HashSet::new();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for (block, selector, inner, table) in trees {
            let key = JumpTableRegistry::allocate_synthetic_address();
            let label_count = table.cases.len();
            registry.add(ResolvedJumpTable {
                branch_address: key,
                ..table
            });
            let terminator = block.statements.last().expect("树根块尾有条件分支");
            let mut evidence_ref = EvidenceRef::new(
                EvidenceSourceKind::Derived,
                EvidenceConfidence::Fact,
                "switch.compare-tree",
                format!(
                    "B{} 起的比较树收成一处分发（{} 个节点、{} 个标签）",
                    block.id,
                    inner.len() + 1,
                    label_count
                ),
            );
            evidence_ref.address_start = Some(key);
            evidence_ref.address_end = Some(key + 4);
            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                block.statements.iter().cloned().collect();
            let last_index = statements.len() - 1;
            statements[last_index] = khymics_core::ir::SemanticStatement {
                kind: SemanticStatementKind::IndirectBranch {
                    target: selector.clone(),
                },
                evidence: terminator.evidence.add(evidence_ref),
            };
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
            removed.extend(inner.iter().copied());
        }

        // C# 侧这里用 CaptureJumpTables / CopyMetadataFrom 保住局部表与诊断；Rust 侧同样。
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in method.blocks.iter() {
            if !removed.contains(&block.id) {
                let kept = rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone());
                result.add_block(kept);
            }
        }

        result.diagnostics.extend_from(&method.diagnostics);

        Some(result)
    }

    /// 够格的树：根块、选择子、内部节点、收出来的表（键待填）。已经算进某棵树的块不再当根。
    fn find(
        method: &SemanticMethod,
        graph: &ControlFlowGraph,
    ) -> Vec<(
        SemanticBlock,
        Arc<SemanticExpression>,
        HashSet<i32>,
        ResolvedJumpTable,
    )> {
        let blocks: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut analysis: Option<ControlFlowAnalysis> = None;
        let mut taken: HashSet<i32> = HashSet::new();
        let mut trees: Vec<(
            SemanticBlock,
            Arc<SemanticExpression>,
            HashSet<i32>,
            ResolvedJumpTable,
        )> = Vec::new();
        for block in method.blocks.iter() {
            // 挂在别的比较下面的块也可以自己当根：外面那棵不够格、或者外面那句是循环条件时，里面这一段照样是一条 switch
            // （`while (x < 4) { switch (x) { … } }` 的循环体）。外面那棵也收了的话这块只是它的内部节点，随它一起换掉。
            if taken.contains(&block.id) {
                continue;
            }
            let Some(selector) = Self::test(block, graph) else {
                continue;
            };
            let analysis_ref = analysis.get_or_insert_with(|| ControlFlowAnalysis::analyze(graph));
            if Self::is_loop_condition(block.id, graph, analysis_ref) {
                continue;
            }

            let alias = Self::alias(block, &selector);
            let mut tree = CompareTree::new(selector.clone(), alias);
            if tree.walk(block, SelectorValues::all(), &blocks, graph)
                && let Some(table) = tree.table(block.id)
            {
                trees.push((block.clone(), selector, tree.inner.clone(), table));
                taken.extend(tree.inner.iter().copied());
            }
        }

        trees
    }

    /// 块尾是「选择子与整数常量比较」的条件分支时，给出选择子。
    fn test(block: &SemanticBlock, graph: &ControlFlowGraph) -> Option<Arc<SemanticExpression>> {
        let last = block.statements.last()?;
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            return None;
        };
        if true_block == false_block {
            return None;
        }
        let selector = Self::selector_of(condition)?;
        match graph.node(block.id) {
            Some(node) if node.switch.is_none() => {}
            _ => return None,
        }

        Some(SelectorTests::peel(&selector))
    }

    fn dispatches(id: i32, blocks: &HashMap<i32, &SemanticBlock>) -> bool {
        blocks.get(&id).is_some_and(|block| {
            matches!(
                block.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            )
        })
    }

    fn selector_of(condition: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::selector_of(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => Self::selector_of(left),
            SemanticExpressionKind::Binary { left, right, .. }
                if SelectorTests::try_constant(right).is_some()
                    && SelectorTests::is_selector(left) =>
            {
                Some(left.clone())
            }
            SemanticExpressionKind::Binary { left, right, .. }
                if SelectorTests::try_constant(left).is_some()
                    && SelectorTests::is_selector(right) =>
            {
                Some(right.clone())
            }
            _ => None,
        }
    }

    /// 根的载荷最后一句是 `s = e`（e 不调用）：树里的节点拿 e 比就是拿 s 比——节点没有别的语句，中间没人改它读的东西。
    fn alias(
        root: &SemanticBlock,
        selector: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Local { id, .. } = &selector.kind else {
            return None;
        };
        if root.statements.len() < 2 {
            return None;
        }
        let SemanticStatementKind::Assign { target, value } =
            &root.statements[root.statements.len() - 2].kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            return None;
        };
        if *target_id != *id {
            return None;
        }
        let calls = SemanticExpressionWalk::all(Some(value)).iter().any(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. }
                    | SemanticExpressionKind::RuntimeIntrinsic { .. }
            )
        });
        if calls {
            None
        } else {
            Some(SelectorTests::peel(value))
        }
    }

    /// 树的内部节点的样子：只有一条条件分支、别无语句、不抛也不是落地点、唯一的前驱经真 / 假边到它。给出那个前驱；不是这个样子为空。
    fn sole_test_predecessor(block: &SemanticBlock, graph: &ControlFlowGraph) -> Option<i32> {
        if block.statements.len() != 1 || !block.exception_successors.is_empty() {
            return None;
        }
        let node = graph.node(block.id)?;
        let mut sources: Vec<i32> = Vec::new();
        for edge in node.predecessors().iter() {
            if !sources.contains(&edge.source) {
                sources.push(edge.source);
            }
        }
        if sources.len() != 1 {
            return None;
        }
        if node.predecessors().iter().any(|edge| {
            !matches!(
                edge.kind,
                StructuredEdgeKind::True | StructuredEdgeKind::False
            )
        }) {
            return None;
        }
        let only = sources[0];
        if only == block.id { None } else { Some(only) }
    }

    /// 循环头上的比较有一条边出环：那是循环条件（`for (…; i < 10; …)`），不是 switch 的枢轴。
    fn is_loop_condition(
        id: i32,
        graph: &ControlFlowGraph,
        analysis: &ControlFlowAnalysis,
    ) -> bool {
        analysis.loops().get(&id).is_some_and(|natural_loop| {
            graph.nodes()[&id]
                .normal_successors()
                .iter()
                .any(|edge| !natural_loop.nodes.contains(&edge.target))
        })
    }
}

/// 原样重建一份 `SemanticMethod`（C# `Apply` 无树时返回同一引用；Rust 侧无 `Clone`
/// 派生，只能按字段重建）。诊断袋逐条搬运，与 `try_apply` 的成功路径同口径。
fn clone_method(method: &SemanticMethod) -> SemanticMethod {
    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.entry_block_id = method.entry_block_id;
    result.copy_metadata_from(method, false);
    result.landing_pads.clone_from(&method.landing_pads);
    result.next_lambda_bucket = method.next_lambda_bucket;
    for block in method.blocks.iter() {
        result.add_block(block.clone());
    }
    result.diagnostics.extend_from(&method.diagnostics);
    result
}

struct CompareTree {
    selector: Arc<SemanticExpression>,
    alias: Option<Arc<SemanticExpression>>,
    unsigned: Option<bool>,
    saw_relation: bool,
    label: Option<Arc<SemanticExpression>>,
    named: HashSet<i64>,
    leaves: HashMap<i32, SelectorValues>,
    order: Vec<i32>,
    inner: HashSet<i32>,
}

impl CompareTree {
    fn new(selector: Arc<SemanticExpression>, alias: Option<Arc<SemanticExpression>>) -> Self {
        Self {
            selector,
            alias,
            unsigned: None,
            saw_relation: false,
            label: None,
            named: HashSet::new(),
            leaves: HashMap::new(),
            order: Vec::new(),
            inner: HashSet::new(),
        }
    }

    fn walk(
        &mut self,
        block: &SemanticBlock,
        domain: SelectorValues,
        blocks: &HashMap<i32, &SemanticBlock>,
        graph: &ControlFlowGraph,
    ) -> bool {
        if self.inner.len() > MAXIMUM_NODES {
            return false;
        }
        let Some(last) = block.statements.last() else {
            return false;
        };
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            return false;
        };
        let callee_true = *true_block;
        let callee_false = *false_block;
        let Some(holds) = self.holds(condition) else {
            return false;
        };

        for (target, values) in [
            (callee_true, domain.intersect(&holds)),
            (callee_false, domain.except(&holds)),
        ] {
            // 这条边上选择子取不到任何值：走不到，不算去处。
            if values.is_empty() {
                continue;
            }

            // 紧凑跳转表的上界守卫（它的一个去处以间接分支收尾）留给那张表自己认，不进树。
            if let Some(next) = blocks.get(&target)
                && !self.inner.contains(&target)
                && CompareTreeSwitching::sole_test_predecessor(next, graph) == Some(block.id)
                && let Some(SemanticStatementKind::ConditionalBranch {
                    condition: nested_condition,
                    true_block: nested_true,
                    false_block: nested_false,
                }) = next.statements.last().map(|statement| &statement.kind)
                && nested_true != nested_false
                && !CompareTreeSwitching::dispatches(*nested_true, blocks)
                && !CompareTreeSwitching::dispatches(*nested_false, blocks)
                && self.tests(nested_condition)
            {
                let next_block = (*next).clone();
                self.inner.insert(target);
                if !self.walk(&next_block, values, blocks, graph) {
                    return false;
                }
                continue;
            }

            if !self.leaves.contains_key(&target) {
                self.order.push(target);
                self.leaves.insert(target, SelectorValues::none());
            }
            let known = self.leaves.get(&target).expect("checked above").clone();
            self.leaves.insert(target, known.union(&values));
        }

        true
    }

    /// 条件只比较这棵树的选择子（或它的别名）与整数常量。
    fn tests(&self, condition: &Arc<SemanticExpression>) -> bool {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                self.tests(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => self.tests(left) && self.tests(right),
            SemanticExpressionKind::Binary { left, right, .. } => {
                (SelectorTests::try_constant(right).is_some() && self.is_selector(left))
                    || (SelectorTests::try_constant(left).is_some() && self.is_selector(right))
            }
            _ => false,
        }
    }

    fn is_selector(&self, operand: &Arc<SemanticExpression>) -> bool {
        SelectorTests::same_selector(operand, &self.selector)
            || self.alias.as_ref().is_some_and(|alias| {
                StructuralEquality::equal_expression(&SelectorTests::peel(operand), alias)
            })
    }

    fn holds(&mut self, condition: &Arc<SemanticExpression>) -> Option<SelectorValues> {
        match &condition.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => self
                .holds(operand)
                .map(|inner| SelectorValues::all().except(&inner)),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => {
                let left_holds = self.holds(left)?;
                let right_holds = self.holds(right)?;
                Some(if operator.as_ref() == "&&" {
                    left_holds.intersect(&right_holds)
                } else {
                    left_holds.union(&right_holds)
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let (operand, constant, flipped) =
                    if let Some(on_right) = SelectorTests::try_constant(right) {
                        (left.clone(), on_right, false)
                    } else if let Some(on_left) = SelectorTests::try_constant(left) {
                        (right.clone(), on_left, true)
                    } else {
                        return None;
                    };
                if !self.is_selector(&operand) {
                    return None;
                }

                let label_source = if flipped { left } else { right };
                let holds = SelectorTests::comparison(
                    operator,
                    constant,
                    flipped,
                    label_source,
                    &mut self.unsigned,
                    &mut self.saw_relation,
                    &mut self.label,
                )?;
                if matches!(operator.as_ref(), "==" | "!=") {
                    self.named.insert(constant);
                }

                Some(holds)
            }
            _ => None,
        }
    }

    /// 收出来的表（键待填）；不够格时为 null。
    fn table(&self, root: i32) -> Option<ResolvedJumpTable> {
        if self.inner.is_empty() || self.label.is_none() {
            return None;
        }

        let mut fallback: Option<i32> = None;
        let mut cases: Vec<(i64, BlockId)> = Vec::new();
        let mut finite = 0usize;
        for target in self.order.iter().copied() {
            if target == root || self.inner.contains(&target) {
                return None;
            }

            let Some(labels) = self
                .leaves
                .get(&target)
                .expect("order 与 leaves 同步登记")
                .enumerate(MAXIMUM_LABELS_PER_CASE)
            else {
                if fallback.is_some() {
                    return None;
                }
                fallback = Some(target);
                continue;
            };

            if labels.iter().any(|label| !self.named.contains(label)) {
                return None;
            }

            finite += 1;
            cases.extend(labels.iter().map(|label| (*label, BlockId(target))));
        }

        // 没有关系枢轴的两路相等判断多半是源码里连着写的两句提前返回（`if (n == 0) return A; if (n == 1) return B; …`），
        // 收成 switch 就把后面整个方法体塞进了 default；见过枢轴（二分查找，源码就是 switch）或有三个以上去处才收。
        let other = fallback?;
        if finite < (if self.saw_relation { 2 } else { 3 }) || cases.len() > MAXIMUM_LABELS {
            return None;
        }

        cases.sort_by_key(|item| item.0);
        Some(ResolvedJumpTable {
            branch_address: 0,
            table_address: 0,
            cases,
            default: BlockId(other),
            sparse_label: self.label.clone().map(|e| (*e).clone()),
        })
    }
}

// ---------------------------------------------------------------------------
// NOTE(port): 以下 `SelectorValues` 与 `SelectorTests` 是 C# `SelectorValues.cs`
// （218 行）的就地移植——该文件本身尚未在 Rust 侧落地，见文件头 NOTE。
// 逻辑与 C# 逐行对应（含规范化合并、枚举上限、无符号模式只定一次等口径）。

/// 整数值集合：按值排好的不相交闭区间。选择子上的判定树（块图上的、语法树上的）按它一路劈值域。
#[derive(Clone, Debug, PartialEq)]
struct SelectorValues {
    ranges: Vec<(i64, i64)>,
}

impl SelectorValues {
    fn none() -> Self {
        Self { ranges: Vec::new() }
    }

    fn all() -> Self {
        Self {
            ranges: vec![(i64::MIN, i64::MAX)],
        }
    }

    fn non_negative() -> Self {
        Self {
            ranges: vec![(0, i64::MAX)],
        }
    }

    fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    fn single(value: i64) -> Self {
        Self {
            ranges: vec![(value, value)],
        }
    }

    fn relation(relation: &str, constant: i64) -> Self {
        match relation {
            "==" => Self::single(constant),
            "!=" => Self::all().except(&Self::single(constant)),
            "<" => {
                if constant == i64::MIN {
                    Self::none()
                } else {
                    Self {
                        ranges: vec![(i64::MIN, constant - 1)],
                    }
                }
            }
            "<=" => Self {
                ranges: vec![(i64::MIN, constant)],
            },
            ">" => {
                if constant == i64::MAX {
                    Self::none()
                } else {
                    Self {
                        ranges: vec![(constant + 1, i64::MAX)],
                    }
                }
            }
            ">=" => Self {
                ranges: vec![(constant, i64::MAX)],
            },
            _ => Self::none(),
        }
    }

    fn union(&self, other: &SelectorValues) -> Self {
        let mut ranges = self.ranges.clone();
        ranges.extend(other.ranges.iter().copied());
        Self::normalize(ranges)
    }

    fn intersect(&self, other: &SelectorValues) -> Self {
        let mut result: Vec<(i64, i64)> = Vec::new();
        for (low, high) in self.ranges.iter().copied() {
            for (other_low, other_high) in other.ranges.iter().copied() {
                let from = low.max(other_low);
                let to = high.min(other_high);
                if from <= to {
                    result.push((from, to));
                }
            }
        }

        Self::normalize(result)
    }

    fn except(&self, other: &SelectorValues) -> Self {
        let mut result: Vec<(i64, i64)> = self.ranges.clone();
        for (cut_low, cut_high) in other.ranges.iter().copied() {
            let mut next: Vec<(i64, i64)> = Vec::new();
            for (low, high) in result.iter().copied() {
                if cut_high < low || cut_low > high {
                    next.push((low, high));
                    continue;
                }

                if cut_low > low {
                    next.push((low, cut_low - 1));
                }

                if cut_high < high {
                    next.push((cut_high + 1, high));
                }
            }

            result = next;
        }

        Self::normalize(result)
    }

    /// 有限且不超过 `limit` 个值时列出来，否则 `None`。
    fn enumerate(&self, limit: i32) -> Option<Vec<i64>> {
        let mut values: Vec<i64> = Vec::new();
        for (low, high) in self.ranges.iter().copied() {
            // C# 的 `high - low >= limit` 在满域时回绕为负、靠后面的 Min/Max 检查兜住；
            // 这里用 i128 差值取同一结论，且不溢出。
            if (high as i128 - low as i128) >= limit as i128 || low == i64::MIN || high == i64::MAX
            {
                return None;
            }

            let mut value = low;
            loop {
                values.push(value);
                if values.len() > limit as usize {
                    return None;
                }
                if value == high {
                    break;
                }
                value += 1;
            }
        }

        if values.is_empty() {
            None
        } else {
            Some(values)
        }
    }

    fn normalize(ranges: Vec<(i64, i64)>) -> Self {
        let mut sorted = ranges;
        sorted.sort_by_key(|range| range.0);
        let mut merged: Vec<(i64, i64)> = Vec::new();
        for range in sorted.iter().copied() {
            if !merged.is_empty() {
                let last = merged.last_mut().expect("checked above");
                if last.1 == i64::MAX {
                    continue;
                }
                if range.0 <= last.1 + 1 {
                    last.1 = last.1.max(range.1);
                    continue;
                }
            }
            merged.push(range);
        }

        Self { ranges: merged }
    }
}

/// 选择子与整数常量的比较：哪一侧是选择子、条件成立时选择子取哪些值。块图上的比较树和语法树上的判定树共用。
struct SelectorTests;

impl SelectorTests {
    /// 一次比较（常量一侧已经拆出来，`flipped` 为真时常量在左）成立的值集合。关系比较第一次见到时定下有无符号，
    /// 有符号与无符号不混用、无符号不和负常量比；相等比较给出 case 标签的样板（`label`：比较里那颗常量）。
    /// 不是这几种比较、或有无符号对不上时为 `None`，三个状态都不动。
    fn comparison(
        op: &str,
        constant: i64,
        flipped: bool,
        label: &Arc<SemanticExpression>,
        unsigned_mode: &mut Option<bool>,
        saw_relation: &mut bool,
        label_template: &mut Option<Arc<SemanticExpression>>,
    ) -> Option<SelectorValues> {
        let unsigned = op.ends_with('u');
        let relation = if unsigned { &op[..op.len() - 1] } else { op };
        if matches!(relation, "<" | "<=" | ">" | ">=") {
            if unsigned_mode.is_some_and(|mode| mode != unsigned) || (unsigned && constant < 0) {
                return None;
            }

            *unsigned_mode = Some(unsigned);
            *saw_relation = true;
        } else if unsigned || !matches!(relation, "==" | "!=") {
            return None;
        } else if label_template.is_none() {
            *label_template = Some(label.clone());
        }

        let holds = SelectorValues::relation(
            if flipped {
                Self::flip(relation)
            } else {
                relation
            },
            constant,
        );
        if *unsigned_mode == Some(true) {
            Some(holds.intersect(&SelectorValues::non_negative()))
        } else {
            Some(holds)
        }
    }

    fn flip(relation: &str) -> &str {
        match relation {
            "<" => ">",
            "<=" => ">=",
            ">" => "<",
            ">=" => "<=",
            _ => relation,
        }
    }

    /// 能当选择子的表达式：局部、形参或字段（宽度转换剥掉），类型是整数 / 枚举 / 值类型。
    fn is_selector(expression: &Arc<SemanticExpression>) -> bool {
        matches!(
            Self::peel(expression).kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
        ) && matches!(
            expression.ty,
            TypeConstraint::Enum { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::ManagedValue { .. }
        )
    }

    fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let current = IntegerWidthMasks::peel_widening(expression);
        IntegerWidthMasks::try_peel(&current, None).unwrap_or(current)
    }

    fn same_selector(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&Self::peel(left).kind, &Self::peel(right).kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    receiver: a_receiver,
                    is_static: a_static,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    receiver: b_receiver,
                    is_static: b_static,
                },
            ) => {
                a_key == b_key
                    && a_static == b_static
                    && match (a_receiver, b_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_selector(a, b),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn try_constant(expression: &Arc<SemanticExpression>) -> Option<i64> {
        SemanticConstants::try_int64(&IntegerWidthMasks::peel_widening(expression))
    }
}
