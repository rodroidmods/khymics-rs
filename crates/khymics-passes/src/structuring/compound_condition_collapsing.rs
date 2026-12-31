//! Port of `Khymics.Decompiler/Structuring/CompoundConditionCollapsing.cs` (480 lines):
//! 在块图上把短路求值的条件链收回一个复合条件，再交给尾巴复制与区域归约。
//!
//! C# 的 `if (a || b) X; else Y;` 编出来是两块：A 测 a，真去 X、假去 B；B 只测 b，真去 X、假去 Y。
//! X 因此有两个前驱，后面的尾巴复制把它抄进 A、B 各一份（`if (a) X; else if (b) X; else Y;`），
//! 或者 clang 合并过的 `return true` 被当成两处源码各拆一份——`||` 就再也拼不回来
//! （四个游戏里产物的 `||` 只有源码的 22%–44%）。在复制之前先合：
//! - A 假去 B、B 真去 A 的真后继：`a || b`；B 假去 A 的真后继：`a || !b`。
//! - A 真去 B、B 假去 A 的假后继：`a && b`；B 真去 A 的假后继：`a && !b`。
//!
//! 语义完全相同：b 只在 A 那一测没定下来时才求值，短路正是这样。B 必须只有 A 一个前驱（含异常边）、
//! 和 A 同一组异常后继，除了条件分支只能有给条件准备的单次使用临时量（`t = op_Equality(x, null); if (t)`）：
//! 临时量在方法里只被这一处读，读在条件里无条件先求值的位置（之前只算寄存器值），代回条件之后求值的时刻与次序都不变。
//! 两个条件都得是 bool（寄存器宽度推出来的整数写成 `a || b` 编不过）。跳转表核实过的越界守卫不并
//! （并了就认不出它是守卫）；只是有一条边通到分发块的普通条件照并。判据只看块图与数据流，不绑类型名、方法名或 Unity 版本。

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk as CoreWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    Signedness, TypeConstraint,
};

use crate::semantics::semantic_reachability::SemanticReachability;
use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::condition_merge_pass::ConditionMergePass;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::ISwitchStructureProvider;

/// C# `CompoundConditionCollapsing`（internal static helper，非 pass）：
/// `Apply(method, switches)` 在块图上把短路条件链合并，返回新方法。
pub struct CompoundConditionCollapsing;

const MAXIMUM_MERGES: i32 = 4096;

struct ConditionalBranchData {
    condition: Arc<SemanticExpression>,
    true_block: i32,
    false_block: i32,
    evidence: khymics_core::evidence::EvidenceSet,
}

struct TestResult {
    chain: Vec<i32>,
    statements: Vec<SemanticStatement>,
    branch: ConditionalBranchData,
    handlers: Arc<[i32]>,
}

struct ValueArmResult {
    chain: Vec<i32>,
    statements: Vec<SemanticStatement>,
    join: i32,
}

struct ConstantArmResult {
    value: bool,
    removable: Vec<i32>,
}

struct ValueMergeResult {
    assign: SemanticStatement,
    join: i32,
    removed: Vec<i32>,
}

impl CompoundConditionCollapsing {
    /// C# `Apply(SemanticMethod, ISwitchStructureProvider? = null)`。
    pub fn apply(
        method: &SemanticMethod,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> SemanticMethod {
        let mut blocks: BTreeMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut merged = 0;
        while merged < MAXIMUM_MERGES && Self::try_merge_one(method, &mut blocks, switches) {
            merged += 1;
        }

        if merged == 0 {
            return method.clone();
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in method.blocks.iter() {
            if let Some(kept) = blocks.get(&block.id) {
                result.add_block(kept.clone());
            }
        }

        result.diagnostics.extend_from(&method.diagnostics);

        result
    }

    fn try_merge_one(
        method: &SemanticMethod,
        blocks: &mut BTreeMap<i32, SemanticBlock>,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> bool {
        let mut predecessors: HashMap<i32, i32> = HashMap::new();
        for block in blocks.values() {
            // 跳转表的 case 边也是前驱：看不见它的话，是 case 目标的块会被当成只有一个前驱并掉，表就指向不存在的块了。
            let successors: Vec<i32> = if matches!(
                block.statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            ) && let Some(table) =
                switches.and_then(|s| s.get_switch(method, block))
            {
                let mut targets: Vec<i32> =
                    table.cases.iter().map(|item| item.target_block).collect();
                targets.push(table.default_block);
                targets
            } else {
                SemanticReachability::successors(block)
            };
            let mut seen: HashSet<i32> = HashSet::new();
            for successor in successors {
                if seen.insert(successor) {
                    *predecessors.entry(successor).or_insert(0) += 1;
                }
            }
        }

        let landing_pads: HashSet<i32> = blocks
            .values()
            .filter(|block| !block.exception_successors.is_empty())
            .flat_map(|block| block.exception_successors.iter().copied())
            .collect();
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        let mut definitions: HashMap<i32, i32> = HashMap::new();
        for statement in blocks.values().flat_map(|block| block.statements.iter()) {
            SemanticSubstitution::count_uses_statement(statement, &mut uses);
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *definitions.entry(*id).or_insert(0) += 1;
            }
        }

        // 外层块按编号有序扫描（C# OrderBy(block.Id)）。
        let outer_ids: Vec<i32> = blocks.keys().copied().collect();
        for outer_id in outer_ids {
            let Some(outer) = blocks.get(&outer_id).cloned() else {
                continue;
            };
            let Some(SemanticStatementKind::ConditionalBranch {
                condition: first_condition,
                true_block: first_true,
                false_block: first_false,
            }) = outer
                .statements
                .last()
                .map(|statement| statement.kind.clone())
            else {
                continue;
            };
            let first_evidence = outer
                .statements
                .last()
                .map(|statement| statement.evidence.clone())
                .unwrap_or_default();
            if first_true == first_false || !Self::is_boolean_valued(&first_condition) {
                continue;
            }
            let first = ConditionalBranchData {
                condition: first_condition,
                true_block: first_true,
                false_block: first_false,
                evidence: first_evidence,
            };

            for inner_id in [first.false_block, first.true_block] {
                let Some(test) = Self::test_chain(
                    method,
                    blocks,
                    &outer,
                    inner_id,
                    &predecessors,
                    &landing_pads,
                ) else {
                    continue;
                };
                let Some(condition) = Self::fold(
                    &test.statements,
                    test.branch.condition.clone(),
                    &uses,
                    &definitions,
                ) else {
                    continue;
                };
                if !Self::is_boolean_valued(&condition) {
                    continue;
                }
                let targets = [
                    first.true_block,
                    first.false_block,
                    test.branch.true_block,
                    test.branch.false_block,
                ];
                if targets.iter().any(|&target| {
                    Self::guards_dispatch(method, blocks, switches, target, outer.id, &test.chain)
                }) {
                    continue;
                }

                let second = &test.branch;
                let shape: Option<(&str, bool, i32, i32)> = if inner_id == first.false_block {
                    if second.true_block == first.true_block {
                        Some(("||", false, first.true_block, second.false_block))
                    } else if second.false_block == first.true_block {
                        Some(("||", true, first.true_block, second.true_block))
                    } else {
                        None
                    }
                } else if second.false_block == first.false_block {
                    Some(("&&", false, second.true_block, first.false_block))
                } else if second.true_block == first.false_block {
                    Some(("&&", true, second.false_block, first.false_block))
                } else {
                    None
                };
                let Some((operator, negate, merge_true, merge_false)) = shape else {
                    continue;
                };

                let right = if negate {
                    StructuredStatementFactory::negate(&condition)
                } else {
                    condition
                };
                let evidence = first.evidence.union(&second.evidence);
                let compound = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(operator),
                        left: first.condition.clone(),
                        right,
                    },
                    ty: first.condition.ty.clone(),
                    evidence: evidence.clone(),
                });
                let mut new_outer = outer.clone();
                let mut statements: Vec<SemanticStatement> =
                    outer.statements.iter().cloned().collect();
                let last_index = statements.len() - 1;
                statements[last_index] = SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition: compound,
                        true_block: merge_true,
                        false_block: merge_false,
                    },
                    evidence: evidence.clone(),
                };
                new_outer.statements = Arc::from(statements);
                new_outer.exception_successors = test.handlers.clone();
                blocks.insert(outer.id, new_outer);
                for removed in &test.chain {
                    blocks.remove(removed);
                }
                return true;
            }

            // 值的短路（`bool x = a && b` 编出来的形状）：一臂只给 b 求值写进 x，另一臂只把常量 0 / 1 写进同一个 x，
            // 两臂落到同一个汇合点 J。A 直接写 x = a && b（或 !a || b、a || b、!a && b）再跳 J：汇合点的 φ 收成一个值，
            // 后面的尾巴复制不会把 J 抄进两臂、把 b 和常量各自代进 J 里的运算。
            if let Some(valued) = Self::value_merge(
                method,
                blocks,
                &outer,
                &first,
                &predecessors,
                &landing_pads,
                &uses,
                &definitions,
            ) {
                let mut new_outer = outer.clone();
                let mut statements: Vec<SemanticStatement> =
                    outer.statements.iter().cloned().collect();
                statements.pop();
                let branch = SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: valued.join,
                    },
                    evidence: valued.assign.evidence.clone(),
                };
                statements.push(valued.assign);
                statements.push(branch);
                new_outer.statements = Arc::from(statements);
                blocks.insert(outer.id, new_outer);
                for removed in &valued.removed {
                    blocks.remove(removed);
                }
                return true;
            }
        }

        false
    }

    // 去处是一处分发（间接分支块），而这两测里有一测正是那张表核实过的越界守卫（`idx > N` 去 default）：不并——
    // 守卫并进复合条件之后提供者就认不出它，分发块自己那条走不到的 default 会被当真。
    // 表的事实问不到时也不并（不知道谁是守卫）。别的条件只是碰巧一条边通到分发块（比较树收成的分发没有守卫；
    // `if (a || b) X; else switch (c) { … }` 的 b）：照并，否则后面的尾巴复制把 X 抄成两份，`||` 再也拼不回来。
    fn guards_dispatch(
        method: &SemanticMethod,
        blocks: &BTreeMap<i32, SemanticBlock>,
        switches: Option<&dyn ISwitchStructureProvider>,
        target: i32,
        outer_id: i32,
        inner: &[i32],
    ) -> bool {
        let Some(reached) = blocks.get(&target) else {
            return false;
        };
        if !matches!(
            reached.statements.last().map(|s| &s.kind),
            Some(SemanticStatementKind::IndirectBranch { .. })
        ) {
            return false;
        }
        match switches.and_then(|s| s.get_switch(method, reached)) {
            None => true,
            Some(table) => match table.guard_block {
                Some(guard) => guard == outer_id || inner.contains(&guard),
                None => false,
            },
        }
    }

    fn value_merge(
        method: &SemanticMethod,
        blocks: &BTreeMap<i32, SemanticBlock>,
        outer: &SemanticBlock,
        first: &ConditionalBranchData,
        predecessors: &HashMap<i32, i32>,
        landing_pads: &HashSet<i32>,
        uses: &IndexMap<i32, i32>,
        definitions: &HashMap<i32, i32>,
    ) -> Option<ValueMergeResult> {
        for value_is_true in [true, false] {
            let (value_start, constant_start) = if value_is_true {
                (first.true_block, first.false_block)
            } else {
                (first.false_block, first.true_block)
            };
            let Some(arm) = Self::value_arm(
                method,
                blocks,
                outer,
                value_start,
                predecessors,
                landing_pads,
            ) else {
                continue;
            };
            let Some(last) = arm.statements.last() else {
                continue;
            };
            let SemanticStatementKind::Assign {
                target,
                value: assigned,
            } = &last.kind
            else {
                continue;
            };
            let target = target.clone();
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };
            let target_id = *target_id;
            let prefix = &arm.statements[..arm.statements.len() - 1];
            let Some(value) = Self::fold(prefix, assigned.clone(), uses, definitions) else {
                continue;
            };
            if !Self::is_boolean_valued(&value) {
                continue;
            }
            let Some(constant) = Self::constant_arm(
                method,
                blocks,
                outer,
                constant_start,
                arm.join,
                target_id,
                predecessors,
                landing_pads,
            ) else {
                continue;
            };
            if let Some(join) = blocks.get(&arm.join)
                && matches!(
                    join.statements.last().map(|s| &s.kind),
                    Some(SemanticStatementKind::IndirectBranch { .. })
                )
            {
                continue;
            }

            // x = a ? b : K（值在真臂）或 x = a ? K : b（值在假臂）。
            let (operator, negate) = match (value_is_true, constant.value) {
                (true, true) => ("||", true),
                (true, false) => ("&&", false),
                (false, true) => ("||", false),
                (false, false) => ("&&", true),
            };
            let evidence = first.evidence.union(&last.evidence);
            let left = if negate {
                StructuredStatementFactory::negate(&first.condition)
            } else {
                first.condition.clone()
            };
            // x 常是寄存器宽度的整数（存 0 / 1）：复合值本身是 bool，写进整数局部时由发射层补转换。
            let compound = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(operator),
                    left,
                    right: value,
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: evidence.clone(),
            });
            let assign = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target,
                    value: compound,
                },
                evidence: evidence.clone(),
            };
            let mut removed = arm.chain.clone();
            removed.extend(constant.removable.iter().copied());
            return Some(ValueMergeResult {
                assign,
                join: arm.join,
                removed,
            });
        }

        None
    }

    // 值那一臂：从 A 的后继起只经 goto 相连、每块只有上一块一个前驱的一串直线块；第一个不止一个前驱的块就是汇合点。
    fn value_arm(
        method: &SemanticMethod,
        blocks: &BTreeMap<i32, SemanticBlock>,
        outer: &SemanticBlock,
        start: i32,
        predecessors: &HashMap<i32, i32>,
        landing_pads: &HashSet<i32>,
    ) -> Option<ValueArmResult> {
        let mut chain: Vec<i32> = Vec::new();
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut current = start;
        while predecessors.get(&current).copied().unwrap_or(0) == 1 {
            if current == outer.id
                || current == method.entry_block_id
                || landing_pads.contains(&current)
                || chain.contains(&current)
            {
                return None;
            }
            let block = blocks.get(&current)?;
            if block.exception_successors != outer.exception_successors {
                return None;
            }
            let SemanticStatementKind::Branch { target_block: next } =
                &block.statements.last()?.kind
            else {
                return None;
            };
            let next = *next;
            chain.push(current);
            statements.extend(
                block.statements[..block.statements.len() - 1]
                    .iter()
                    .cloned(),
            );
            current = next;
        }

        if chain.is_empty() || statements.is_empty() || current == outer.id {
            None
        } else {
            Some(ValueArmResult {
                chain,
                statements,
                join: current,
            })
        }
    }

    // 常量那一臂：经空跳板（可以与别的路径共用）走到汇合点，一路上只有一句 x = 0 / 1。只有这条路才走到的开头那几块随合并删掉。
    fn constant_arm(
        method: &SemanticMethod,
        blocks: &BTreeMap<i32, SemanticBlock>,
        outer: &SemanticBlock,
        start: i32,
        join_id: i32,
        local_id: i32,
        predecessors: &HashMap<i32, i32>,
        landing_pads: &HashSet<i32>,
    ) -> Option<ConstantArmResult> {
        let mut removable: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut exclusive = true;
        let mut only: Option<SemanticStatement> = None;
        let mut current = start;
        while current != join_id {
            if current == outer.id
                || current == method.entry_block_id
                || landing_pads.contains(&current)
                || !seen.insert(current)
                || seen.len() > 8
            {
                return None;
            }
            let block = blocks.get(&current)?;
            if block.exception_successors != outer.exception_successors {
                return None;
            }
            let SemanticStatementKind::Branch { target_block: next } =
                &block.statements.last()?.kind
            else {
                return None;
            };
            let next = *next;

            exclusive &= predecessors.get(&current).copied().unwrap_or(0) == 1;
            if exclusive {
                removable.push(current);
            }

            for statement in block.statements[..block.statements.len() - 1].iter() {
                if only.is_some() {
                    return None;
                }
                only = Some(statement.clone());
            }

            current = next;
        }

        let only = only?;
        let SemanticStatementKind::Assign { target, value } = &only.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        if *id != local_id {
            return None;
        }
        let number = crate::semantics::semantic_constants::SemanticConstants::try_int64(value)?;
        if number != 0 && number != 1 {
            return None;
        }
        Some(ConstantArmResult {
            value: number == 1,
            removable,
        })
    }

    // 从 A 的这个后继起，只经 goto 相连、每块只有上一块一个前驱（含异常边）、异常后继都与 A 相同的一串直线块，
    // 末块以条件分支收尾：这一串只在给 b 求值（条件常被调用 / 取字段切成几块：`t = x.f; goto` → `u = op_Equality(t, y); goto` → `if (u)`）。
    // 只是看穿这串块，合不成就原样不动——不先把直线块接起来，免得改掉落地点 / catch 体的块形。
    // 第二个条件的那串块受某个 try 保护、A 不受（`converter != null && converter.CanRead`：取值器那一块有落地点，判空那一块
    // 没有调用、什么也不会抛）时，合起来的条件就在那个 try 里：A 只有那一句分支、条件不会抛，合并后的块接过那组落地点，
    // 每个能抛的地方归属不变。以前要求两边落地点完全一样，这种 && 合不起来，共用的 else 块成了两个条件的汇合，
    // try 里的整个循环体归约不掉（Newtonsoft PopulateList 退回显式控制流，再被拼成层层嵌套的标志 do-while）。
    fn test_chain(
        method: &SemanticMethod,
        blocks: &BTreeMap<i32, SemanticBlock>,
        outer: &SemanticBlock,
        start: i32,
        predecessors: &HashMap<i32, i32>,
        landing_pads: &HashSet<i32>,
    ) -> Option<TestResult> {
        let mut chain: Vec<i32> = Vec::new();
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut current = start;
        loop {
            if current == outer.id
                || current == method.entry_block_id
                || predecessors.get(&current).copied().unwrap_or(0) != 1
                || landing_pads.contains(&current)
                || chain.contains(&current)
            {
                return None;
            }
            let block = blocks.get(&current)?.clone();
            chain.push(current);
            match block.statements.last().map(|s| &s.kind) {
                Some(SemanticStatementKind::Branch { target_block: next }) => {
                    let next = *next;
                    statements.extend(
                        block.statements[..block.statements.len() - 1]
                            .iter()
                            .cloned(),
                    );
                    current = next;
                }
                Some(SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                }) if !chain.contains(true_block) && !chain.contains(false_block) => {
                    let branch = ConditionalBranchData {
                        condition: condition.clone(),
                        true_block: *true_block,
                        false_block: *false_block,
                        evidence: block
                            .statements
                            .last()
                            .map(|s| s.evidence.clone())
                            .unwrap_or_default(),
                    };
                    statements.extend(
                        block.statements[..block.statements.len() - 1]
                            .iter()
                            .cloned(),
                    );
                    let chain_blocks: Vec<&SemanticBlock> = chain
                        .iter()
                        .map(|id| blocks.get(id).expect("chain block exists"))
                        .collect();
                    let handlers = Self::shared_handlers(outer, &chain_blocks)?;
                    return Some(TestResult {
                        chain,
                        statements,
                        branch,
                        handlers,
                    });
                }
                _ => return None,
            }
        }
    }

    /// 合并后那一块的落地点：A 与链上各块里，有落地点的必须是同一组；没有落地点的那些块什么也不会抛
    /// （只有一句分支或给局部赋值，表达式只读局部 / 形参 / 常量、只做比较与不会抛的运算：不调用、不访存、不除、不转换引用）。
    /// 合起来的条件里每个能抛的地方都还在原来那个 try 里，什么也不会抛的地方放进 try 也不改变语义。
    fn shared_handlers(outer: &SemanticBlock, chain: &[&SemanticBlock]) -> Option<Arc<[i32]>> {
        let mut all: Vec<&SemanticBlock> = Vec::with_capacity(chain.len() + 1);
        all.push(outer);
        all.extend(chain.iter().copied());
        // 都不受保护（方法里没有 try，或这段在 try 外）就是同一组：空。只有一部分受保护时，不受保护的那些才要求什么也不会抛。
        let shared = all
            .iter()
            .find(|block| !block.exception_successors.is_empty())
            .map(|block| block.exception_successors.clone());
        let Some(shared) = shared else {
            return Some(outer.exception_successors.clone());
        };

        if all.iter().all(|block| {
            if block.exception_successors.is_empty() {
                Self::cannot_throw(block)
            } else {
                block.exception_successors == shared
            }
        }) {
            Some(shared)
        } else {
            None
        }
    }

    fn cannot_throw(block: &SemanticBlock) -> bool {
        block
            .statements
            .iter()
            .all(|statement| match &statement.kind {
                SemanticStatementKind::Branch { .. } => true,
                SemanticStatementKind::ConditionalBranch { condition, .. } => Self::pure(condition),
                SemanticStatementKind::Assign { target, value } => {
                    matches!(target.kind, SemanticExpressionKind::Local { .. }) && Self::pure(value)
                }
                _ => false,
            })
    }

    fn pure(expression: &Arc<SemanticExpression>) -> bool {
        CoreWalk::all(Some(expression))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => {
                    !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                }
                SemanticExpressionKind::Unary { operator, .. } => {
                    matches!(operator.as_ref(), "!" | "-" | "~")
                }
                _ => false,
            })
    }

    /// 内块的条件（或值那一臂写进 x 的值），连同前面给它准备的单次使用临时量一并代回（从后往前）。临时量只在方法里定义一次、
    /// 只被这个表达式读一次，且读在表达式里无条件先求值的位置（之前只算寄存器值）：代回之后求值的时刻、次序与有无都不变。
    /// 别的语句一律不收。
    fn fold(
        prefix: &[SemanticStatement],
        expression: Arc<SemanticExpression>,
        uses: &IndexMap<i32, i32>,
        definitions: &HashMap<i32, i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut condition = expression;
        for statement in prefix.iter().rev() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return None;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return None;
            };
            let temporary_id = *id;
            if uses.get(&temporary_id).copied().unwrap_or(0) != 1
                || definitions.get(&temporary_id).copied().unwrap_or(0) != 1
                || !Self::read_first(&condition, temporary_id)
            {
                return None;
            }
            let value = value.clone();
            condition = SemanticExpressionRewrite::expression(
                condition,
                &|node: Arc<SemanticExpression>| {
                    if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == temporary_id)
                    {
                        value.clone()
                    } else {
                        node
                    }
                },
                true,
            );
        }
        Some(condition)
    }

    /// 按求值次序走 `expression`：读到这个局部之前只碰过寄存器值（局部、形参、常量与它们的运算），
    /// 而且它在无条件求值的部分（短路运算的右侧、三元式的两臂都不算）。
    /// NOTE(port): C# `SemanticExpressionRewrite.Expression` 的 lambda 穿透默认与否未在原文件
    /// 显式给出；此处按 Rust 兄弟用例以 `descend_into_lambdas=true` 传入。
    fn read_first(expression: &Arc<SemanticExpression>, local_id: i32) -> bool {
        let pure = Cell::new(true);
        Self::read_first_visit(expression, local_id, &pure) == Some(true)
    }

    fn read_first_visit(
        node: &SemanticExpression,
        local_id: i32,
        pure: &Cell<bool>,
    ) -> Option<bool> {
        match &node.kind {
            SemanticExpressionKind::Local { id, .. } if *id == local_id => Some(pure.get()),
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => None,
            SemanticExpressionKind::Binary { operator, left, .. }
                if matches!(operator.as_ref(), "&&" | "||") =>
            {
                Self::read_first_visit(left, local_id, pure)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
                let found = Self::read_first_visit(left, local_id, pure)
                    .or_else(|| Self::read_first_visit(right, local_id, pure));
                if found.is_some() {
                    return found;
                }
                if !(matches!(operator.as_ref(), "/" | "%")
                    && matches!(node.ty, TypeConstraint::Float { .. }))
                {
                    pure.set(false);
                }
                None
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::read_first_visit(left, local_id, pure)
                    .or_else(|| Self::read_first_visit(right, local_id, pure))
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let found = Self::read_first_visit(operand, local_id, pure);
                if found.is_some() {
                    return found;
                }
                if matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "cast"
                        | "unbox"
                        | "box"
                ) {
                    pure.set(false);
                }
                None
            }
            SemanticExpressionKind::Lambda { .. } => {
                // lambda 体不在这里求值。
                pure.set(false);
                None
            }
            _ => {
                // 调用、字段 / 元素读、分配……先求值它的子表达式，再求值它自己：子表达式里先读到就算，
                // 否则它本身算一次有副作用 / 读内存的求值。
                let is_select = matches!(
                    &node.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if SemanticSubstitution::is_select(name)
                );
                for child in CoreWalk::children(node) {
                    if is_select {
                        return Self::read_first_visit(&child, local_id, pure).or_else(|| {
                            pure.set(false);
                            Some(false)
                        });
                    }
                    if let Some(found) = Self::read_first_visit(&child, local_id, pure) {
                        return Some(found);
                    }
                }
                pure.set(false);
                None
            }
        }
    }

    /// NOTE(port): 已回接共享 ConditionMergePass::is_boolean_valued（P3-12）。
    fn is_boolean_valued(condition: &SemanticExpression) -> bool {
        ConditionMergePass::is_boolean_valued(condition)
    }
}
