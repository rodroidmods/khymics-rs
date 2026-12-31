//! Port of `Khymics.Decompiler/Structuring/JumpTableSwitchProvider.cs` (544 lines):
//! 把机器层解出的紧凑跳转表接给结构化层。
//!
//! NOTE(port): C# 类可变字段（`_cachedMethod`/`_definitions`/`_guardsByTarget`/
//! `LastRejectReason`）在 Rust trait 接口 `ISwitchStructureProvider::get_switch(&self)`
//! 下须内部可变性，统一收进 `Mutex<ProviderState>`；缓存按方法指针地址比对，
//! 等价 C# `ReferenceEquals(_cachedMethod, method)`。C# 向下转型取面
//! （`options.SwitchProvider as JumpTableSwitchProvider)?.Registry`、
//! `provider.LastRejectReason`）由本类型的固有方法承接：
//! `registry()` / `registry_clone()` / `last_reject_reason()`（固有面），
//! trait 面另行仅实现 `get_switch` + 重写 `last_reject_reason`。
//! NOTE(port): 空跳转表时 C# `table.Cases.Min(...)` 抛异常；Rust 以 `unwrap_or(0)`
//! 兜底（真表恒非空，见 `arm64_jump_table_resolver` 的非空保证）。
//! NOTE(port): `RetypedValue` 的 `char` 分支，Rust `char` 不可为孤立代理项，
//! 以 `char::from_u32((value as u16) as u32).unwrap_or('\0')` 近似 C# `(char)value`。

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_frontend::disasm::arm64_jump_table_resolver::{JumpTableRegistry, ResolvedJumpTable};

use crate::semantics::integer_width_masks::IntegerWidthMasks;
use crate::semantics::semantic_definitions::SemanticDefinitions;
use crate::semantics::semantic_reachability::SemanticReachability;

use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{ISwitchStructureProvider, SwitchCaseStructure, SwitchStructure};

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;
/// (块, 条件分支语句)
type GuardInfo = (SemanticBlock, SemanticStatement);
type GuardsByTarget = IndexMap<i32, Vec<GuardInfo>>;

struct ProviderState {
    last_reject_reason: Option<Arc<str>>,
}

/// C# `JumpTableSwitchProvider(JumpTableRegistry registry)`。
pub struct JumpTableSwitchProvider {
    registry: JumpTableRegistry,
    state: Mutex<ProviderState>,
}

impl JumpTableSwitchProvider {
    /// C# 主构造函数（`registry ?? throw new ArgumentNullException` 在 Rust 以
    /// 非空类型 `JumpTableRegistry` 表达，无 null 面）。
    pub fn new(registry: JumpTableRegistry) -> Self {
        Self {
            registry,
            state: Mutex::new(ProviderState {
                last_reject_reason: None,
            }),
        }
    }

    /// C# `Registry`（internal get）：登记跳转表的共享注册表引用。
    pub fn registry(&self) -> &JumpTableRegistry {
        &self.registry
    }

    /// `Registry` 的共享克隆（`JumpTableRegistry` 内部为 `Arc<Mutex<…>>`，
    /// 克隆后与原表共享同一批登记；供调用方持有 `Option<JumpTableRegistry>` 面）。
    pub fn registry_clone(&self) -> JumpTableRegistry {
        self.registry.clone()
    }

    /// C# `LastRejectReason`（public get, private set）：最近一次拒绝的原因。
    pub fn last_reject_reason(&self) -> Option<Arc<str>> {
        let state = self.lock_state();
        state.last_reject_reason.clone()
    }

    /// C# `GetSwitch`（接口实现面的固有等价面，供具体类型直接调用）。
    pub fn get_switch(
        &self,
        method: &SemanticMethod,
        block: &SemanticBlock,
    ) -> Option<SwitchStructure> {
        self.get_switch_inner(method, block)
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, ProviderState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn set_last_reject_reason(&self, reason: Option<Arc<str>>) {
        self.lock_state().last_reject_reason = reason;
    }

    fn get_switch_inner(
        &self,
        method: &SemanticMethod,
        block: &SemanticBlock,
    ) -> Option<SwitchStructure> {
        let branch = match block.statements.last() {
            Some(statement)
                if matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. }) =>
            {
                statement
            }
            _ => return None,
        };
        let branch_target = match &branch.kind {
            SemanticStatementKind::IndirectBranch { target } => target.clone(),
            _ => unreachable!("checked above"),
        };
        let branch_evidence = branch.evidence.clone();

        self.set_last_reject_reason(None);
        let Some(table) = self.find_table(branch) else {
            self.set_last_reject_reason(Some(Arc::from("证据地址对不上已登记的跳转表")));
            return None;
        };

        let blocks: IndexMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|item| (item.id, item)).collect();
        let mut candidate_ids: Vec<i32> = table.cases.iter().map(|(_, target)| target.0).collect();
        if table.sparse_label.is_some() {
            candidate_ids.push(table.default.0);
        }
        let mut missing: Vec<i32> = Vec::new();
        for id in candidate_ids {
            if !blocks.contains_key(&id) && !missing.contains(&id) {
                missing.push(id);
            }
        }
        if !missing.is_empty() {
            let joined = missing
                .iter()
                .map(|id| format!("B{id}"))
                .collect::<Vec<_>>()
                .join(",");
            self.set_last_reject_reason(Some(Arc::from(format!(
                "跳转表有 case 目标块不在方法里（{joined}）"
            ))));
            return None;
        }

        // 从比较树收出来的分发：值、default 都在表里，选择子就是分支语句带着的那颗表达式，没有守卫要找。
        if let Some(label) = &table.sparse_label {
            let cases: Vec<SwitchCaseStructure> = table
                .cases
                .iter()
                .map(|(case, target)| SwitchCaseStructure {
                    matched: Self::sparse_match(label, *case, &branch_evidence),
                    target_block: target.0,
                    evidence: branch_evidence.clone(),
                })
                .collect();
            return Some(SwitchStructure {
                selector: branch_target,
                cases: Arc::from(cases),
                default_block: table.default.0,
                evidence: branch_evidence,
                guard_block: None,
            });
        }

        let (definitions, guards_by_target, predecessor_counts) =
            self.ensure_indexes(method, &blocks);
        let Some(guard) = Self::find_guard(&guards_by_target, block.id, &predecessor_counts) else {
            self.set_last_reject_reason(Some(Arc::from("间接分支没有唯一的上界守卫前驱")));
            return None;
        };

        let Some((selector, bound, default_block)) =
            Self::try_match_guard(&guard, block.id, &blocks)
        else {
            self.set_last_reject_reason(Some(Arc::from(
                "上界守卫不是 cmp/b.hi 或已折叠的 idx > N",
            )));
            return None;
        };

        if bound != table.cases.len() as i64 {
            self.set_last_reject_reason(Some(Arc::from(format!(
                "守卫上界 {bound} 与表长 {} 不一致",
                table.cases.len()
            ))));
            return None;
        }

        if !blocks.contains_key(&default_block) {
            self.set_last_reject_reason(Some(Arc::from(format!(
                "default 块 B{default_block} 不存在"
            ))));
            return None;
        }

        let evidence = branch_evidence.union(&guard.1.evidence);
        let (match_selector, rebased) =
            Self::rebase_selector(selector, &table, definitions.as_deref());
        let match_type = match &match_selector.ty {
            TypeConstraint::Integer { width: 64, .. } => match_selector.ty.clone(),
            _ => TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
        };
        let bias = table.cases.iter().map(|(case, _)| *case).min().unwrap_or(0);
        let mut cases: Vec<SwitchCaseStructure> = Vec::with_capacity(table.cases.len());
        for (value, target) in table.cases.iter() {
            let case_val = if rebased { *value } else { value - bias };
            let in_i32_range = case_val >= i64::from(i32::MIN) && case_val <= i64::from(i32::MAX);
            let (const_value, const_ty) = if in_i32_range {
                (
                    ConstValue::I32(case_val as i32),
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                )
            } else if matches!(
                &match_type,
                TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Unsigned,
                    ..
                }
            ) {
                (ConstValue::U64(case_val as u64), match_type.clone())
            } else {
                (ConstValue::I64(case_val), match_type.clone())
            };
            cases.push(SwitchCaseStructure {
                matched: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: const_value,
                        written_to_register: false,
                    },
                    ty: const_ty,
                    evidence: evidence.clone(),
                }),
                target_block: target.0,
                evidence: evidence.clone(),
            });
        }

        Some(SwitchStructure {
            selector: match_selector,
            cases: Arc::from(cases),
            default_block,
            evidence,
            guard_block: Some(guard.0.id),
        })
    }

    /// case 标签：照样板常量（比较里的那一颗）的类型写这个值，字符 / 枚举选择子的标签才写得成字面量 / 成员名。
    fn sparse_match(
        label: &SemanticExpression,
        value: i64,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let peeled = IntegerWidthMasks::peel_widening(&Arc::new(label.clone()));
        if let SemanticExpressionKind::Constant {
            value: sample,
            written_to_register,
        } = &peeled.kind
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: Self::retyped_value(sample, value),
                    written_to_register: *written_to_register,
                },
                ty: peeled.ty.clone(),
                evidence: evidence.clone(),
            });
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(value),
                written_to_register: false,
            },
            ty: label.ty.clone(),
            evidence: evidence.clone(),
        })
    }

    fn retyped_value(sample: &ConstValue, value: i64) -> ConstValue {
        match sample {
            ConstValue::I32(_) => ConstValue::I32(value as i32),
            ConstValue::U32(_) => ConstValue::U32(value as u32),
            ConstValue::I16(_) => ConstValue::I16(value as i16),
            ConstValue::U16(_) => ConstValue::U16(value as u16),
            ConstValue::U8(_) => ConstValue::U8(value as u8),
            ConstValue::I8(_) => ConstValue::I8(value as i8),
            ConstValue::Char(_) => {
                ConstValue::Char(char::from_u32(u32::from(value as u16)).unwrap_or('\0'))
            }
            ConstValue::U64(_) => ConstValue::U64(value as u64),
            _ => ConstValue::I64(value),
        }
    }

    fn find_table(&self, branch: &SemanticStatement) -> Option<ResolvedJumpTable> {
        Self::table_of(&self.registry, branch)
    }

    /// 语义层间接分支证据里的指令地址对应的那张表；对不上或对上两张时为 null。
    pub fn table_of(
        registry: &JumpTableRegistry,
        branch: &SemanticStatement,
    ) -> Option<ResolvedJumpTable> {
        let mut found: Option<ResolvedJumpTable> = None;
        for item in branch.evidence.items() {
            let Some(address) = item.address_start else {
                continue;
            };
            let Some(table) = registry.try_get(address) else {
                continue;
            };
            if found
                .as_ref()
                .is_some_and(|existing| existing.branch_address != table.branch_address)
            {
                return None;
            }
            found = Some(table);
        }
        found
    }

    fn ensure_indexes(
        &self,
        method: &SemanticMethod,
        blocks: &IndexMap<i32, &SemanticBlock>,
    ) -> (
        Option<Arc<Definitions>>,
        Arc<GuardsByTarget>,
        Arc<IndexMap<i32, i32>>,
    ) {
        // NOTE(port): C# 以 `ReferenceEquals(_cachedMethod, method)` 缓存索引，缓存持有对象引用所以地址不会复用；
        // Rust 值语义下 `method` 的地址在方法之间会被复用（前一个方法释放后下一个落在同一地址），按地址缓存会把
        // 上一个方法的守卫表当成这个方法的，switch 被拒。这里每次现算（O(方法大小)，只在有间接分支的块上调用）。
        let definitions = Arc::new(SemanticDefinitions::collect(method));
        let mut guards_by_target: GuardsByTarget = IndexMap::new();
        let mut predecessor_counts: IndexMap<i32, i32> = IndexMap::new();
        for block in method.blocks.iter() {
            for successor in SemanticReachability::statement_successors(block) {
                let resolved = Self::resolve_through(successor, blocks);
                *predecessor_counts.entry(resolved).or_insert(0) += 1;
                if resolved != successor {
                    *predecessor_counts.entry(successor).or_insert(0) += 1;
                }
            }
            let Some(conditional) = StructuredStatementFactory::terminator(block) else {
                continue;
            };
            let (true_block, false_block) = match &conditional.kind {
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => (*true_block, *false_block),
                _ => continue,
            };
            let mut targets: Vec<i32> = Vec::new();
            for target in [
                Self::resolve_through(true_block, blocks),
                Self::resolve_through(false_block, blocks),
            ] {
                if !targets.contains(&target) {
                    targets.push(target);
                }
            }
            for target in targets {
                guards_by_target
                    .entry(target)
                    .or_default()
                    .push((block.clone(), conditional.clone()));
            }
        }

        let guards_by_target = Arc::new(guards_by_target);
        let predecessor_counts = Arc::new(predecessor_counts);
        (Some(definitions), guards_by_target, predecessor_counts)
    }

    /// 唯一指向 `block_id` 的条件守卫；不唯一就不认。
    fn find_guard(
        guards_by_target: &GuardsByTarget,
        block_id: i32,
        predecessor_counts: &IndexMap<i32, i32>,
    ) -> Option<GuardInfo> {
        let guards = guards_by_target.get(&block_id)?;
        if guards.len() != 1 {
            return None;
        }

        // br 块不能有第二个语句前驱：selector 的值必须由这条守卫决定。
        if predecessor_counts.get(&block_id).copied().unwrap_or(0) == 1 {
            Some(guards[0].clone())
        } else {
            None
        }
    }

    /// 匹配上界守卫的四种极性。返回索引表达式、上界（等于 case 数）与 default 块。
    fn try_match_guard(
        guard: &GuardInfo,
        branch_block: i32,
        blocks: &IndexMap<i32, &SemanticBlock>,
    ) -> Option<(Arc<SemanticExpression>, i64, i32)> {
        let (selector, operator, threshold, is_explicit_signed_arm_condition) =
            Self::try_bound_relation(&guard.0, &guard.1)?;
        let (true_block, false_block, true_bound_target, false_bound_target) = match &guard.1.kind {
            SemanticStatementKind::ConditionalBranch {
                condition: _,
                true_block,
                false_block,
            } => (
                *true_block,
                *false_block,
                Self::resolve_through(*true_block, blocks),
                Self::resolve_through(*false_block, blocks),
            ),
            _ => return None,
        };
        let true_is_table = true_bound_target == branch_block || true_block == branch_block;
        let false_is_table = false_bound_target == branch_block || false_block == branch_block;
        if true_is_table == false_is_table {
            return None;
        }

        // 明确的有符号 ARM64 条件码（gt/le/lt/ge/mi/pl）不覆盖负数越界，不可当作无符号稠密跳转表守卫；
        // 已折叠的 Binary 比较要求阈值非负。
        if is_explicit_signed_arm_condition {
            return None;
        }

        // cmp idx, #count-1 的四种折叠极性；表侧走「不越界」，另一侧是 default。
        let (bound, default_block) = match (operator.as_ref(), false_is_table) {
            (">" | "hi", true) if threshold >= 0 => (threshold + 1, true_bound_target),
            ("<=" | "ls", false) if threshold >= 0 => (threshold + 1, false_bound_target),
            ("<" | "lo" | "cc", false) if threshold > 0 => (threshold, false_bound_target),
            (">=" | "hs" | "cs", true) if threshold > 0 => (threshold, true_bound_target),
            _ => return None,
        };
        if default_block < 0 {
            return None;
        }
        Some((selector, bound, default_block))
    }

    /// 从已折叠的关系运算，或尚未折叠的 `arm64.condition.*` + 同块 `cmp`，
    /// 取出比较符、选择子和立即数上界。
    fn try_bound_relation(
        guard_block: &SemanticBlock,
        guard_branch: &SemanticStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<str>, i64, bool)> {
        let condition = match &guard_branch.kind {
            SemanticStatementKind::ConditionalBranch { condition, .. } => condition,
            _ => return None,
        };
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
            && let Some(binary_bound) = Self::read_constant(right)
        {
            return Some((left.clone(), operator.clone(), binary_bound, false));
        }

        let (name, flags) = match &condition.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if arguments.len() == 1 && name.starts_with("arm64.condition.") => {
                (name.clone(), Arc::new(arguments[0].clone()))
            }
            _ => return None,
        };
        let (operator, is_signed) =
            Self::try_condition_operator(&name["arm64.condition.".len()..])?;
        let (left, right) = Self::try_compare_operands(&flags, guard_block)?;
        let flag_bound = Self::read_constant(&right)?;
        Some((left, Arc::from(operator), flag_bound, is_signed))
    }

    fn try_condition_operator(condition: &str) -> Option<(&'static str, bool)> {
        let is_signed = matches!(condition, "lt" | "mi" | "le" | "gt" | "ge" | "pl");
        let operator = match condition {
            "eq" => "==",
            "ne" => "!=",
            "lt" | "mi" => "<",
            "le" => "<=",
            "gt" => ">",
            "ge" | "pl" => ">=",
            "lo" | "cc" => "<",
            "ls" => "<=",
            "hi" => ">",
            "hs" | "cs" => ">=",
            _ => "",
        };
        if operator.is_empty() {
            None
        } else {
            Some((operator, is_signed))
        }
    }

    /// 条件码读的可能是嵌套的 `compare(idx, N)`，或同块里刚写入的 NZCV 局部。
    fn try_compare_operands(
        flags: &Arc<SemanticExpression>,
        guard_block: &SemanticBlock,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        if let Some(pair) = Self::try_compare_operands_direct(flags) {
            return Some(pair);
        }

        let local_id = match &flags.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };

        for statement in guard_block.statements.iter().rev() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && *id == local_id
                && let Some(pair) = Self::try_compare_operands_direct(value)
            {
                return Some(pair);
            }
        }
        None
    }

    fn try_compare_operands_direct(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "compare"
                    | "compare.f"
                    | "arm64.cmp"
                    | "arm64.fcmp"
                    | "arm64.nzcv.compare"
                    | "arm64.nzcv.subtract"
            ) =>
            {
                Some((left.clone(), right.clone()))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "compare"
                    | "compare.f"
                    | "ssa.floatcompare"
                    | "arm64.cmp"
                    | "arm64.fcmp"
                    | "arm64.nzcv.compare"
                    | "arm64.nzcv.subtract"
            ) && arguments.len() == 2 =>
            {
                Some((
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ))
            }
            _ => None,
        }
    }

    /// 表带非零起点（`switch (v)` 的 case 从 lo 开始）时，索引是 `v - lo`。
    /// 左式剥开正好是这次减法就把 selector 升回 `v`，case 用原值；否则保持索引。
    fn rebase_selector(
        selector: Arc<SemanticExpression>,
        table: &ResolvedJumpTable,
        definitions: Option<&Definitions>,
    ) -> (Arc<SemanticExpression>, bool) {
        let bias = table.cases.iter().map(|(case, _)| *case).min().unwrap_or(0);
        if bias == 0 {
            return (selector, true);
        }

        let mut current = Self::peel_integer_cast(selector.clone());
        let defined_expr = match &current.kind {
            SemanticExpressionKind::Local { id, .. } => {
                definitions.and_then(|definitions| definitions.get(id).cloned())
            }
            _ => None,
        };
        if let Some(defined) = defined_expr {
            current = Self::peel_integer_cast(defined);
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "-" | "sub")
            && Self::read_constant(right) == Some(bias)
        {
            return (left.clone(), true);
        }

        if bias < 0
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
            && matches!(operator.as_ref(), "+" | "add")
            && Self::read_constant(right) == Some(bias.wrapping_neg())
        {
            return (left.clone(), true);
        }

        (selector, false)
    }

    fn peel_integer_cast(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression;
        loop {
            let next = match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast"
                            | "zero_extend"
                            | "sign_extend"
                            | "truncate"
                            | "copy"
                            | "int_convert"
                            | "uint_convert"
                    ) && matches!(current.ty, TypeConstraint::Integer { .. }) =>
                {
                    Some(operand.clone())
                }
                _ => None,
            };
            match next {
                Some(operand) => current = operand,
                None => break,
            }
        }
        current
    }

    /// 沿只含一条 `goto` 的空块解析到最终目标。
    fn resolve_through(block_id: i32, blocks: &IndexMap<i32, &SemanticBlock>) -> i32 {
        let mut current = block_id;
        let mut visited: HashSet<i32> = HashSet::new();
        while visited.insert(current)
            && let Some(block) = blocks.get(&current)
            && block.statements.len() == 1
        {
            match &block.statements[0].kind {
                SemanticStatementKind::Branch { target_block } => {
                    current = *target_block;
                }
                _ => break,
            }
        }
        current
    }

    fn read_constant(expression: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::I64(number) => Some(*number),
            ConstValue::I32(number) => Some(i64::from(*number)),
            ConstValue::U64(number) if *number <= i64::MAX as u64 => Some(*number as i64),
            ConstValue::U32(number) => Some(i64::from(*number)),
            ConstValue::I16(number) => Some(i64::from(*number)),
            ConstValue::U8(number) => Some(i64::from(*number)),
            ConstValue::I8(number) => Some(i64::from(*number)),
            _ => None,
        }
    }
}

impl ISwitchStructureProvider for JumpTableSwitchProvider {
    fn get_switch(
        &self,
        method: &SemanticMethod,
        block: &SemanticBlock,
    ) -> Option<SwitchStructure> {
        self.get_switch_inner(method, block)
    }

    fn last_reject_reason(&self) -> Option<Arc<str>> {
        JumpTableSwitchProvider::last_reject_reason(self)
    }

    fn registry(&self) -> Option<JumpTableRegistry> {
        Some(self.registry_clone())
    }
}
