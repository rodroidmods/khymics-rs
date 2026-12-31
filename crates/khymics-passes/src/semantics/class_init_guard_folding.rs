//! Port of `Khymics.Decompiler/Semantics/ClassInitGuardFolding.cs`.
//!
//! 折掉类初始化守卫：条件是「读某个指针加常量偏移处的值，测最低位」；未初始化那侧只有一次目标没解出来的调用；
//! 另一侧只有拷贝；两侧汇到同一处。判据全是结构性的，不写死任何偏移。
//!
//! NOTE(port): `SemanticDump.Expression` 未移植，诊断文本（`DescribeSubject`/`Describe`）
//! 以 `Debug` 转储代替；`RuntimeIntrinsic.Operation` 在 Rust IR 中未保留，
//! `is_another_protocol` 按 intrinsic 种类近似（见函数内注）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::origins::origin_types::RuntimeKind;

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

#[derive(Clone, Debug)]
pub struct ClassInitGuardFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl ClassInitGuardFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;
type BlockMap = IndexMap<i32, SemanticBlock>;

/// 未就绪侧以 `return` 结束、没有汇合块时的哨兵。不能用负数块号当「没找到」，
/// 否则方法末尾的 `if (!ready) Init(klass); return;` 永远折不掉。
const TERMINAL_JOIN: i32 = i32::MIN;

/// 未就绪侧在 `Class::Init` / `new T()` 之后还跟着用户语句。折向已就绪侧。
const INIT_THEN_BODY: i32 = i32::MAX;

const MAXIMUM_ROUNDS: i32 = 32;

pub struct ClassInitGuardFolding;

impl ClassInitGuardFolding {
    /// 完全共享的泛型代码每取一个 RGCTX 槽就确认一次所属类初始化过：折到不动为止（封顶 32 轮）。
    pub fn apply(method: SemanticMethod) -> ClassInitGuardFoldingResult {
        if !Self::has_bit_guard_candidate(&method) {
            return ClassInitGuardFoldingResult::new(method, 0);
        }
        let mut folded = 0i32;
        let mut current = method;
        for _round in 0..MAXIMUM_ROUNDS {
            let once = Self::apply_once(&current);
            if once.folded == 0 {
                break;
            }
            folded += once.folded;
            current = once.method;
        }
        ClassInitGuardFoldingResult::new(current, folded)
    }

    /// 便宜的前置筛：没有「条件分支测某一位是否为 0」的块时，`try_read_bit_guard` 对每块都返回
    /// None，整趟不会折任何东西。省掉每方法一次的块表克隆、前驱表与定义表收集。
    fn has_bit_guard_candidate(method: &SemanticMethod) -> bool {
        method.blocks.iter().any(|block| {
            let Some(last) = block.statements.last() else {
                return false;
            };
            let SemanticStatementKind::ConditionalBranch { condition, .. } = &last.kind else {
                return false;
            };
            let SemanticExpressionKind::Binary {
                operator, right, ..
            } = &condition.kind
            else {
                return false;
            };
            matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne")
                && Self::try_read_constant(right) == Some(0)
        })
    }

    fn apply_once(method: &SemanticMethod) -> ClassInitGuardFoldingResult {
        let blocks: BlockMap = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let predecessors = Self::predecessors(method);
        let mut definitions = SemanticDefinitions::collect(method);
        let from = Self::predecessor_lists(method);
        Self::bind_copied_data_pages(method, &mut definitions);

        let mut folded = 0i32;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut finished_flags: Vec<(i64, i64)> = Vec::new();

        for block in &method.blocks {
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            let (true_block, false_block) = (*true_block, *false_block);
            let Some((guarded, ready, subject, klass_hint)) = Self::try_read_bit_guard(
                condition,
                true_block,
                false_block,
                &definitions,
                block,
                &blocks,
                &from,
                block.id,
            ) else {
                continue;
            };

            let (page_base, flag_offset) = Self::try_constant_page_slot(condition, &definitions);
            let guard_block_initializes =
                Self::guard_block_already_initialized(block, &definitions, subject);
            let rereads = Self::subject_rereads(block, &definitions, subject);
            let (mut initializes, mut join) = Self::is_initializer_call_entry(
                &blocks,
                &predecessors,
                &definitions,
                guarded,
                subject,
                klass_hint.as_deref(),
                page_base.as_ref(),
                rereads.as_ref(),
            );
            if !initializes
                && guard_block_initializes
                && Self::is_trivial_side(&blocks, &predecessors, guarded, ready)
            {
                // 初始化调用已经**提到守卫块里**：守卫测的那一位就是那次调用的结果，
                // 未就绪侧只剩一句拷贝 + goto。
                initializes = true;
                join = ready;
            }
            if !initializes
                && let Some(flag_page) = &page_base
                && let Some(cctor_join) = Self::is_cctor_flag_store_only(
                    &blocks,
                    &predecessors,
                    &definitions,
                    guarded,
                    flag_page,
                    flag_offset,
                )
            {
                initializes = true;
                join = cctor_join;
            }

            // 数据页上的 cctor 标志：初始化调用先被收掉，冷路径只剩它冲掉的 caller-saved 寄存器。
            if !initializes
                && page_base.is_some()
                && let Some(clobbered_join) =
                    Self::is_clobbered_flag_side(&blocks, &predecessors, guarded)
            {
                initializes = true;
                join = clobbered_join;
            }

            // 类初始化调用已被先前的趟消除、只剩空分支或两侧是完全相同的纯局部拷贝并汇到同一块：无任何副作用。
            if !initializes && klass_hint.as_ref().is_some_and(|hint| !hint.is_empty()) {
                if Self::is_empty_goto(&blocks, guarded)
                    .is_some_and(|empty_join| empty_join == ready)
                    || Self::are_identical_copy_only_sides(&blocks, guarded, ready).is_some()
                {
                    initializes = true;
                    join = Self::are_identical_copy_only_sides(&blocks, guarded, ready)
                        .or_else(|| Self::is_empty_goto(&blocks, guarded))
                        .unwrap_or(ready);
                }
            }
            if initializes && subject == 0 && join != TERMINAL_JOIN {
                let mut seen: HashSet<i32> = HashSet::new();
                seen.insert(guarded);
                while join != ready && join != TERMINAL_JOIN && seen.insert(join) {
                    if let Some(next) = Self::is_initializer_call_join(
                        &blocks,
                        &predecessors,
                        &definitions,
                        join,
                        subject,
                        klass_hint.as_deref(),
                        page_base.as_ref(),
                        rereads.as_ref(),
                    ) {
                        join = next;
                        continue;
                    }
                    if let Some(skip) = Self::is_empty_goto(&blocks, join) {
                        join = skip;
                        continue;
                    }
                    break;
                }
            }
            // 常见写法是 `if (!klass->cctor_finished) Class::Init(klass);` 然后直落：
            // 未就绪那侧跳进已就绪块，已就绪块本身就是汇合点，里面是随后的真代码。
            let joined = initializes
                && (join == ready
                    || Self::has_user_body(&blocks, ready)
                    || join == INIT_THEN_BODY && Self::has_user_body(&blocks, ready)
                    || join == TERMINAL_JOIN && Self::is_terminal_ready(&blocks, ready)
                    || join != TERMINAL_JOIN
                        && join != INIT_THEN_BODY
                        && Self::is_copy_only(&blocks, &predecessors, ready, join)
                    || join != TERMINAL_JOIN
                        && join != INIT_THEN_BODY
                        && Self::same_convergence(&blocks, join, ready));
            if !joined {
                // 形状对上却没折，如实记下来。
                method.diagnostics.info(
                    "SEM_CLASS_INIT_KEPT",
                    format!(
                        "B{} 测的是 v{} 某个偏移上的位，但 B{}（未就绪）或 B{}（已就绪）不像类初始化守卫：{}",
                        block.id,
                        subject,
                        guarded,
                        ready,
                        if initializes {
                            if join == TERMINAL_JOIN {
                                "未就绪那侧以 return 结束，已就绪侧不是同样的返回；".to_string()
                            } else {
                                format!(
                                    "两侧不汇到一处（未就绪汇到 B{}，已就绪汇到 B{}）；",
                                    SemanticReachability::converge(&blocks, join),
                                    Self::ready_side(&blocks, ready)
                                )
                            }
                        } else {
                            "未就绪那侧不是「只调一次初始化」；".to_string()
                        }
                    ),
                    None,
                );
                continue;
            }

            folded += 1;
            if let Some(page) = &page_base
                && let Some(page_value) = SemanticConstants::try_int64(page)
                && Self::is_mapped_data_page(page_value)
            {
                finished_flags.push((page_value, flag_offset));
            }

            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            statements.push(khymics_core::ir::SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: ready,
                },
                evidence: last.evidence.clone(),
            });
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ),
            );
        }

        let mut rewritten_method = if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        };
        if !finished_flags.is_empty() {
            rewritten_method = Self::drop_cctor_finished_stores(
                &rewritten_method,
                &finished_flags,
                &definitions,
                &mut folded,
            );
        }

        if folded == 0 {
            ClassInitGuardFoldingResult::new(method.clone(), 0)
        } else {
            ClassInitGuardFoldingResult::new(rewritten_method, folded)
        }
    }

    /// 条件是不是「读 `subject` 加常量偏移处的值，测最低位」。返回位为 0
    /// （还没初始化）走的块、位为 1（已就绪）走的块，以及被测的那个指针。
    fn try_read_bit_guard(
        condition: &Arc<SemanticExpression>,
        true_block: i32,
        false_block: i32,
        definitions: &Definitions,
        block: &SemanticBlock,
        blocks: &BlockMap,
        from: &IndexMap<i32, Vec<i32>>,
        current_block: i32,
    ) -> Option<(i32, i32, i32, Option<String>)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne")
            || Self::try_read_constant(right) != Some(0)
        {
            return None;
        }

        let mut loaded = Self::read(left, definitions);
        let subject = match Self::try_bit_load(&loaded, definitions) {
            Some(subject) => subject,
            None => {
                // 取位写成 `(x & 1) != 0` 时 Left 是二元运算。必须拿剥开后的局部去本块里找赋值。
                let probe = if matches!(loaded.kind, SemanticExpressionKind::Local { .. }) {
                    loaded.clone()
                } else {
                    left.clone()
                };
                loaded = Self::same_block_load(block, &probe, definitions)
                    .or_else(|| {
                        if let SemanticExpressionKind::Local { id, .. } = &probe.kind {
                            Self::reaching_assignment(blocks, from, current_block, *id)
                                .map(|reached| Self::read(&reached, definitions))
                        } else {
                            None
                        }
                    })
                    .unwrap_or_else(|| loaded.clone());
                Self::try_bit_load(&loaded, definitions)?
            }
        };

        let klass_hint = Self::type_name_from(&loaded, definitions);
        let ready_is_true = matches!(operator.as_ref(), "!=" | "ne");
        let ready = if ready_is_true {
            true_block
        } else {
            false_block
        };
        let guarded = if ready_is_true {
            false_block
        } else {
            true_block
        };
        if guarded == ready {
            return None;
        }
        Some((guarded, ready, subject, klass_hint))
    }

    fn try_bit_load(expression: &SemanticExpression, definitions: &Definitions) -> Option<i32> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.starts_with("load.")
            && let Some(subject) = Self::try_subject(arguments, definitions)
        {
            if arguments.is_empty() || !Self::points_into_managed_data(&arguments[0]) {
                return Some(subject);
            }
            return None;
        }

        // TypeInfo / MethodInfo 被误收成 `array.get(typeof(T), 24)`：下标其实是运行时域，不是用户数组。
        if let SemanticExpressionKind::ArrayElement { array, .. } = &expression.kind
            && let Some(subject) = Self::try_subject(&[array.as_ref().clone()], definitions)
            && !Self::points_into_managed_data(array)
        {
            return Some(subject);
        }
        None
    }

    /// 这个地址指进的是托管数据：对象的字段、数组的元素、静态字段块、一颗值类型的值。
    fn points_into_managed_data(address: &SemanticExpression) -> bool {
        if let Some(container) = OriginScope::container_of(address)
            && container.is_known()
        {
            if matches!(
                container.runtime,
                Some(RuntimeKind::StaticStorage | RuntimeKind::ValuePointer)
            ) {
                return true;
            }
            if container.runtime.is_none()
                && matches!(
                    &container.ty,
                    Some(TypeConstraint::ManagedReference { ty: Some(ty), .. }) if !ty.name.is_empty()
                )
            {
                return true;
            }
            return matches!(container.ty, Some(TypeConstraint::ManagedValue { .. }));
        }

        match &address.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                Self::points_into_managed_data(left) || Self::points_into_managed_data(right)
            }
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. } => matches!(
                &address.ty,
                TypeConstraint::ManagedReference { ty: Some(ty), .. } if !ty.name.is_empty()
            ),
            _ => false,
        }
    }

    fn same_block_load(
        block: &SemanticBlock,
        compared: &SemanticExpression,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Local { id: local_id, .. } = &compared.kind else {
            return None;
        };
        if block.statements.len() < 2 {
            return None;
        }
        for index in (0..block.statements.len() - 1).rev() {
            if let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && id == local_id
            {
                return Some(Self::read(value, definitions));
            }
        }
        None
    }

    /// 只含一条 `goto` 的边块，InitRgctx 拆块之后常拿它串起来。
    fn is_empty_goto(blocks: &BlockMap, id: i32) -> Option<i32> {
        let block = blocks.get(&id)?;
        if block.statements.len() != 1 {
            return None;
        }
        if let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind
            && *target_block >= 0
        {
            return Some(*target_block);
        }
        None
    }

    /// 守卫两侧都是纯局部/常量拷贝且语句逐条完全相同、并跳往同一个汇合块：不论条件真假，可观察行为完全等价。
    fn are_identical_copy_only_sides(
        blocks: &BlockMap,
        left_id: i32,
        right_id: i32,
    ) -> Option<i32> {
        if left_id == right_id {
            return None;
        }
        let left = blocks.get(&left_id)?;
        let right = blocks.get(&right_id)?;
        if left.statements.len() != right.statements.len() || left.statements.is_empty() {
            return None;
        }
        let (
            SemanticStatementKind::Branch {
                target_block: left_jump,
            },
            SemanticStatementKind::Branch {
                target_block: right_jump,
            },
        ) = (
            &left.statements.last().unwrap().kind,
            &right.statements.last().unwrap().kind,
        )
        else {
            return None;
        };
        if left_jump != right_jump {
            return None;
        }
        for index in 0..left.statements.len() - 1 {
            let (
                SemanticStatementKind::Assign {
                    target: left_target,
                    value: left_value,
                },
                SemanticStatementKind::Assign {
                    target: right_target,
                    value: right_value,
                },
            ) = (&left.statements[index].kind, &right.statements[index].kind)
            else {
                return None;
            };
            let (
                SemanticExpressionKind::Local { id: left_local, .. },
                SemanticExpressionKind::Local {
                    id: right_local, ..
                },
            ) = (&left_target.kind, &right_target.kind)
            else {
                return None;
            };
            if left_local != right_local {
                return None;
            }
            let copy_ok = |value: &Arc<SemanticExpression>| {
                matches!(
                    value.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::Constant { .. }
                )
            };
            if !copy_ok(left_value) || !copy_ok(right_value) {
                return None;
            }
            if !SemanticDefinitions::structurally_equal(left_value, right_value) {
                return None;
            }
        }
        Some(*left_jump)
    }

    /// 已就绪侧也有用户语句，不是 φ 拷贝 / 空 goto。
    fn has_user_body(blocks: &BlockMap, ready: i32) -> bool {
        let Some(block) = blocks.get(&ready) else {
            return false;
        };
        if block.statements.is_empty() {
            return false;
        }
        if Self::is_empty_goto(blocks, ready).is_some() {
            return false;
        }
        if matches!(
            block.statements.last().unwrap().kind,
            SemanticStatementKind::Return { .. }
        ) && block.statements.len() == 1
        {
            return false;
        }
        !matches!(
            block.statements.last().unwrap().kind,
            SemanticStatementKind::Branch { .. }
        ) || !block.statements[..block.statements.len() - 1]
            .iter()
            .all(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                    if matches!(value.kind, SemanticExpressionKind::Local { .. }))
            })
    }

    /// 已就绪侧同样落到 `return`（可经空 goto）。方法末尾的类初始化没有汇合块。
    fn is_terminal_ready(blocks: &BlockMap, id: i32) -> bool {
        let mut current = id;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) {
            match Self::is_empty_goto(blocks, current) {
                Some(next) => current = next,
                None => break,
            }
        }
        blocks.get(&current).is_some_and(|block| {
            !block.statements.is_empty()
                && matches!(
                    block.statements.last().unwrap().kind,
                    SemanticStatementKind::Return { .. }
                )
                && block.statements[..block.statements.len() - 1]
                    .iter()
                    .all(|statement| {
                        matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                            if matches!(value.kind, SemanticExpressionKind::Local { .. }))
                    })
        })
    }

    /// 访存地址里唯一的那个局部就是被测的指针，其余部分必须都是常量。
    fn try_subject(arguments: &[SemanticExpression], definitions: &Definitions) -> Option<i32> {
        let mut found = false;
        let mut subject = 0i32;
        for argument in arguments {
            let arc = Arc::new(argument.clone());
            for local in Self::roots(&arc, definitions, &mut HashSet::new()) {
                if local < 0 {
                    return None;
                }
                if found && local != subject {
                    return None;
                }
                subject = local;
                found = true;
            }
        }
        // 没有局部根：基址是未绑定的 MethodInfo* / 常量（如 InitRgctxFromCodegen）。
        if found || !arguments.is_empty() {
            Some(subject)
        } else {
            None
        }
    }

    /// 剥掉取位那一层，落到真正那次读上。取位写成 `load(p + 偏移) & 1`，整字节比零就直接是 `load(p + 偏移)`，两种都认。
    fn read(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let value = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
            && operator.as_ref() == "&"
            && Self::try_read_constant(right) == Some(1)
        {
            return SemanticDefinitions::deref(left, definitions);
        }
        value
    }

    /// 地址表达式落到的那个根局部。认不出的形状给两个互不相等的哨兵，让判据落空。
    fn roots(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        visited: &mut HashSet<i32>,
    ) -> Vec<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(definition) = definitions.get(id)
                    && visited.insert(*id)
                    && (matches!(definition.kind, SemanticExpressionKind::Local { .. })
                        || matches!(&definition.kind, SemanticExpressionKind::Binary { operator, .. }
                            if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")))
                {
                    return Self::roots(definition, definitions, visited);
                }
                vec![*id]
            }
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Unknown { .. } => {
                Vec::new()
            }
            // TypeInfo / MethodInfo 槽是常量地址，不是 klass 局部。
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.")
                    || name.starts_with("runtime.methodinfo")
                    || name.starts_with("got.")
                    || name.starts_with("typeof:") =>
            {
                Vec::new()
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.") && !arguments.is_empty() => {
                Self::roots(&Arc::new(arguments[0].clone()), definitions, visited)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                let mut result = Self::roots(left, definitions, visited);
                result.extend(Self::roots(right, definitions, visited));
                result
            }
            SemanticExpressionKind::ArrayElement { array, .. } => {
                Self::roots(array, definitions, visited)
            }
            _ => vec![-1, -2],
        }
    }

    // ---- IsInitializerCall 家族 ----

    fn is_initializer_call_entry(
        blocks: &BlockMap,
        predecessors: &HashMap<i32, i32>,
        definitions: &Definitions,
        id: i32,
        subject: i32,
        klass_hint: Option<&str>,
        page_base: Option<&Arc<SemanticExpression>>,
        rereads: Option<&HashSet<i32>>,
    ) -> (bool, i32) {
        let mut visiting: HashSet<i32> = HashSet::new();
        Self::is_initializer_call(
            blocks,
            predecessors,
            definitions,
            id,
            subject,
            &mut visiting,
            klass_hint,
            page_base,
            rereads,
        )
        .map_or((false, -1), |join| (true, join))
    }

    fn is_initializer_call_join(
        blocks: &BlockMap,
        predecessors: &HashMap<i32, i32>,
        definitions: &Definitions,
        id: i32,
        subject: i32,
        klass_hint: Option<&str>,
        page_base: Option<&Arc<SemanticExpression>>,
        rereads: Option<&HashSet<i32>>,
    ) -> Option<i32> {
        let mut visiting: HashSet<i32> = HashSet::new();
        Self::is_initializer_call(
            blocks,
            predecessors,
            definitions,
            id,
            subject,
            &mut visiting,
            klass_hint,
            page_base,
            rereads,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn is_initializer_call(
        blocks: &BlockMap,
        predecessors: &HashMap<i32, i32>,
        definitions: &Definitions,
        id: i32,
        subject: i32,
        visiting: &mut HashSet<i32>,
        klass_hint: Option<&str>,
        page_base: Option<&Arc<SemanticExpression>>,
        rereads: Option<&HashSet<i32>>,
    ) -> Option<i32> {
        // Class::Init 本身会抛，这块常带着 LSDA 异常边。异常边不是源码控制流，不能因此把守卫整段留下。
        if !visiting.insert(id) || predecessors.get(&id).copied().unwrap_or(0) != 1 {
            return None;
        }
        let block = blocks.get(&id)?;

        let mut calls = 0i32;
        let mut nested = false;
        let mut join: i32 = -1;
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Assign { value, .. }
                    if Self::is_initializer_of(
                        value,
                        definitions,
                        subject,
                        klass_hint,
                        rereads,
                    ) =>
                {
                    calls += 1;
                }
                SemanticStatementKind::Expression { value }
                    if Self::is_initializer_of(
                        value,
                        definitions,
                        subject,
                        klass_hint,
                        rereads,
                    ) =>
                {
                    calls += 1;
                }
                // 常量数据页上的 cctor_finished：未就绪侧经常只剩一次 load.unknown(page, otherOff)。
                SemanticStatementKind::Expression { value }
                    if page_base.is_some_and(|page| {
                        Self::is_load_from_constant_page(value, page, definitions)
                    }) =>
                {
                    calls += 1;
                }
                // 拷贝是 SSA 记账，随它去。
                SemanticStatementKind::Assign { value, .. }
                    if matches!(value.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    // break
                }
                SemanticStatementKind::Assign { value, .. } if Self::is_read(value) => {}
                // 调用会破坏 caller-saved 寄存器，跨这次调用的 φ 拷贝因此是未定义的。
                SemanticStatementKind::Assign { value, .. }
                    if matches!(value.kind, SemanticExpressionKind::Unknown { .. }) => {}
                // 调用会破坏 v0..v7 的栈溅存是 ABI / 异常处理记账。
                SemanticStatementKind::StoreIntrinsic { .. } => {}
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(value.kind, SemanticExpressionKind::Constant { .. }) => {}
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } => {
                    let nested_info = Self::try_read_bit_guard(
                        condition,
                        *true_block,
                        *false_block,
                        definitions,
                        block,
                        blocks,
                        &IndexMap::new(),
                        block.id,
                    );
                    let Some((nested_guarded, nested_ready, nested_subject, nested_hint)) =
                        nested_info
                    else {
                        if calls >= 1 || nested {
                            return Some(INIT_THEN_BODY);
                        }
                        return None;
                    };
                    if !(subject == 0 || nested_subject == 0 || nested_subject == subject) {
                        if calls >= 1 || nested {
                            return Some(INIT_THEN_BODY);
                        }
                        return None;
                    }
                    let effective_subject = if nested_subject == 0 {
                        subject
                    } else {
                        nested_subject
                    };
                    let Some(nested_join) = Self::is_initializer_call(
                        blocks,
                        predecessors,
                        definitions,
                        nested_guarded,
                        effective_subject,
                        visiting,
                        nested_hint.as_deref().or(klass_hint),
                        page_base,
                        if nested_subject == 0 || nested_subject == subject {
                            rereads
                        } else {
                            None
                        },
                    ) else {
                        if calls >= 1 || nested {
                            return Some(INIT_THEN_BODY);
                        }
                        return None;
                    };
                    if nested_join == nested_ready
                        || nested_join == INIT_THEN_BODY
                        || Self::is_copy_only(blocks, predecessors, nested_ready, nested_join)
                    {
                        join = nested_ready;
                        nested = true;
                    } else if calls >= 1 || nested {
                        return Some(INIT_THEN_BODY);
                    } else {
                        return None;
                    }
                }
                SemanticStatementKind::Branch { target_block } => {
                    join = *target_block;
                }
                SemanticStatementKind::Return { value: Some(tail) } => {
                    if Self::is_initializer_of(tail, definitions, subject, klass_hint, rereads) {
                        calls += 1;
                    }
                    join = TERMINAL_JOIN;
                }
                SemanticStatementKind::Return { value: None } => {
                    join = TERMINAL_JOIN;
                }
                _ => {
                    // Class::Init 之后接着用户 if / 赋值：冷路径复制了用户代码。
                    if calls >= 1 || nested {
                        return Some(INIT_THEN_BODY);
                    }
                    return None;
                }
            }
        }

        if join == INIT_THEN_BODY {
            return if calls >= 1 || nested {
                Some(join)
            } else {
                None
            };
        }
        if join == TERMINAL_JOIN {
            return if subject == 0 {
                if calls >= 1 || nested {
                    Some(join)
                } else {
                    None
                }
            } else if calls == 1 && !nested {
                Some(join)
            } else {
                None
            };
        }
        if join < 0 {
            return None;
        }

        // 初始化调用切了块：下一块从元数据槽位重读类指针和标志位时仍是未就绪侧。
        for _hop in 0..4 {
            if !(calls >= 1 || nested)
                || join == id
                || predecessors.get(&join).copied().unwrap_or(0) != 1
            {
                break;
            }
            let Some(reload) = blocks.get(&join) else {
                break;
            };
            if reload.statements.len() < 2 {
                break;
            }
            let SemanticStatementKind::Branch {
                target_block: onward,
            } = &reload.statements.last().unwrap().kind
            else {
                break;
            };
            let onward = *onward;
            let all_rereads = reload.statements[..reload.statements.len() - 1]
                .iter()
                .all(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                        if matches!(value.kind, SemanticExpressionKind::Local { .. }) || Self::is_read(value))
                });
            if !all_rereads {
                break;
            }
            join = onward;
        }

        // clang 把同一个类的几处冷路径尾部合并成一块：共用块有多个前驱时只认这条路。
        if subject != 0
            && calls == 0
            && !nested
            && let Some(continuation) = Self::shared_initializer(blocks, block, join, subject)
        {
            return Some(continuation);
        }

        // 指针还在时维持「只调一次初始化」。
        if subject == 0 {
            if calls >= 1 || nested {
                Some(join)
            } else {
                None
            }
        } else if calls == 1 && !nested {
            Some(join)
        } else {
            None
        }
    }

    /// 一次没解出目标的调用，头一个实参正好是被测的那个指针。
    fn is_initializer_of(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        subject: i32,
        klass_hint: Option<&str>,
        rereads: Option<&HashSet<i32>>,
    ) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.starts_with("call.")
        {
            if Self::is_another_protocol(expression) {
                return false;
            }
            // codegen 是 `if (!klass->cctor_finished_or_no_cctor) ClassInit(klass)`，
            // 调用点的实参表经常是空的——ABI 没把同一个指针再记进 call.unknown。
            if arguments.is_empty() {
                return matches!(name.as_ref(), "call.unknown" | "call.indirect");
            }

            if subject == 0
                && arguments
                    .iter()
                    .any(|argument| Self::is_type_or_method_usage(argument, definitions))
            {
                return true;
            }

            if Self::is_type_or_method_usage(&arguments[0], definitions)
                && Self::subject_loaded_from(subject, &arguments[0], definitions)
            {
                return true;
            }

            let roots = Self::roots(
                &Arc::new(arguments[0].clone()),
                definitions,
                &mut HashSet::new(),
            );
            if roots.len() == 1
                && (roots[0] == subject || rereads.is_some_and(|r| r.contains(&roots[0])))
                && subject != 0
            {
                return true;
            }

            return subject == 0 && roots.is_empty();
        }

        if let SemanticExpressionKind::NewObject { object_type, .. } = &expression.kind {
            let type_name =
                Self::type_name_of(subject, definitions).or_else(|| klass_hint.map(str::to_string));
            if let Some(type_name) = type_name.filter(|n| !n.is_empty()) {
                return Self::type_name_matches(object_type, &type_name);
            }
        }
        false
    }

    /// 未就绪块跳进的共享块是尾部合并出来的初始化块：只有拷贝、一次初始化调用，再直跳到续块。
    fn shared_initializer(
        blocks: &BlockMap,
        cold: &SemanticBlock,
        shared: i32,
        subject: i32,
    ) -> Option<i32> {
        if shared == cold.id {
            return None;
        }
        let block = blocks.get(&shared)?;

        let mut holders: HashSet<i32> = HashSet::new();
        holders.insert(subject);
        for statement in cold.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                Self::track_holder(&mut holders, *id, value);
            }
        }

        let mut initialized = false;
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if !initialized && Self::is_holder_initializer(value, &holders) =>
                {
                    initialized = true;
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        holders.remove(id);
                    }
                }
                SemanticStatementKind::Expression { value }
                    if !initialized && Self::is_holder_initializer(value, &holders) =>
                {
                    initialized = true;
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(
                        value.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Unknown { .. }
                    ) =>
                {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        Self::track_holder(&mut holders, *id, value);
                    }
                }
                SemanticStatementKind::StoreIntrinsic { .. } => {}
                SemanticStatementKind::Branch { target_block } if initialized => {
                    return (*target_block != shared && *target_block != cold.id)
                        .then_some(*target_block);
                }
                _ => return None,
            }
        }
        None
    }

    /// 拷贝自持有者的局部也持有被测指针；被别的值改写就不再持有。
    fn track_holder(holders: &mut HashSet<i32>, target_id: i32, value: &SemanticExpression) {
        if let SemanticExpressionKind::Local { id, .. } = &value.kind
            && holders.contains(id)
        {
            holders.insert(target_id);
        } else {
            holders.remove(&target_id);
        }
    }

    fn is_holder_initializer(call: &SemanticExpression, holders: &HashSet<i32>) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &call.kind
        else {
            return false;
        };
        matches!(name.as_ref(), "call.unknown" | "call.indirect")
            && !Self::is_another_protocol(call)
            && (arguments.is_empty()
                || matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if holders.contains(id)))
    }

    /// 守卫块里与被测指针读同一个地址、两次读之间没有调用也没有写的其他局部：两次读出的是同一个指针。
    fn subject_rereads(
        block: &SemanticBlock,
        definitions: &Definitions,
        subject: i32,
    ) -> Option<HashSet<i32>> {
        if subject == 0 {
            return None;
        }
        let tested = definitions.get(&subject)?;
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &tested.kind else {
            return None;
        };
        if !name.starts_with("load.") {
            return None;
        }

        let statements = &block.statements;
        let mut at: Option<usize> = None;
        for (index, statement) in statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && *id == subject
            {
                at = Some(index);
                break;
            }
        }
        let at = at?;

        let mut found: Option<HashSet<i32>> = None;
        for (index, statement) in statements.iter().enumerate() {
            if index == at {
                continue;
            }
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: reread_id, .. } = &target.kind else {
                continue;
            };
            if *reread_id == subject {
                continue;
            }
            let Some(defined) = definitions.get(reread_id) else {
                continue;
            };
            if !SemanticDefinitions::structurally_equal(defined, tested) {
                continue;
            }

            let (from, to) = if index < at { (index, at) } else { (at, index) };
            let mut quiet = true;
            for between in from + 1..to {
                quiet = matches!(&statements[between].kind, SemanticStatementKind::Assign { value, .. }
                    if SemanticExpressionWalk::all(Some(value)).iter().all(|node| Self::is_quiet_node(node)))
                    && quiet;
                if !quiet {
                    break;
                }
            }
            if quiet {
                found.get_or_insert_with(HashSet::new).insert(*reread_id);
            }
        }
        found
    }

    /// 不调用、不写内存、不分配的结点：局部、常量、算术、读。
    fn is_quiet_node(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Unknown { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("load.")
                    || name.starts_with("metadata.")
                    || matches!(
                        name.as_ref(),
                        "runtime.methodinfo" | "cselect" | "ssa.select"
                    )
            }
            _ => false,
        }
    }

    fn is_another_protocol(expression: &SemanticExpression) -> bool {
        matches!(
            expression.runtime_operation(),
            Some(
                super::runtime_operations::RuntimeOperation::Box
                    | super::runtime_operations::RuntimeOperation::Unbox
                    | super::runtime_operations::RuntimeOperation::IsInst
                    | super::runtime_operations::RuntimeOperation::CastClass
                    | super::runtime_operations::RuntimeOperation::ObjectNew
                    | super::runtime_operations::RuntimeOperation::ArrayNew
                    | super::runtime_operations::RuntimeOperation::WriteBarrier
                    | super::runtime_operations::RuntimeOperation::DelegateInvoke
            )
        )
    }

    fn type_name_from(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<String> {
        let mut current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::ArrayElement { array, .. } = &current.kind {
            current = SemanticDefinitions::deref(array, definitions);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.starts_with("load.")
            && !arguments.is_empty()
        {
            current = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        }

        // 地址表达式里指针加上常量偏移（如 `309 + metadata.type:System.EmptyArray`1()`）：剥掉常量偏移再看基址类型。
        loop {
            match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                    if SemanticConstants::try_int64(left).is_some() {
                        current = SemanticDefinitions::deref(right, definitions);
                    } else if SemanticConstants::try_int64(right).is_some() {
                        current = SemanticDefinitions::deref(left, definitions);
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind {
            if let Some(rest) = name.strip_prefix("typeof:") {
                return Some(rest.to_string());
            }
            if let Some(rest) = name.strip_prefix("metadata.type:") {
                return Some(rest.to_string());
            }
        }

        match &current.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.name.to_string()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.name.to_string()),
            _ => None,
        }
    }

    fn type_name_of(subject: i32, definitions: &Definitions) -> Option<String> {
        Self::type_name_from(definitions.get(&subject)?, definitions)
    }

    fn is_type_or_method_usage(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("typeof:")
                || name.starts_with("metadata.type:")
                || name.starts_with("metadata.method:")
                || name.starts_with("metadata.candidate:")
                || name.starts_with("runtime.methodinfo"))
    }

    /// 共享泛型测的是 `method->klass->initialized_and_no_error`，未就绪侧却把 `MethodInfo*` 交给 `Class::Init`。
    fn subject_loaded_from(
        subject: i32,
        source: &SemanticExpression,
        definitions: &Definitions,
    ) -> bool {
        if subject == 0 {
            return false;
        }
        let Some(defined) = definitions.get(&subject) else {
            return false;
        };
        let loaded = SemanticDefinitions::deref(defined, definitions);

        if Self::is_type_or_method_usage(&loaded, definitions)
            && Self::equal_usage(
                &loaded,
                &SemanticDefinitions::deref(&Arc::new(source.clone()), definitions),
            )
        {
            return true;
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &loaded.kind
        else {
            return false;
        };
        if !name.starts_with("load.") || arguments.is_empty() {
            return false;
        }
        let basis = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        let origin = SemanticDefinitions::deref(&Arc::new(source.clone()), definitions);
        Self::equal_usage(&basis, &origin)
    }

    fn equal_usage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if let (
            SemanticExpressionKind::Local { id: left_id, .. },
            SemanticExpressionKind::Local { id: right_id, .. },
        ) = (&left.kind, &right.kind)
        {
            return left_id == right_id;
        }
        matches!((&left.kind, &right.kind),
            (SemanticExpressionKind::RuntimeIntrinsic { name: a, .. }, SemanticExpressionKind::RuntimeIntrinsic { name: b, .. })
                if a == b)
    }

    fn type_name_matches(constructed: &TypeKey, usage: &str) -> bool {
        if constructed.name.is_empty() {
            return false;
        }
        usage.contains(constructed.name.as_ref())
            || (!constructed.namespace.is_empty()
                && usage.contains(&format!("{}.{}", constructed.namespace, constructed.name)))
    }

    /// 未就绪侧初始化完往往会把类指针再读一遍，所以这次重读与已就绪侧的拷贝等价。
    fn is_read(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::ArrayElement { .. })
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("load.") || name.starts_with("metadata."))
    }

    /// 守卫测的那颗值是不是**本块里一次调用的结果**。
    fn guard_block_already_initialized(
        block: &SemanticBlock,
        definitions: &Definitions,
        subject: i32,
    ) -> bool {
        if subject == 0 || block.statements.len() < 2 {
            return false;
        }
        for index in (0..block.statements.len() - 1).rev() {
            let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
            else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if *id != subject {
                continue;
            }
            let peeled = Self::read(value, definitions);
            if Self::is_call_like(&peeled) {
                return true;
            }
            // 或者读的是 `load(调用结果 + 偏移)`：调用产出槽基址，subject 是槽里的值。
            return matches!(&peeled.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part")
                    && !arguments.is_empty()
                    && Self::is_call_like(&SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions)));
        }
        false
    }

    fn is_call_like(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Call { .. })
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "call.unknown" | "call.indirect"))
    }

    /// 这一侧只有拷贝/空跳，没有用户语句——编译器生成的冷路径。
    fn is_trivial_side(
        blocks: &BlockMap,
        predecessors: &HashMap<i32, i32>,
        guarded: i32,
        ready: i32,
    ) -> bool {
        let Some(block) = blocks.get(&guarded) else {
            return false;
        };
        if let Some(SemanticStatementKind::Branch { target_block }) =
            block.statements.last().map(|s| &s.kind)
            && *target_block == ready
        {
            return true;
        }
        matches!(
            block.statements.last().map(|s| &s.kind),
            Some(SemanticStatementKind::Branch { .. })
        ) && block.statements[..block.statements.len().saturating_sub(1)]
            .iter()
            .all(|statement| matches!(statement.kind, SemanticStatementKind::Assign { .. }))
            && predecessors.get(&guarded).copied().unwrap_or(0) == 1
    }

    fn is_copy_only(
        blocks: &BlockMap,
        predecessors: &HashMap<i32, i32>,
        id: i32,
        join: i32,
    ) -> bool {
        // 守卫落在 try 里时这一块也挂着异常后继：只把局部 / 常数搬来搬去的块抛不出东西，异常边只是区域归属。
        if predecessors.get(&id).copied().unwrap_or(0) != 1 {
            return false;
        }
        let Some(block) = blocks.get(&id) else {
            return false;
        };
        if !block.exception_successors.is_empty()
            && !block.statements[..block.statements.len().saturating_sub(1)]
                .iter()
                .all(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                        if matches!(value.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. }))
                })
        {
            return false;
        }

        // 两侧各经一个只做拷贝的 φ 边块再汇合，所以比的是汇合点而不是直接后继。
        matches!(&block.statements.last().map(|s| &s.kind), Some(SemanticStatementKind::Branch { target_block })
            if block.statements[..block.statements.len().saturating_sub(1)]
                .iter()
                .all(|statement| matches!(statement.kind, SemanticStatementKind::Assign { .. }))
            && SemanticReachability::converge(blocks, *target_block) == SemanticReachability::converge(blocks, join))
    }

    /// 未就绪侧跳到汇合、已就绪侧只是空跳或同样落到那一点。
    fn same_convergence(blocks: &BlockMap, left: i32, right: i32) -> bool {
        SemanticReachability::converge(blocks, left)
            == SemanticReachability::converge(blocks, right)
    }

    /// 已就绪那侧汇到哪；不以跳转结尾就报它自己，好在诊断里看出差别。
    fn ready_side(blocks: &BlockMap, ready: i32) -> i32 {
        match blocks.get(&ready) {
            Some(block) => match block.statements.last().map(|s| &s.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    SemanticReachability::converge(blocks, *target_block)
                }
                _ => ready,
            },
            None => ready,
        }
    }

    fn try_read_constant(expression: &SemanticExpression) -> Option<u64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::Null | ConstValue::Undef => Some(0),
            ConstValue::Bool(flag) => Some(if *flag { 1 } else { 0 }),
            ConstValue::I64(v) => Some(*v as u64),
            ConstValue::I32(v) => Some(*v as u32 as u64),
            ConstValue::U64(v) => Some(*v),
            ConstValue::U32(v) => Some(*v as u64),
            ConstValue::I8(v) => Some(*v as i8 as u64),
            ConstValue::I16(v) => Some(*v as i16 as u64),
            ConstValue::U8(v) => Some(*v as u64),
            ConstValue::U16(v) => Some(*v as u64),
            _ => None,
        }
    }

    fn predecessor_lists(method: &SemanticMethod) -> IndexMap<i32, Vec<i32>> {
        let mut lists: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for block in &method.blocks {
            let mut seen: HashSet<i32> = HashSet::new();
            for successor in SemanticReachability::successors(block) {
                if lists
                    .entry(successor)
                    .or_default()
                    .iter()
                    .all(|existing| *existing != block.id)
                    && seen.insert(successor)
                {
                    lists.get_mut(&successor).unwrap().push(block.id);
                }
            }
        }
        lists
    }

    /// 从 `start` 块的分支之前往回、再沿唯一前驱往上，最近一次给 `local` 的赋值。
    fn reaching_assignment(
        blocks: &BlockMap,
        predecessors: &IndexMap<i32, Vec<i32>>,
        start: i32,
        local: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = start;
        let mut visited: HashSet<i32> = HashSet::new();
        loop {
            if !visited.insert(current) {
                return None;
            }
            let block = blocks.get(&current)?;
            for statement in block.statements.iter().rev() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && *id == local
                {
                    return Some(value.clone());
                }
            }
            let from = predecessors.get(&current)?;
            if from.len() != 1 {
                return None;
            }
            current = from[0];
        }
    }

    fn predecessors(method: &SemanticMethod) -> HashMap<i32, i32> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                *counts.entry(successor).or_insert(0) += 1;
            }
        }
        counts
    }

    /// 映像里的数据页，不是小整数 / 枚举。
    fn is_mapped_data_page(address: i64) -> bool {
        address >= 0x10000
    }

    /// 同一枚数据页地址被抄进别的局部、又在循环里再赋一次时，全局定义是空的。每次赋值都落到同一张页，就把它记成那张页。
    fn bind_copied_data_pages(method: &SemanticMethod, definitions: &mut Definitions) {
        let mut assigns: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigns.entry(*id).or_default().push(value.clone());
                }
            }
        }

        let ids: Vec<i32> = assigns.keys().copied().collect();
        for id in ids {
            if definitions.contains_key(&id) {
                continue;
            }
            if let Some(page) =
                Self::try_sole_data_page(id, &assigns, definitions, &mut HashSet::new())
            {
                definitions.insert(id, page);
            }
        }
    }

    fn try_sole_data_page(
        id: i32,
        assigns: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
        definitions: &Definitions,
        seen: &mut HashSet<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        if !seen.insert(id) {
            return None;
        }
        if let Some(defined) = definitions.get(&id) {
            let mut page: Option<Arc<SemanticExpression>> = None;
            return Self::accept_data_page(defined, assigns, definitions, seen, &mut page)
                .then_some(page)
                .flatten();
        }
        let values = assigns.get(&id)?;
        let mut page: Option<Arc<SemanticExpression>> = None;
        for value in values {
            if !Self::accept_data_page(value, assigns, definitions, seen, &mut page) {
                return None;
            }
        }
        page
    }

    fn accept_data_page(
        expression: &SemanticExpression,
        assigns: &HashMap<i32, Vec<Arc<SemanticExpression>>>,
        definitions: &Definitions,
        seen: &mut HashSet<i32>,
        page: &mut Option<Arc<SemanticExpression>>,
    ) -> bool {
        let current = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        if let Some(address) = SemanticConstants::try_int64(&current) {
            if !Self::is_mapped_data_page(address) {
                return false;
            }
            if let Some(existing) = page
                && !Self::same_constant(existing, &current)
            {
                return false;
            }
            if page.is_none() {
                *page = Some(current.clone());
            }
            return true;
        }

        if let SemanticExpressionKind::Local { id, .. } = &current.kind {
            let sub_page = page.clone();
            let found = Self::try_sole_data_page(*id, assigns, definitions, seen);
            match found {
                Some(found_page) => {
                    if let Some(existing) = &sub_page
                        && !Self::same_constant(existing, &found_page)
                    {
                        return false;
                    }
                    *page = Some(found_page);
                    true
                }
                None => false,
            }
        } else {
            false
        }
    }

    fn try_constant_page_slot(
        condition: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> (Option<Arc<SemanticExpression>>, i64) {
        let mut value = condition.clone();
        if let SemanticExpressionKind::Binary { operator, left, .. } = &value.kind
            && matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne")
        {
            value = left.clone();
        }
        match Self::try_page_load(&Self::read(&value, definitions), definitions) {
            Some((page, offset))
                if SemanticConstants::try_int64(&page).is_some_and(Self::is_mapped_data_page) =>
            {
                (Some(page), offset)
            }
            _ => (None, 0),
        }
    }

    fn try_page_load(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !name.starts_with("load.") || arguments.is_empty() {
            return None;
        }
        let basis = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        if arguments.len() >= 2
            && let Some(offset) = SemanticConstants::try_int64(&arguments[1])
            && SemanticConstants::try_int64(&basis).is_some()
        {
            return Some((basis, offset));
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &basis.kind
            && matches!(operator.as_ref(), "+" | "add")
        {
            if let Some(offset) = SemanticConstants::try_int64(right)
                && SemanticConstants::try_int64(left).is_some()
            {
                return Some((left.clone(), offset));
            }
            if let Some(offset) = SemanticConstants::try_int64(left)
                && SemanticConstants::try_int64(right).is_some()
            {
                return Some((right.clone(), offset));
            }
        }
        None
    }

    fn is_load_from_constant_page(
        expression: &SemanticExpression,
        page: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if !name.starts_with("load.") || arguments.is_empty() {
            return false;
        }
        let basis = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        if Self::same_constant(&basis, page) {
            return true;
        }
        matches!(&basis.kind, SemanticExpressionKind::Binary { operator, left, right }
            if matches!(operator.as_ref(), "+" | "add")
                && (Self::same_constant(left, page) || Self::same_constant(right, page)))
    }

    fn same_constant(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        matches!(
            (SemanticConstants::try_int64(left), SemanticConstants::try_int64(right)),
            (Some(a), Some(b)) if a == b
        )
    }

    /// `klass->cctor_finished = 1` 被收成 `store.unknown(1, page, off)`。源码没有这句，跟守卫一起丢掉。
    fn drop_cctor_finished_stores(
        method: &SemanticMethod,
        flags: &[(i64, i64)],
        definitions: &Definitions,
        folded: &mut i32,
    ) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let kept: Vec<khymics_core::ir::SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| !Self::is_cctor_finished_store(statement, flags, definitions))
                .cloned()
                .collect();
            if kept.len() == block.statements.len() {
                continue;
            }
            *folded += (block.statements.len() - kept.len()) as i32;
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(kept),
                    block.exception_successors.clone(),
                ),
            );
        }

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn is_cctor_finished_store(
        statement: &SemanticStatement,
        flags: &[(i64, i64)],
        definitions: &Definitions,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound")
            || arguments.len() < 3
            || !Self::is_finished_flag_value(&arguments[0])
        {
            return false;
        }
        let basis = SemanticDefinitions::deref(&Arc::new(arguments[1].clone()), definitions);
        let (Some(page), Some(offset)) = (
            SemanticConstants::try_int64(&basis),
            SemanticConstants::try_int64(&arguments[arguments.len() - 1]),
        ) else {
            return false;
        };
        flags
            .iter()
            .any(|(flag_page, flag_offset)| *flag_page == page && *flag_offset == offset)
    }

    fn is_finished_flag_value(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(1)
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(true),
                    ..
                }
            )
    }

    /// 未就绪侧只把 `cctor_finished` 写成 1，没有 Class::Init 调用（调用已被收成这次 store，或旁路进了异常边）。
    fn is_cctor_flag_store_only(
        blocks: &BlockMap,
        predecessors: &HashMap<i32, i32>,
        definitions: &Definitions,
        id: i32,
        page: &Arc<SemanticExpression>,
        flag_offset: i64,
    ) -> Option<i32> {
        let page_value = SemanticConstants::try_int64(page)?;
        if !Self::is_mapped_data_page(page_value) {
            return None;
        }

        let mut current = id;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut stored = false;
        while seen.insert(current) {
            if predecessors.get(&current).copied().unwrap_or(0) != 1 {
                return None;
            }
            let block = blocks.get(&current)?;
            let mut next: i64 = -1;
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::StoreIntrinsic { .. }
                        if Self::is_cctor_finished_store(
                            statement,
                            &[(page_value, flag_offset)],
                            definitions,
                        ) =>
                    {
                        stored = true;
                    }
                    SemanticStatementKind::Assign { value, .. }
                        if matches!(
                            value.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Unknown { .. }
                        ) || Self::is_read(value) => {}
                    SemanticStatementKind::Expression { value }
                        if Self::is_load_from_constant_page(value, page, definitions) => {}
                    SemanticStatementKind::Branch { target_block } => {
                        next = *target_block as i64;
                    }
                    SemanticStatementKind::Return { .. } => {
                        next = TERMINAL_JOIN as i64;
                    }
                    _ => return None,
                }
            }

            if next == TERMINAL_JOIN as i64 {
                return stored.then_some(TERMINAL_JOIN);
            }
            if next < 0 {
                return None;
            }
            if stored {
                return Some(next as i32);
            }
            current = next as i32;
        }
        None
    }

    /// 冷路径只给被初始化调用冲掉的寄存器补 live-in，然后汇进已就绪侧。中间不能有调用、写内存或用户赋值。
    fn is_clobbered_flag_side(
        blocks: &BlockMap,
        predecessors: &HashMap<i32, i32>,
        id: i32,
    ) -> Option<i32> {
        let mut current = id;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut saw_live_in = false;
        while seen.insert(current) {
            if current != id && predecessors.get(&current).copied().unwrap_or(0) != 1 {
                return saw_live_in.then_some(current);
            }
            let block = blocks.get(&current)?;
            let mut next: i32 = -1;
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { value, .. }
                        if matches!(&value.kind, SemanticExpressionKind::Unknown { reason, .. }
                            if reason.starts_with("未绑定的 SSA live-in ")) =>
                    {
                        saw_live_in = true;
                    }
                    SemanticStatementKind::Assign { value, .. }
                        if matches!(value.kind, SemanticExpressionKind::Local { .. }) => {}
                    SemanticStatementKind::Branch { target_block } => {
                        next = *target_block;
                    }
                    _ => return None,
                }
            }
            if next < 0 {
                return None;
            }
            current = next;
        }
        None
    }

    #[allow(dead_code)]
    fn _describe_subject_marker(method: &SemanticMethod, subject: i32) -> String {
        // NOTE(port): C# 经 OriginScope.KindOf + SemanticDump.Expression（未移植）；结构化近似。
        let local = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .find(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == subject)
            });
        match local {
            None => "（没有局部）".to_string(),
            Some(local) => {
                let kind = OriginScope::kind_of(&local);
                match kind {
                    Some(kind) => format!(
                        "{:?} 来源={}",
                        local.kind,
                        kind.runtime
                            .map(|runtime| format!("{:?}", runtime))
                            .or_else(|| kind
                                .subject
                                .as_ref()
                                .map(|subject| format!("对象:{}", subject.name)))
                            .or_else(|| kind.ty.as_ref().map(|ty| ty.variant_name().to_string()))
                            .unwrap_or_else(|| {
                                format!("不明:{}", kind.reason.as_deref().unwrap_or(""))
                            })
                    ),
                    None => format!("{:?} 来源=问不出", local.kind),
                }
            }
        }
    }
}
