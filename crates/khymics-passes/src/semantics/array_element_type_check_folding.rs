//! Port of `Khymics.Decompiler/Semantics/ArrayElementTypeCheckFolding.cs` (666 lines).
//!
//! 删掉引用数组写入前的 `ArrayElementTypeCheck`（IsInst 类型检查两段形状）。
//!
//! NOTE(port): `IsRaiseFailurePath` 里 C# 对 `RuntimeIntrinsic.Operation == Throw` 的识别
//! 在 Rust 无对应字段（core 的 RuntimeIntrinsic 未携带 Operation），这里按 intrinsic 名
//! 含 "throw" 近似，仅覆盖助手抛出形状。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

#[derive(Debug)]
pub struct ArrayElementTypeCheckFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct ArrayElementTypeCheckFolding;

impl ArrayElementTypeCheckFolding {
    pub fn apply(method: SemanticMethod) -> ArrayElementTypeCheckFoldingResult {
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let assignments = Self::single_assignments(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        let mut stripped: HashSet<i32> = HashSet::new();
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
            let branch_evidence = last.evidence.clone();
            let (true_block, false_block) = (*true_block, *false_block);
            let condition = condition.clone();

            if let Some(kept) = Self::try_skip_type_check(
                &condition,
                true_block,
                false_block,
                &blocks,
                &assignments,
            ) {
                folded += 1;
                let mut statements: Vec<SemanticStatement> =
                    block.statements[..block.statements.len() - 1].to_vec();
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch { target_block: kept },
                    evidence: branch_evidence,
                });
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
                continue;
            }

            let Some((remaining, kept, inst_id)) = Self::try_skip_is_inst_failure(
                &method,
                block,
                &condition,
                true_block,
                false_block,
                &blocks,
                &assignments,
            ) else {
                continue;
            };
            folded += 1;
            stripped.insert(inst_id);
            let mut statements = remaining;
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Branch { target_block: kept },
                evidence: branch_evidence,
            });
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if !stripped.is_empty() {
            for block in &method.blocks {
                let source = rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone());
                let kept: Vec<SemanticStatement> = source
                    .statements
                    .iter()
                    .filter(|statement| {
                        !Self::is_stripped_is_inst(statement, &stripped, &assignments)
                    })
                    .cloned()
                    .collect();
                if kept.len() == source.statements.len() {
                    continue;
                }
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(kept),
                        exception_successors: source.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            ArrayElementTypeCheckFoldingResult { method, folded: 0 }
        } else {
            ArrayElementTypeCheckFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn try_skip_type_check(
        condition: &SemanticExpression,
        true_block: i32,
        false_block: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i32> {
        let (condition, negated) =
            Self::unwrap(&Self::resolve(&Arc::new(condition.clone()), assignments));
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (value, _) = Self::is_null_comparison(left, right)?;
        let mut null_is_true = operator.as_ref() == "==";
        if negated {
            null_is_true = !null_is_true;
        }
        let when_null = if null_is_true {
            true_block
        } else {
            false_block
        };
        let when_non_null = if null_is_true {
            false_block
        } else {
            true_block
        };
        if when_null == when_non_null
            || !Self::is_inst_type_check(when_non_null, when_null, &value, blocks, assignments)
        {
            return None;
        }
        Some(when_null)
    }

    /// 空值跳过折掉之后剩下 `inst = IsInst(v, arr.klass.element_class); if (inst == null) raise`。
    fn try_skip_is_inst_failure(
        method: &SemanticMethod,
        block: &SemanticBlock,
        condition: &SemanticExpression,
        true_block: i32,
        false_block: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Vec<SemanticStatement>, i32, i32)> {
        let (condition, negated) =
            Self::unwrap(&Self::resolve(&Arc::new(condition.clone()), assignments));
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (inst, _) = Self::is_null_comparison(left, right)?;
        let mut failure_is_true = operator.as_ref() == "==";
        if negated {
            failure_is_true = !failure_is_true;
        }
        let failure = if failure_is_true {
            true_block
        } else {
            false_block
        };
        let kept = if failure_is_true {
            false_block
        } else {
            true_block
        };
        if failure == kept || !Self::is_raise_failure_path(failure, blocks) {
            return None;
        }

        // helper 已绑成 IsInst 之后调用是纯的，单次使用会被直接代进条件。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &inst.kind
            && name.as_ref() == "call.unknown"
            && arguments.len() == 2
            && !Self::starts_with_metadata(&arguments[1])
            && Self::is_element_class_load(&arguments[1], assignments)
        {
            return Some((
                block.statements[..block.statements.len() - 1].to_vec(),
                kept,
                -1,
            ));
        }

        if let SemanticExpressionKind::Local { id: inst_local, .. } = &inst.kind
            && Self::is_element_class_is_inst_local(method, *inst_local, assignments)
        {
            let remaining: Vec<SemanticStatement> = block.statements
                [..block.statements.len() - 1]
                .iter()
                .filter(|statement| !Self::is_inst_assignment(statement, &inst, assignments))
                .cloned()
                .collect();
            return Some((remaining, kept, *inst_local));
        }
        // IsInst 已折成值本身：`if (v == null) raise_array_type_mismatch()`，检查恒不成立。
        if Self::raises_array_type_mismatch(failure, blocks, assignments) {
            return Some((
                block.statements[..block.statements.len() - 1].to_vec(),
                kept,
                -1,
            ));
        }
        None
    }

    /// 这个局部的每一次赋值都是 `IsInst(v, arr.klass.element_class)`。
    fn is_element_class_is_inst_local(
        method: &SemanticMethod,
        local_id: i32,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut found = false;
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if *id != local_id {
                continue;
            }
            let Some((_, element_class)) = Self::try_is_inst_statement(statement) else {
                return false;
            };
            if !Self::is_element_class_load(&element_class, assignments) {
                return false;
            }
            found = true;
        }
        found
    }

    fn is_stripped_is_inst(
        statement: &SemanticStatement,
        locals: &HashSet<i32>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return false;
        };
        locals.contains(id)
            && Self::try_is_inst_statement(statement).is_some_and(|(_, element_class)| {
                Self::is_element_class_load(&element_class, assignments)
            })
    }

    fn is_inst_assignment(
        statement: &SemanticStatement,
        inst: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        Self::same_value(target, inst, assignments)
            && Self::try_is_inst_statement(statement).is_some()
    }

    /// 非空边上是 IsInst 检查，失败再抛，成功边必须直接汇回 whenNull，沿途无用户副作用。
    fn is_inst_type_check(
        block_id: i32,
        when_null: i32,
        value: &SemanticExpression,
        blocks: &IndexMap<i32, SemanticBlock>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = block_id;
        let mut saw_is_inst = false;
        let mut inst_local_id: Option<i32> = None;
        for _hop in 0..6 {
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            if block.statements.is_empty() {
                return false;
            }
            for (i, statement) in block.statements.iter().enumerate() {
                if i == block.statements.len() - 1
                    && matches!(
                        statement.kind,
                        SemanticStatementKind::Branch { .. }
                            | SemanticStatementKind::ConditionalBranch { .. }
                    )
                {
                    break;
                }
                if let Some((inst_value, element_class)) = Self::try_is_inst_statement(statement)
                    && Self::same_value(&inst_value, value, assignments)
                    && Self::is_element_class_load(&element_class, assignments)
                {
                    saw_is_inst = true;
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        inst_local_id = Some(*id);
                    }
                    continue;
                }
                // 仅允许加载 array->klass / element_class 的纯局部赋值。
                let SemanticStatementKind::Assign { target, value: rhs } = &statement.kind else {
                    return false;
                };
                if !matches!(target.kind, SemanticExpressionKind::Local { .. })
                    || Self::contains_impure_call_or_write(rhs)
                {
                    return false;
                }
            }

            match &block.statements[block.statements.len() - 1].kind {
                SemanticStatementKind::Branch { target_block } => {
                    if *target_block == when_null {
                        return saw_is_inst;
                    }
                    current = *target_block;
                    continue;
                }
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } => {
                    let resolved = Self::resolve(condition, assignments);
                    let (unwrapped, negated) = Self::unwrap(&resolved);
                    let SemanticExpressionKind::Binary {
                        operator,
                        left,
                        right,
                    } = &unwrapped.kind
                    else {
                        return false;
                    };
                    if !matches!(operator.as_ref(), "==" | "!=") {
                        return false;
                    }
                    let Some((tested, _)) = Self::is_null_comparison(left, right) else {
                        return false;
                    };
                    let mut failure_is_true = operator.as_ref() == "==";
                    if negated {
                        failure_is_true = !failure_is_true;
                    }
                    let failure_block = if failure_is_true {
                        *true_block
                    } else {
                        *false_block
                    };
                    let success_block = if failure_is_true {
                        *false_block
                    } else {
                        *true_block
                    };
                    if !saw_is_inst {
                        // IsInst 已折成值本身：`if (v == null) raise_array_type_mismatch()`。
                        return Self::same_value(&tested, value, assignments)
                            && Self::converges(success_block, when_null, blocks)
                            && Self::raises_array_type_mismatch(
                                failure_block,
                                blocks,
                                assignments,
                            );
                    }
                    if let Some(id) = inst_local_id
                        && let SemanticExpressionKind::Local { id: tested_id, .. } = &tested.kind
                        && *tested_id != id
                    {
                        return false;
                    }
                    return (success_block == when_null
                        || Self::jumps_directly_to(success_block, when_null, blocks))
                        && Self::is_raise_failure_path(failure_block, blocks);
                }
                _ => return false,
            }
        }
        false
    }

    /// 两条边是否沿纯 goto 链汇到同一个块。
    fn converges(from: i32, to: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        let mut a = from;
        let mut b = to;
        for _ in 0..4 {
            if a == b {
                return true;
            }
            match (
                Self::branch_target(a, blocks),
                Self::branch_target(b, blocks),
            ) {
                (Some(next_a), Some(next_b)) => {
                    a = next_a;
                    b = next_b;
                }
                (Some(next_a), None) => a = next_a,
                (None, Some(next_b)) => b = next_b,
                (None, None) => return false,
            }
        }
        a == b
    }

    fn branch_target(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> Option<i32> {
        let block = blocks.get(&block_id)?;
        if block.statements.len() == 1
            && let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind
        {
            return Some(*target_block);
        }
        None
    }

    /// 失败臂终结于 `throw new ArrayTypeMismatchException()`（IsInst 折成值本身之后剩下的检查）。
    fn raises_array_type_mismatch(
        block_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut constructed: HashMap<i32, String> = HashMap::new();
        let mut current = block_id;
        let mut seen: HashSet<i32> = HashSet::new();
        for _hop in 0..4 {
            if !seen.insert(current) {
                return false;
            }
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            if block.statements.is_empty() {
                return false;
            }
            for statement in &block.statements[..block.statements.len() - 1] {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind
                {
                    constructed.insert(*id, object_type.name.to_string());
                }
            }
            match &block.statements[block.statements.len() - 1].kind {
                SemanticStatementKind::Throw { value, .. } => {
                    let resolved = Self::resolve(value, assignments);
                    let name = match &resolved.kind {
                        SemanticExpressionKind::NewObject { object_type, .. } => {
                            Some(object_type.name.to_string())
                        }
                        SemanticExpressionKind::Local { id, .. } => constructed.get(id).cloned(),
                        _ => None,
                    };
                    return name.as_deref() == Some("ArrayTypeMismatchException");
                }
                SemanticStatementKind::Branch { target_block } => {
                    current = *target_block;
                }
                _ => return false,
            }
        }
        false
    }

    fn jumps_directly_to(
        block_id: i32,
        target: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
    ) -> bool {
        blocks.get(&block_id).is_some_and(|block| {
            block.statements.len() == 1
                && matches!(&block.statements[0].kind, SemanticStatementKind::Branch { target_block } if *target_block == target)
        })
    }

    fn contains_impure_call_or_write(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    matches!(name.as_ref(), "call.unknown" | "call.indirect")
                }
                _ => false,
            })
    }

    /// 失败臂必须终结于异常抛出。
    fn is_raise_failure_path(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        let mut current = block_id;
        let mut seen: HashSet<i32> = HashSet::new();
        for _hop in 0..4 {
            if !seen.insert(current) {
                return false;
            }
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            if block.statements.is_empty() {
                return false;
            }
            let last = &block.statements[block.statements.len() - 1];
            match &last.kind {
                SemanticStatementKind::Throw { .. } => return true,
                SemanticStatementKind::Branch { target_block } => {
                    current = *target_block;
                    continue;
                }
                SemanticStatementKind::Expression { value } => {
                    match &value.kind {
                        // NOTE(port): C# 按 RuntimeIntrinsic.Operation == Throw 认；Rust 无此字段，按名近似。
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.contains("throw") =>
                        {
                            return true;
                        }
                        SemanticExpressionKind::Call { method, .. } => {
                            if let Some(method) = method
                                && (method.name.contains("ArrayTypeMismatch")
                                    || method.name.contains("Throw"))
                            {
                                return true;
                            }
                            return false;
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "call.unknown" && arguments.len() <= 1 => {
                            // 仅允许块尾不返回的零参/单参异常抛出 helper。
                            return block.statements[..block.statements.len() - 1].iter().all(
                                |s| match &s.kind {
                                    SemanticStatementKind::Assign { target, value }
                                        if matches!(
                                            target.kind,
                                            SemanticExpressionKind::Local { .. }
                                        ) =>
                                    {
                                        !Self::contains_impure_call_or_write(value)
                                    }
                                    _ => false,
                                },
                            );
                        }
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
        false
    }

    fn try_is_inst_statement(
        statement: &SemanticStatement,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let value_expr: &SemanticExpression = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => value,
            SemanticStatementKind::Expression { value } => value,
            _ => return None,
        };
        Self::try_is_inst_expr(value_expr)
    }

    fn try_is_inst_expr(
        expression: &SemanticExpression,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let (first, second) = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "call.unknown" | "call.indirect")
                && arguments.len() == 2 =>
            {
                (arguments[0].clone(), arguments[1].clone())
            }
            SemanticExpressionKind::Call {
                method: None,
                receiver: None,
                arguments,
                ..
            } if arguments.len() == 2 => (arguments[0].clone(), arguments[1].clone()),
            _ => return None,
        };
        if Self::starts_with_metadata(&first) || Self::starts_with_metadata(&second) {
            return None;
        }
        Some((first, second))
    }

    fn starts_with_metadata(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("metadata."))
    }

    /// `array->klass->element_class`：先读对象头（位移 0），再读 klass 上非 0、也不是 max_length 的字段。
    fn is_element_class_load(
        expression: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = (*Self::resolve(&Arc::new(expression.clone()), assignments)).clone();
        let Some((inner, offset)) = Self::try_load(&current) else {
            return false;
        };
        if offset == 0 || offset == 24 {
            return false;
        }
        let inner = (*Self::resolve(&Arc::new(inner), assignments)).clone();
        if let Some((array, header)) = Self::try_load(&inner)
            && header == 0
        {
            let array = (*Self::resolve(&Arc::new(array), assignments)).clone();
            return ManagedArrayType::is_array(&array.ty)
                || matches!(array.ty, TypeConstraint::Unknown { .. });
        }
        ManagedArrayType::is_array(&inner.ty)
    }

    fn try_load(expression: &SemanticExpression) -> Option<(SemanticExpression, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        let mut offset = 0;
        if arguments.len() >= 2 {
            offset = SemanticConstants::try_int64(&arguments[1])?;
        }
        Some((arguments[0].clone(), offset))
    }

    fn is_null_comparison(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
    ) -> Option<(SemanticExpression, ())> {
        if Self::is_null(right) {
            if Self::is_null(left) {
                return None;
            }
            return Some(((**left).clone(), ()));
        }
        if Self::is_null(left) {
            if Self::is_null(right) {
                return None;
            }
            return Some(((**right).clone(), ()));
        }
        None
    }

    fn is_null(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::Null | ConstValue::I64(0) | ConstValue::U64(0) | ConstValue::I32(0) | ConstValue::U32(0) | ConstValue::I8(0) | ConstValue::U8(0) | ConstValue::I16(0) | ConstValue::U16(0)))
    }

    fn same_value(
        left: &SemanticExpression,
        right: &SemanticExpression,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        *Self::resolve(&Arc::new(left.clone()), assignments)
            == *Self::resolve(&Arc::new(right.clone()), assignments)
            || matches!(
                (&left.kind, &right.kind),
                (
                    SemanticExpressionKind::Local { id: a, .. },
                    SemanticExpressionKind::Local { id: b, .. },
                ) if a == b
            )
    }

    fn unwrap(condition: &SemanticExpression) -> (SemanticExpression, bool) {
        let mut negated = false;
        let mut current = condition.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if !matches!(operator.as_ref(), "!" | "not") {
                break;
            }
            negated = !negated;
            current = (**operand).clone();
        }
        (current, negated)
    }

    /// C# `Resolve`（626–642）：沿单赋值局部链最多追 8 步（不是无界 `Deref`）。
    fn resolve(
        expression: &Arc<SemanticExpression>,
        assignments: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let Some(value) = assignments.get(id) else {
                break;
            };
            current = value.clone();
        }
        current
    }

    fn single_assignments(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            *counts.entry(*id).or_default() += 1;
            values.insert(*id, value.clone());
        }
        values
            .into_iter()
            .filter(|(id, _)| counts.get(id).copied().unwrap_or(0) == 1)
            .collect()
    }
}
