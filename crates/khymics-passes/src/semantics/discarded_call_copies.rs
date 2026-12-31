//! Port of `Khymics.Decompiler/Semantics/DiscardedCallCopies.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSourceKind;
use khymics_core::ir::{
    SemanticAbi, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::inlined_accessors::InlinedAccessorPurity;
use super::semantic_reachability::SemanticReachability;

/// 结果被丢掉、而同一条 `bl` 紧接着又在后面被求值的那份调用拷贝。
pub struct DiscardedCallCopies;

const MAX_LOOKAHEAD: usize = 12;

type CallRef = Arc<SemanticExpression>;

impl DiscardedCallCopies {
    /// 可以删掉的 `(块号, 语句下标)`。
    pub fn find(method: &SemanticMethod) -> IndexSet<(i32, i32)> {
        let mut found: IndexSet<(i32, i32)> = IndexSet::new();
        if !Self::has_repeated_call_site(method) {
            return found;
        }
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let predecessor_counts = Self::predecessor_counts(method);
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Expression { value } = &statement.kind
                    && matches!(value.kind, SemanticExpressionKind::Call { .. })
                    && Self::is_candidate(value)
                    && Self::is_followed_by_the_same_evaluation(
                        value,
                        block,
                        index,
                        &blocks,
                        &predecessor_counts,
                    )
                {
                    found.insert((block.id, index as i32));
                }
            }
        }
        found
    }

    fn is_candidate(call: &CallRef) -> bool {
        !InlinedAccessorPurity::is_pure_load_call(call)
            && !matches!(&call.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Void")
            && Self::call_site(call).is_some_and(|site| !site.is_empty())
    }

    fn is_followed_by_the_same_evaluation(
        discarded: &CallRef,
        block: &SemanticBlock,
        index: usize,
        blocks: &IndexMap<i32, &SemanticBlock>,
        predecessor_counts: &IndexMap<i32, i32>,
    ) -> bool {
        let Some(site) = Self::call_site(discarded) else {
            return false;
        };
        let operands = Self::operand_slots(discarded);
        let mut current = block;
        let mut position = index + 1;
        let mut seen_blocks: IndexSet<i32> = IndexSet::new();
        seen_blocks.insert(block.id);
        for _step in 0..MAX_LOOKAHEAD {
            if position >= current.statements.len() {
                return false;
            }
            let statement = &current.statements[position];
            if let SemanticStatementKind::Branch { target_block } = &statement.kind {
                if !blocks.contains_key(target_block)
                    || predecessor_counts.get(target_block).copied().unwrap_or(0) != 1
                    || !seen_blocks.insert(*target_block)
                    || !Self::same_exception_successors(current, blocks[target_block])
                {
                    return false;
                }
                current = blocks[target_block];
                position = 0;
                continue;
            }
            if SemanticAbi::is_placeholder_statement(statement) {
                position += 1;
                continue;
            }
            if let Some(first) = Self::first_evaluated_effect(statement)
                && Self::same_call(&first, discarded)
                && Self::call_site(&first).is_some_and(|other| other == site)
            {
                return true;
            }
            // 中间夹了别的副作用：挪动求值位置就可能被看见。
            // 中间改写了实参用到的局部：两份看到的不是同一组操作数，不能当成同一次求值。
            if Self::has_effect_statement(statement) || Self::redefines(statement, &operands) {
                return false;
            }
            position += 1;
        }
        false
    }

    /// 按求值顺序这条语句里第一个有副作用的节点；落在条件求值位置上时返回 null。
    fn first_evaluated_effect(statement: &SemanticStatement) -> Option<CallRef> {
        let mut roots: Vec<Arc<SemanticExpression>> = Vec::new();
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                roots.extend(Self::target_operands(target));
                roots.push(value.clone());
            }
            SemanticStatementKind::Expression { value } => roots.push(value.clone()),
            SemanticStatementKind::Return { value: Some(value) } => roots.push(value.clone()),
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                roots.push(condition.clone())
            }
            _ => {}
        }
        for root in roots {
            let (effect, conditional) = Self::first_effect(&root);
            if let Some(effect) = effect {
                return if conditional { None } else { Some(effect) };
            }
            if conditional {
                return None;
            }
        }
        None
    }

    fn target_operands(target: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
        match &target.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => vec![receiver.clone()],
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => match second {
                Some(trailing) => vec![array.clone(), index.clone(), trailing.clone()],
                None => vec![array.clone(), index.clone()],
            },
            _ => Vec::new(),
        }
    }

    /// 后序（子先于父）找第一个副作用节点；碰到条件求值的子树就停，并报告 conditional。
    fn first_effect(expression: &CallRef) -> (Option<CallRef>, bool) {
        match &expression.kind {
            SemanticExpressionKind::Lambda { .. } => return (None, false),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||" | "??") => {
                let (effect, conditional) = Self::first_effect(left);
                if effect.is_some() || conditional {
                    return (if conditional { None } else { effect }, conditional);
                }
                return (None, Self::has_effect(right));
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect" | "select")
                && !arguments.is_empty() =>
            {
                let (effect, conditional) = Self::first_effect(&Arc::new(arguments[0].clone()));
                if effect.is_some() || conditional {
                    return (if conditional { None } else { effect }, conditional);
                }
                let conditional = arguments
                    .iter()
                    .skip(1)
                    .any(|a| Self::has_effect(&Arc::new(a.clone())));
                return (None, conditional);
            }
            _ => {}
        }
        for child in SemanticExpressionWalk::children(expression) {
            let (effect, conditional) = Self::first_effect(&child);
            if effect.is_some() {
                return (effect, conditional);
            }
            if conditional {
                return (None, true);
            }
        }
        if Self::is_effect(expression) {
            (Some(expression.clone()), false)
        } else {
            (None, false)
        }
    }

    /// 调用的接收者和实参里读到的局部 / 形参。
    fn operand_slots(call: &CallRef) -> IndexSet<(bool, i32)> {
        let mut slots: IndexSet<(bool, i32)> = IndexSet::new();
        for node in SemanticExpressionWalk::all(Some(call)) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    slots.insert((false, *id));
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    slots.insert((true, *index));
                }
                _ => {}
            }
        }
        slots
    }

    fn redefines(statement: &SemanticStatement, operands: &IndexSet<(bool, i32)>) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => operands.contains(&(false, *id)),
            SemanticExpressionKind::Parameter { index, .. } => operands.contains(&(true, *index)),
            _ => false,
        }
    }

    fn has_effect_statement(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                !matches!(target.kind, SemanticExpressionKind::Local { .. })
                    || Self::has_effect(value)
            }
            SemanticStatementKind::Expression { value } => Self::has_effect(value),
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::has_effect(condition)
            }
            _ => true,
        }
    }

    fn has_effect(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| Self::is_effect(node))
    }

    fn is_effect(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Call { .. } => !InlinedAccessorPurity::is_pure_load(expression),
            SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Await { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("call.") || name.starts_with("store")
            }
            _ => false,
        }
    }

    /// 同一个方法、同样的接收者和实参（类型与证据不比）。
    fn same_call(left: &CallRef, right: &CallRef) -> bool {
        let (
            SemanticExpressionKind::Call {
                method: left_method,
                display_name: left_name,
                receiver: left_receiver,
                arguments: left_args,
                dispatch: left_dispatch,
                ..
            },
            SemanticExpressionKind::Call {
                method: right_method,
                display_name: right_name,
                receiver: right_receiver,
                arguments: right_args,
                dispatch: right_dispatch,
                ..
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        let left_label = left_method
            .as_ref()
            .map(|method| method.name.clone())
            .unwrap_or_else(|| left_name.clone());
        let right_label = right_method
            .as_ref()
            .map(|method| method.name.clone())
            .unwrap_or_else(|| right_name.clone());
        left_label == right_label
            && left_method.as_ref().map(|m| &m.declaring_type)
                == right_method.as_ref().map(|m| &m.declaring_type)
            && left_dispatch == right_dispatch
            && left_args.len() == right_args.len()
            && Self::same_operand(left_receiver.as_ref(), right_receiver.as_ref())
            && left_args.iter().zip(right_args.iter()).all(|(l, r)| {
                Self::same_operand(Some(&Arc::new(l.clone())), Some(&Arc::new(r.clone())))
            })
    }

    fn same_operand(left: Option<&CallRef>, right: Option<&CallRef>) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(_), None) | (None, Some(_)) => false,
            (Some(left), Some(right)) => match (&left.kind, &right.kind) {
                (
                    SemanticExpressionKind::Local { id: a, .. },
                    SemanticExpressionKind::Local { id: b, .. },
                ) => a == b,
                (
                    SemanticExpressionKind::Parameter { index: a, .. },
                    SemanticExpressionKind::Parameter { index: b, .. },
                ) => a == b,
                (
                    SemanticExpressionKind::Constant { value: a, .. },
                    SemanticExpressionKind::Constant { value: b, .. },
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
                        && Self::same_operand(a_receiver.as_ref(), b_receiver.as_ref())
                }
                (SemanticExpressionKind::Call { .. }, SemanticExpressionKind::Call { .. }) => {
                    Self::same_call(left, right)
                        && Self::call_site(left)
                            .is_some_and(|x| Self::call_site(right).is_some_and(|y| x == y))
                }
                (
                    SemanticExpressionKind::Binary {
                        operator: a_op,
                        left: a_left,
                        right: a_right,
                    },
                    SemanticExpressionKind::Binary {
                        operator: b_op,
                        left: b_left,
                        right: b_right,
                    },
                ) => {
                    a_op == b_op
                        && Self::same_operand(Some(a_left), Some(b_left))
                        && Self::same_operand(Some(a_right), Some(b_right))
                }
                (
                    SemanticExpressionKind::Unary {
                        operator: a_op,
                        operand: a_operand,
                    },
                    SemanticExpressionKind::Unary {
                        operator: b_op,
                        operand: b_operand,
                    },
                ) => a_op == b_op && Self::same_operand(Some(a_operand), Some(b_operand)),
                _ => Arc::ptr_eq(left, right),
            },
        }
    }

    /// 调用的全部指令地址；没有指令证据时返回 null（不能当作同一次求值）。
    fn call_site(call: &CallRef) -> Option<IndexSet<u64>> {
        let mut addresses: Option<IndexSet<u64>> = None;
        for item in call.evidence.items() {
            if item.source_kind == EvidenceSourceKind::Instruction
                && let Some(address) = item.address_start
            {
                addresses.get_or_insert_with(IndexSet::new).insert(address);
            }
        }
        addresses
    }

    fn has_repeated_call_site(method: &SemanticMethod) -> bool {
        let mut seen: IndexSet<u64> = IndexSet::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if matches!(node.kind, SemanticExpressionKind::Call { .. })
                && let Some(site) = Self::call_site(&node)
                && site.iter().any(|address| !seen.insert(*address))
            {
                return true;
            }
        }
        false
    }

    fn predecessor_counts(method: &SemanticMethod) -> IndexMap<i32, i32> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                *counts.entry(successor).or_insert(0) += 1;
            }
        }
        counts
    }

    fn same_exception_successors(left: &SemanticBlock, right: &SemanticBlock) -> bool {
        (left.exception_successors.is_empty() && right.exception_successors.is_empty())
            || (!left.exception_successors.is_empty()
                && !right.exception_successors.is_empty()
                && left.exception_successors[..] == right.exception_successors[..])
    }
}
