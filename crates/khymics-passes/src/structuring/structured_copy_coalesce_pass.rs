//! Port of `Khymics.Decompiler/Structuring/StructuredCopyCoalescePass.cs` (745 lines):
//! 把 `t = expr; dest = t` 收成对 `dest` 的直接写入。
//!
//! il2cpp（2020–6000）把 `x += dt` 拆成临时量：先算 `t = x + dt`，再写回 `x = t`，比较却还用 `t`。源码里比较的就是写回后的 `x`。
//! 发射层的复合赋值只能看到 `dest = dest + …`，临时量挡在中间就写不出来。
//!
//! 两种收法：
//! 1. `t` 的读都能换成 `dest`（写回后 `dest` 没有先改再被 `t` 用）→ `dest = expr`，后面的 `t` 换成 `dest`。
//! 2. `t` 还是汇合局部（包围 if 之后仍被读，或 `dest` 随后被改）→ `dest = expr; t = dest`。真支里的 `t = call(); field = t`
//!    不能丢掉对 `t` 的赋值，否则假支给 `t`、汇合后用 `t` 时真支是未赋值。再读 `dest` 必须没有副作用。
//!
//! 只在定义与写回相邻（中间只有 ABI 占位）时做。不绑字段名或脚本。
//!
//! NOTE(port): C# `ReadReplacer` 的可变 `clean` / `Replaced` 在 Rust 以内部可变性
//! （`Cell`）承载，方法取 `&self`（回调面为 `Fn`，同兄弟文件惯例）；`Walk` 的
//! `ref bool clean` 仍以 `&mut bool` 显式传递。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_resolvers::IInstanceFieldLookup;
use crate::semantics::semantic_substitution::SemanticSubstitution;
use crate::semantics::semantic_value_stability::SemanticValueStability;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_labels::StructuredLabels;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredCopyCoalescePass : IStructuredResugaringPass`。
pub struct StructuredCopyCoalescePass;

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

impl IStructuredResugaringPass for StructuredCopyCoalescePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut reads: HashMap<i32, i32> = HashMap::new();
        Self::count_reads_structured(&body, &mut reads);
        Box::new(Self::rewrite_block(
            &body,
            &mut reads,
            context.field_lookup.as_deref(),
        ))
    }
}

impl StructuredCopyCoalescePass {
    fn rewrite_block(
        block: &StructuredStatement,
        reads: &mut HashMap<i32, i32>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StructuredStatement {
        let rewritten: Vec<StructuredStatement> = block_items(block)
            .iter()
            .map(|statement| Self::rewrite_nested(statement, reads, lookup))
            .collect();
        let flattened_block =
            StructuredBlocks::flatten(&StructuredStatementFactory::block(rewritten));
        let statements = block_items(&flattened_block);
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0usize;
        while index < statements.len() {
            if let Some((rewritten, consumed)) =
                Self::try_coalesce(&statements, index, reads, lookup)
            {
                output.extend(rewritten);
                index = consumed;
            } else {
                output.push(statements[index].clone());
            }
            index += 1;
        }
        StructuredStatementFactory::block(output)
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        reads: &mut HashMap<i32, i32>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, reads, lookup),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, reads, lookup)),
                otherwise: otherwise
                    .as_ref()
                    .map(|other| Box::new(Self::rewrite_block(other, reads, lookup))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, reads, lookup)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, reads, lookup)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::rewrite_block(body, reads, lookup)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let new_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::rewrite_block(body, reads, lookup)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(new_cases),
                    default: Box::new(Self::rewrite_block(default, reads, lookup)),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::rewrite_block(body, reads, lookup)),
                handler: Box::new(Self::rewrite_block(handler, reads, lookup)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn try_coalesce(
        statements: &[StructuredStatement],
        start: usize,
        reads: &mut HashMap<i32, i32>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<(Vec<StructuredStatement>, usize)> {
        let StructuredStatement::Semantic {
            statement: define_sem,
            evidence: define_evidence,
        } = &statements[start]
        else {
            return None;
        };
        let SemanticStatementKind::Assign {
            target: temp,
            value: expr,
        } = &define_sem.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id: temp_id, .. } = &temp.kind else {
            return None;
        };
        let temp_id = *temp_id;
        let copy_at = StructuredContinuation::next_visible(statements, start as i32);
        if copy_at < 0 || copy_at as usize >= statements.len() {
            return None;
        }
        let copy_at = copy_at as usize;
        let StructuredStatement::Semantic {
            statement: assign_sem,
            evidence: assign_evidence,
        } = &statements[copy_at]
        else {
            return None;
        };
        let SemanticStatementKind::Assign {
            target: dest,
            value: copied_value,
        } = &assign_sem.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id: copied_id, .. } = &copied_value.kind else {
            return None;
        };
        if *copied_id != temp_id
            || !Self::is_storage(dest)
            || Self::same_storage(dest, temp)
            || !Self::types_agree(&temp.ty, &dest.ty, lookup)
            || Self::rhs_mutates_dest_address(dest, expr)
        {
            return None;
        }

        // 后面每一处读 t 都能换成 dest（从写回到那里的每条路上 dest 与 t 都没被改过），
        // t 就整个消失；有一处换不了就留下 t = dest。
        let replacer = ReadReplacer::new(temp_id, dest.clone());
        let mut clean = true;
        let tail: Vec<StructuredStatement> = statements[copy_at + 1..].to_vec();
        let replaced_tail = replacer.walk(&tail, &mut clean);
        let can_replace_reads = !Self::partially_rewritten(statements, copy_at, temp_id)
            && reads.get(&temp_id).copied().unwrap_or(0) == replacer.replaced() + 1;
        if !can_replace_reads && !Self::can_reread(dest) {
            return None;
        }

        let mut rewritten: Vec<StructuredStatement> = Vec::new();
        rewritten.push(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: dest.clone(),
                    value: expr.clone(),
                },
                evidence: define_sem.evidence.clone(),
            },
            evidence: define_evidence.clone(),
        });
        for index in start + 1..copy_at {
            rewritten.push(statements[index].clone());
        }

        let mut dest_locals: IndexMap<i32, i32> = IndexMap::new();
        SemanticSubstitution::count_uses_expression(dest, &mut dest_locals);
        if can_replace_reads {
            let replaced_count = replacer.replaced();
            rewritten.extend(replaced_tail);
            reads.insert(temp_id, 0);
            for (local, count) in dest_locals.iter() {
                *reads.entry(*local).or_insert(0) += replaced_count * count;
            }
        } else {
            rewritten.push(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: temp.clone(),
                        value: dest.clone(),
                    },
                    evidence: assign_sem.evidence.clone(),
                },
                evidence: assign_evidence.clone(),
            });
            rewritten.extend(tail);
            let current = reads.get(&temp_id).copied().unwrap_or(0);
            reads.insert(temp_id, current - 1);
            for (local, count) in dest_locals.iter() {
                *reads.entry(*local).or_insert(0) += count;
            }
        }

        Some((rewritten, statements.len() - 1))
    }

    /// C# 赋值先求值左值地址再求值右值：`t = Mutate(ref i); arr[i] = t;` 合并成 `arr[i] = Mutate(ref i);`
    /// 会把右值写进旧下标 `arr[old_i]`！当 dest 含寻址子表达式且 rhs 有写副作用、可能改写寻址所读的变量或内存时禁止合并。
    fn rhs_mutates_dest_address(
        dest: &Arc<SemanticExpression>,
        rhs: &Arc<SemanticExpression>,
    ) -> bool {
        let mut address_roots: Vec<Arc<SemanticExpression>> = Vec::new();
        match &dest.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(rec),
                ..
            } => {
                address_roots.push(rec.clone());
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                address_roots.push(array.clone());
                address_roots.push(index.clone());
                if let Some(second) = second {
                    address_roots.push(second.clone());
                }
                for extra in extra_indices.iter() {
                    address_roots.push(Arc::new(extra.clone()));
                }
            }
            SemanticExpressionKind::Dereference { pointer } => {
                address_roots.push(pointer.clone());
            }
            _ => {}
        }
        if address_roots.is_empty() || !SemanticSubstitution::writes(rhs, false) {
            return false;
        }
        let rhs_statement = SemanticStatement {
            kind: SemanticStatementKind::Expression { value: rhs.clone() },
            evidence: rhs.evidence.clone(),
        };
        for root in &address_roots {
            for node in CoreWalk::all(Some(root)) {
                match &node.kind {
                    SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Dereference { .. } => return true,
                    SemanticExpressionKind::Local { id, .. } => {
                        if StructuredLocalWrites::writes_statement(&rhs_statement, *id) {
                            return true;
                        }
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        let wanted = *index;
                        if StructuredLocalWrites::writes_statement_same(
                            &rhs_statement,
                            &|expr: &SemanticExpression| matches!(&expr.kind, SemanticExpressionKind::Parameter { index, .. } if *index == wanted),
                        ) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// 整体重新赋值之前，`t` 被部分改写（值类型字段写、作为 ref / out 实参交出去）：之后读到的 `t`
    /// 是改过的那颗，仍要靠写回前的定义补齐其余部分，不能把它的定义收进 `dest`。
    fn partially_rewritten(
        statements: &[StructuredStatement],
        copy_at: usize,
        temp_id: i32,
    ) -> bool {
        for statement in &statements[copy_at + 1..] {
            if let StructuredStatement::Semantic { statement: sem, .. } = statement
                && let SemanticStatementKind::Assign { target, .. } = &sem.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == temp_id)
            {
                return false;
            }
            if StructuredLocalWrites::writes(statement, temp_id) {
                return true;
            }
        }
        false
    }

    /// 每个局部被读的次数（赋值目标本身不算读；目标里的接收者 / 下标算）。
    fn count_reads_structured(statement: &StructuredStatement, reads: &mut HashMap<i32, i32>) {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                Self::count_reads_semantic(sem, reads);
            }
            StructuredStatement::Block { .. } => {
                for child in block_items(statement) {
                    Self::count_reads_structured(&child, reads);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::count_reads_expression(condition, reads);
                Self::count_reads_structured(then, reads);
                if let Some(otherwise) = otherwise {
                    Self::count_reads_structured(otherwise, reads);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            }
            | StructuredStatement::DoWhile {
                condition, body, ..
            } => {
                Self::count_reads_expression(condition, reads);
                Self::count_reads_structured(body, reads);
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                extra_initializers,
                extra_iterators,
                ..
            } => {
                Self::count_reads_semantic(initializer, reads);
                // C# 原式只点名 Initializer / Iterator / Condition / Body（附加初值 / 步进不计），照抄。
                let _ = (extra_initializers, extra_iterators);
                Self::count_reads_expression(condition, reads);
                Self::count_reads_semantic(iterator, reads);
                Self::count_reads_structured(body, reads);
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                Self::count_reads_expression(collection, reads);
                Self::count_reads_structured(body, reads);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                Self::count_reads_expression(initializer, reads);
                Self::count_reads_structured(body, reads);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::count_reads_expression(selector, reads);
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::count_reads_structured(body, reads);
                    }
                }
                Self::count_reads_structured(default, reads);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::count_reads_structured(body, reads);
                Self::count_reads_structured(handler, reads);
            }
            _ => {}
        }
    }

    fn count_reads_semantic(statement: &SemanticStatement, reads: &mut HashMap<i32, i32>) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            Self::count_reads_expression(value, reads);
            return;
        }
        for root in CoreWalk::roots(statement) {
            Self::count_reads_expression(&root, reads);
        }
    }

    fn count_reads_expression(expression: &Arc<SemanticExpression>, reads: &mut HashMap<i32, i32>) {
        for item in CoreWalk::all(Some(expression)) {
            if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                *reads.entry(*id).or_insert(0) += 1;
            }
        }
    }

    /// `t` 与 `dest` 是两种值类型（8 字节结构体写进它的枚举首字段）时，`t = dest` 会把枚举当结构体读；
    /// 那不是同一个值的写回，不收。定型未知或同型才收。
    /// 写回里带着一次转换时也不是同一个值：值类型写进引用类型的存储是装箱（Newtonsoft JsonReader.ReadAsInt32 把 int 写进 object 的 `_value`，
    /// 后面的 `new int?(t)` 曾被换成 `new int?(this._value)`，编不过、读到的也是装箱的对象），整数宽度不同、整数与浮点同理。
    fn types_agree(
        temp: &TypeConstraint,
        dest: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        if Self::converts(temp, dest) || Self::reinterprets(temp, dest, lookup) {
            return false;
        }
        if matches!(temp, TypeConstraint::Unknown { .. })
            || matches!(dest, TypeConstraint::Unknown { .. })
        {
            return true;
        }
        let TypeConstraint::ManagedValue { ty: temp_type, .. } = temp else {
            return true;
        };
        if !matches!(
            dest,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
        ) {
            return true;
        }
        match dest {
            TypeConstraint::ManagedValue { ty: dest_type, .. } => {
                TypeKey::same_definition(temp_type, dest_type)
            }
            _ => false,
        }
    }

    /// 整数寄存器赋给值类型的存储（结构体，或按值类型定型的枚举）只是按位重解释：位宽和值类型的大小不一样就截掉了一部分（字节守恒），
    /// 之后对 t 的读不能换成 dest。sa AffectedRangesForAxis.Ranges：64 位拼出来的值赋给 4 字节的 Range 字段，随后的 `t >> 32`
    /// 换成「对 4 字节字段右移 32」，再被求成 0——两个 bool 恒写 0。大小查不到时不当成一致。
    fn reinterprets(
        temp: &TypeConstraint,
        dest: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let TypeConstraint::Integer { width: bits, .. } = temp else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: stored, .. } = dest else {
            return false;
        };
        // NOTE(port): C# `lookup?.UnboxedInstanceSize(stored)` 无上下文声明类型形参；
        // Rust 面为 unboxed_instance_size(owner, context_declaring_type=None)。
        match lookup.and_then(|face| face.unboxed_instance_size(stored, None)) {
            None => true,
            Some(size) => size.wrapping_mul(8) != *bits,
        }
    }

    /// 把 `temp` 赋给 `dest` 要经过一次转换：装箱 / 拆箱、整数换宽度、整数与浮点互转。
    fn converts(temp: &TypeConstraint, dest: &TypeConstraint) -> bool {
        match (temp, dest) {
            (
                TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedValue { .. },
                TypeConstraint::ManagedReference { .. },
            ) => true,
            (
                TypeConstraint::ManagedReference { .. },
                TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedValue { .. },
            ) => true,
            (
                TypeConstraint::Integer { width: left, .. },
                TypeConstraint::Integer { width: right, .. },
            ) => left != right,
            (TypeConstraint::Integer { .. }, TypeConstraint::Float { .. })
            | (TypeConstraint::Float { .. }, TypeConstraint::Integer { .. }) => true,
            (
                TypeConstraint::Float { width: left, .. },
                TypeConstraint::Float { width: right, .. },
            ) => left != right,
            _ => false,
        }
    }

    /// 收成 `dest = expr; t = dest` 时还要再读一次 `dest`。带副作用的接收者或下标会多算一次，不能倒。
    fn can_reread(dest: &SemanticExpression) -> bool {
        match &dest.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_pure_receiver(receiver),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::is_pure_receiver(array)
                    && Self::is_pure_index(index)
                    && second
                        .as_ref()
                        .is_none_or(|second| Self::is_pure_index(second))
            }
            _ => false,
        }
    }

    fn is_pure_receiver(receiver: &SemanticExpression) -> bool {
        match &receiver.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(inner),
                ..
            } => Self::is_pure_receiver(inner),
            _ => false,
        }
    }

    fn is_pure_index(index: &SemanticExpression) -> bool {
        matches!(
            index.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
        )
    }

    fn is_this_receiver(expression: Option<&SemanticExpression>) -> bool {
        match expression {
            None => true,
            Some(expr) => match &expr.kind {
                SemanticExpressionKind::Parameter { name, index } => {
                    name.as_ref() == "this" || *index < 0
                }
                SemanticExpressionKind::Local { preferred_name, .. } => {
                    preferred_name.as_deref() == Some("this")
                }
                _ => false,
            },
        }
    }

    fn is_storage(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Parameter { .. }
        )
    }

    fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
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
                    key: ka,
                    receiver: ra,
                    is_static: sa,
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    is_static: sb,
                },
            ) => {
                ka == kb
                    && sa == sb
                    && (*sa
                        || (Self::is_this_receiver(ra.as_deref())
                            && Self::is_this_receiver(rb.as_deref()))
                        || (ra.is_some()
                            && rb.is_some()
                            && Self::same_storage(
                                ra.as_ref().expect("checked"),
                                rb.as_ref().expect("checked"),
                            )))
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ia,
                    second: sa,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: ab,
                    index: ib,
                    second: sb,
                    ..
                },
            ) => {
                Self::same_storage(aa, ab)
                    && Self::same_storage(ia, ib)
                    && match (sa, sb) {
                        (None, None) => true,
                        (Some(x), Some(y)) => Self::same_storage(x, y),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn replace_expression_static(
        expression: &Arc<SemanticExpression>,
        temp_id: i32,
        dest: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && *id == temp_id
        {
            return dest.clone();
        }
        let mut rebuilt = (**expression).clone();
        // 先从原表达式算出替换结果、再写进 rebuilt（避免在 &mut rebuilt 字段上选边读）。
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let new_receiver = receiver
                    .as_ref()
                    .map(|value| Self::replace_expression_static(value, temp_id, dest));
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|item| {
                        (*Self::replace_expression_static(&Arc::new(item.clone()), temp_id, dest))
                            .clone()
                    })
                    .collect();
                if let SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } = &mut rebuilt.kind
                {
                    *receiver = new_receiver;
                    *arguments = Arc::from(new_arguments);
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left = Self::replace_expression_static(left, temp_id, dest);
                let new_right = Self::replace_expression_static(right, temp_id, dest);
                if let SemanticExpressionKind::Binary { left, right, .. } = &mut rebuilt.kind {
                    *left = new_left;
                    *right = new_right;
                }
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let new_operand = Self::replace_expression_static(operand, temp_id, dest);
                if let SemanticExpressionKind::Unary { operand, .. } = &mut rebuilt.kind {
                    *operand = new_operand;
                }
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let new_receiver = receiver
                    .as_ref()
                    .map(|value| Self::replace_expression_static(value, temp_id, dest));
                if let SemanticExpressionKind::Field { receiver, .. } = &mut rebuilt.kind {
                    *receiver = new_receiver;
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let new_array = Self::replace_expression_static(array, temp_id, dest);
                let new_index = Self::replace_expression_static(index, temp_id, dest);
                let new_second = second
                    .as_ref()
                    .map(|value| Self::replace_expression_static(value, temp_id, dest));
                if let SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    ..
                } = &mut rebuilt.kind
                {
                    *array = new_array;
                    *index = new_index;
                    *second = new_second;
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|item| {
                        (*Self::replace_expression_static(&Arc::new(item.clone()), temp_id, dest))
                            .clone()
                    })
                    .collect();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                    &mut rebuilt.kind
                {
                    *arguments = Arc::from(new_arguments);
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|item| {
                        (*Self::replace_expression_static(&Arc::new(item.clone()), temp_id, dest))
                            .clone()
                    })
                    .collect();
                if let SemanticExpressionKind::NewObject { arguments, .. } = &mut rebuilt.kind {
                    *arguments = Arc::from(new_arguments);
                }
            }
            _ => {}
        }
        Arc::new(rebuilt)
    }
}

/// 按执行顺序走写回之后的语句，把「干净」位置上的 `t` 换成 `dest`。
/// 干净：从写回到这里的每条路上，没有写 `t`、没有可能改 `dest` 的语句。
/// 可能改 `dest`：写同一存储、改了 `dest` 里用到的局部；`dest` 在内存里（字段 / 元素）
/// 时还包括任何可能写内存的语句（调用、存储、分配、yield）；值类型局部做接收者 / 实参的调用。
/// 循环里只要有一处写，整个循环都不换（回边会把写带到读前面）；标签处可能从别处跳进来，不再干净。
struct ReadReplacer {
    temp_id: i32,
    dest: Arc<SemanticExpression>,
    dest_locals: HashSet<i32>,
    replaced: Cell<i32>,
}

impl ReadReplacer {
    fn new(temp_id: i32, dest: Arc<SemanticExpression>) -> Self {
        let dest_locals: HashSet<i32> = CoreWalk::all(Some(&dest))
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        Self {
            temp_id,
            dest,
            dest_locals,
            replaced: Cell::new(0),
        }
    }

    fn replaced(&self) -> i32 {
        self.replaced.get()
    }

    fn walk(
        &self,
        statements: &[StructuredStatement],
        clean: &mut bool,
    ) -> Vec<StructuredStatement> {
        statements
            .iter()
            .map(|statement| self.visit(statement, clean))
            .collect()
    }

    fn walk_block(&self, block: &StructuredStatement, clean: &mut bool) -> StructuredStatement {
        let StructuredStatement::Block { evidence, .. } = block else {
            return self.visit(block, clean);
        };
        StructuredStatement::Block {
            statements: Arc::from(self.walk(&block_items(block), clean)),
            evidence: evidence.clone(),
        }
    }

    fn visit(&self, statement: &StructuredStatement, clean: &mut bool) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: sem,
                evidence,
            } => {
                let next = if *clean {
                    StructuredStatement::Semantic {
                        statement: self.replace_statement(sem),
                        evidence: evidence.clone(),
                    }
                } else {
                    statement.clone()
                };
                *clean &= !self.may_write_statement(sem);
                next
            }
            StructuredStatement::Block { .. } => self.walk_block(statement, clean),
            StructuredStatement::Label { .. } => {
                *clean = false;
                statement.clone()
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let new_condition = if *clean {
                    self.replace_expression(condition)
                } else {
                    condition.clone()
                };
                let after_condition = *clean && !self.may_write_expression(condition);
                let mut then_clean = after_condition;
                let new_then = self.walk_block(then, &mut then_clean);
                let mut else_clean = after_condition;
                let new_otherwise = otherwise
                    .as_ref()
                    .map(|block| Box::new(self.walk_block(block, &mut else_clean)));
                *clean = then_clean && else_clean;
                StructuredStatement::If {
                    condition: new_condition,
                    then: Box::new(new_then),
                    otherwise: new_otherwise,
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let new_selector = if *clean {
                    self.replace_expression(selector)
                } else {
                    selector.clone()
                };
                let after_selector = *clean && !self.may_write_expression(selector);
                let mut all_clean = after_selector;
                let mut new_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
                for item in cases.iter() {
                    match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => {
                            let mut case_clean =
                                after_selector && !StructuredLabels::contains_label(body);
                            let new_body = self.walk_block(body, &mut case_clean);
                            all_clean &= case_clean;
                            new_cases.push(StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(new_body),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            });
                        }
                        other => new_cases.push(other.clone()),
                    }
                }
                let mut default_clean =
                    after_selector && !StructuredLabels::contains_label(default);
                let new_default = self.walk_block(default, &mut default_clean);
                *clean = all_clean && default_clean;
                StructuredStatement::Switch {
                    selector: new_selector,
                    cases: Arc::from(new_cases),
                    default: Box::new(new_default),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Try { .. }
                if *clean
                    && !self.may_write_anywhere(match statement {
                        StructuredStatement::Try { body, .. } => body,
                        _ => unreachable!("Try matched"),
                    })
                    && !StructuredLabels::contains_label(statement) =>
            {
                let StructuredStatement::Try {
                    body,
                    handler,
                    evidence,
                    exception,
                    catch_type,
                    is_finally,
                    catches,
                    finally,
                    is_fault,
                } = statement
                else {
                    unreachable!("Try matched")
                };
                let mut body_clean = true;
                let new_body = self.walk_block(body, &mut body_clean);
                let mut handler_clean = !matches!(
                    exception.as_deref(),
                    Some(SemanticExpression {
                        kind: SemanticExpressionKind::Local { id, .. },
                        ..
                    }) if *id == self.temp_id
                );
                let new_handler = self.walk_block(handler, &mut handler_clean);
                *clean = handler_clean;
                StructuredStatement::Try {
                    body: Box::new(new_body),
                    handler: Box::new(new_handler),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                }
            }
            StructuredStatement::While { .. }
            | StructuredStatement::DoWhile { .. }
            | StructuredStatement::For { .. }
            | StructuredStatement::ForEach { .. }
            | StructuredStatement::Using { .. }
                if *clean
                    && !self.may_write_anywhere(statement)
                    && !StructuredLabels::contains_label(statement) =>
            {
                // 整个循环里没有任何写：每一处读都是写回时的值。
                self.replace_everywhere(statement)
            }
            StructuredStatement::Goto { .. }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. } => statement.clone(),
            _ => {
                *clean = false;
                statement.clone()
            }
        }
    }

    fn replace_everywhere(&self, statement: &StructuredStatement) -> StructuredStatement {
        let mut clean = true;
        match statement {
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: self.replace_expression(condition),
                body: Box::new(self.walk_block(body, &mut clean)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.walk_block(body, &mut clean)),
                condition: self.replace_expression(condition),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: self.replace_statement_assign(initializer),
                condition: self.replace_expression(condition),
                iterator: self.replace_statement_assign(iterator),
                body: Box::new(self.walk_block(body, &mut clean)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: self.replace_expression(collection),
                body: Box::new(self.walk_block(body, &mut clean)),
                evidence: evidence.clone(),
                typed_item: *typed_item,
            },
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => StructuredStatement::Using {
                resource: resource.clone(),
                initializer: self.replace_expression(initializer),
                body: Box::new(self.walk_block(body, &mut clean)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            _ => statement.clone(),
        }
    }

    fn replace_statement_assign(&self, statement: &SemanticStatement) -> SemanticStatement {
        self.replace_statement(statement)
    }

    fn replace_statement(&self, statement: &SemanticStatement) -> SemanticStatement {
        match &statement.kind {
            // 目标以 t 为根（t 本身、值类型 t 的字段）是对 t 的写，不是读：换成 dest 会把写挪到 dest 上。
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        || StructuredCopyCoalescePass::same_storage(&target, &self.dest)
                        || StructuredLocalWrites::is_rooted_at(&target, self.temp_id)
                    {
                        target.clone()
                    } else {
                        self.replace_expression(target)
                    },
                    value: self.replace_expression(value),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: self.replace_expression(value),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(self.replace_expression(value)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: self.replace_expression(value),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(
                        arguments
                            .iter()
                            .map(|item| (*self.replace_expression(&Arc::new(item.clone()))).clone())
                            .collect::<Vec<_>>(),
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn replace_expression(&self, expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let before = self.occurrences(expression);
        if before == 0 {
            return expression.clone();
        }
        let next = StructuredCopyCoalescePass::replace_expression_static(
            expression,
            self.temp_id,
            &self.dest,
        );
        let gained = before - self.occurrences(&next);
        self.replaced.set(self.replaced.get() + gained);
        next
    }

    fn occurrences(&self, expression: &Arc<SemanticExpression>) -> i32 {
        CoreWalk::all(Some(expression))
            .iter()
            .filter(|item| {
                matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == self.temp_id)
            })
            .count() as i32
    }

    fn may_write_expression(&self, expression: &Arc<SemanticExpression>) -> bool {
        self.may_write_statement(&SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: expression.clone(),
            },
            evidence: EvidenceSet::empty(),
        })
    }

    fn may_write_statement(&self, statement: &SemanticStatement) -> bool {
        // 值类型局部的字段写、按 ref / out 交出去，都改写了这颗值（见 StructuredLocalWrites）。
        if StructuredLocalWrites::writes_statement(statement, self.temp_id)
            || self
                .dest_locals
                .iter()
                .any(|local| StructuredLocalWrites::writes_statement(statement, *local))
        {
            return true;
        }
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind
                && (*id == self.temp_id || self.dest_locals.contains(id))
            {
                return true;
            }
            if StructuredCopyCoalescePass::same_storage(target, &self.dest) {
                return true;
            }
        }
        if !matches!(
            self.dest.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return SemanticValueStability::writes_memory(statement);
        }
        // 值类型局部：调用可能原地改它（接收者 / 按引用实参）。
        !matches!(self.dest.ty, TypeConstraint::ManagedReference { .. })
            && CoreWalk::all_statement(statement).iter().any(|item| {
                matches!(item.kind, SemanticExpressionKind::Call { .. })
                    && CoreWalk::all(Some(item))
                        .iter()
                        .skip(1)
                        .any(|inner| StructuredCopyCoalescePass::same_storage(inner, &self.dest))
            })
    }

    fn may_write_anywhere(&self, statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => self.may_write_statement(sem),
            StructuredStatement::Block { .. } => block_items(statement)
                .iter()
                .any(|item| self.may_write_anywhere(item)),
            StructuredStatement::If { condition, then, otherwise, .. } => {
                self.may_write_expression(condition)
                    || self.may_write_anywhere(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| self.may_write_anywhere(otherwise))
            }
            StructuredStatement::While { condition, body, .. }
            | StructuredStatement::DoWhile { condition, body, .. } => {
                self.may_write_expression(condition) || self.may_write_anywhere(body)
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                self.may_write_statement(initializer)
                    || self.may_write_expression(condition)
                    || self.may_write_statement(iterator)
                    || self.may_write_anywhere(body)
            }
            StructuredStatement::ForEach { item, collection, body, .. } => {
                (matches!(
                    item.as_deref(),
                    Some(SemanticExpression {
                        kind: SemanticExpressionKind::Local { id, .. },
                        ..
                    }) if *id == self.temp_id || self.dest_locals.contains(id)
                )) || self.may_write_expression(collection)
                    || self.may_write_anywhere(body)
                    || !matches!(
                        self.dest.kind,
                        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                    )
            }
            StructuredStatement::Using { resource, initializer, body, .. } => {
                (matches!(
                    &resource.kind,
                    SemanticExpressionKind::Local { id, .. } if *id == self.temp_id || self.dest_locals.contains(id)
                )) || self.may_write_expression(initializer)
                    || self.may_write_anywhere(body)
                    || !matches!(
                        self.dest.kind,
                        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                    )
            }
            StructuredStatement::Switch { selector, cases, default, .. } => {
                self.may_write_expression(selector)
                    || cases.iter().any(|item| {
                        matches!(item, StructuredStatement::SwitchCase { body, .. } if self.may_write_anywhere(body))
                    })
                    || self.may_write_anywhere(default)
            }
            StructuredStatement::Try { body, handler, exception, .. } => {
                self.may_write_anywhere(body)
                    || self.may_write_anywhere(handler)
                    || matches!(
                        exception.as_deref(),
                        Some(SemanticExpression {
                            kind: SemanticExpressionKind::Local { id, .. },
                            ..
                        }) if *id == self.temp_id || self.dest_locals.contains(id)
                    )
            }
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. }
            | StructuredStatement::Label { .. } => false,
            _ => true,
        }
    }
}
