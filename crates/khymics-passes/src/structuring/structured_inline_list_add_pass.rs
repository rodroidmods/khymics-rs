//! Port of `Khymics.Decompiler/Structuring/StructuredInlineListAddPass.cs` (729 lines):
//! 内联的 `List<T>.Add` 折回一次调用，补语义层 `CollectionAddFolding` 在块图上没对上的那些。
//! il2cpp（2021.2 起）给 BCL 的 `List<T>.Add` 生成内联版本，就是 BCL 源码
//! `_version++; T[] array = _items; int size = _size; if ((uint)size < (uint)array.Length) { _size = size + 1; array[size] = item; }
//! else AddWithResize(item);`。结构化之后把它们收成 `R.Add(x)`，x 取慢路径的实参。
//! 夹在中间的语句只能是不碰这个 List 的 _items / _size / _version、不调用、只写局部的纯计算，原地留着。
//! 读出来的 items / n / v 在整个方法里只出现在这几句里才收（n 是 `Count` 读时例外，定义按 Count 留着）。
//! 另：已经收成 `R.Add(x)` 的调用前面若还挂着那次内联留下的 `R._version++`（中间只隔着纯计算），一并删掉。
//!
//! NOTE(port): C# `CollectionAddFolding.AddCall(listType, receiver, item, evidence)` 无查找表参数；
//! Rust 侧签名为 `add_call(list_type, receiver, item, evidence, lookup)`，故本趟把
//! `context.field_lookup` 透传给内部的 `block` / `statement` / `try_inline_add` 三个私有辅助。
//! NOTE(port): C# 以引用相等（`ReferenceEquals`）判「未变化」并原样返回原块；Rust 值语义下以结构
//! 相等（`PartialEq`）判、未变化时克隆原块，行为等价。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::collection_add_folding::CollectionAddFolding;
use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredInlineListAddPass : IStructuredResugaringPass`。
pub struct StructuredInlineListAddPass;

/// C# 私有枚举 `Tail`：落出块尾之后去哪。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tail {
    None,
    Return,
    Continue,
}

/// C# 私有记录 `ListRef(Receiver, Alias)`。
#[derive(Clone, Debug)]
struct ListRef {
    receiver: Arc<SemanticExpression>,
    alias: Option<Arc<SemanticExpression>>,
}

impl ListRef {
    /// C# `Matches`。
    fn matches(&self, owner: &SemanticExpression) -> bool {
        StructuralEquality::equal_expression(owner, self.receiver.as_ref())
            || self.alias.as_ref().is_some_and(|alias| {
                matches!(peel(owner).kind, SemanticExpressionKind::Local { id, .. } if Some(id) == local_id(alias.as_ref()))
            })
    }
}

impl IStructuredResugaringPass for StructuredInlineListAddPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);
        Box::new(Self::block(
            &body,
            &counts,
            Tail::Return,
            context.field_lookup.as_deref(),
        ))
    }
}

impl StructuredInlineListAddPass {
    /// C# `Block`。
    fn block(
        block: &StructuredStatement,
        counts: &IndexMap<i32, i32>,
        tail: Tail,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: original,
            evidence: block_evidence,
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = Vec::with_capacity(original.len());
        let mut changed = false;
        let last = StructuredContinuation::previous_visible(original, original.len() as i32);
        for position in 0..original.len() {
            let statement = &original[position];
            let rewritten = Self::statement(
                statement,
                counts,
                if position as i32 == last {
                    tail
                } else {
                    Tail::None
                },
                lookup,
            );
            changed |= rewritten != *statement;
            statements.push(rewritten);
        }

        let mut index: isize = 0;
        while index >= 0 && (index as usize) < statements.len() {
            let mut removed: Option<Vec<i32>> = None;
            let at = index as usize;
            if matches!(statements[at], StructuredStatement::If { .. })
                && let Some((add, folded, trailing, transfer)) = Self::try_inline_add(
                    &statements,
                    at,
                    &statements[at].clone(),
                    counts,
                    tail,
                    lookup,
                )
            {
                statements[at] = add;
                if trailing > 0 {
                    statements.drain(at + 1..at + 1 + trailing);
                }
                if let Some(transfer) = transfer {
                    statements.insert(at + 1, transfer);
                }
                removed = Some(folded);
            } else if let Some(call) = expression_call(&statements[at])
                && let Some(stray) = Self::try_stray_version(&statements, at, call.as_ref(), counts)
            {
                removed = Some(stray);
            }

            if let Some(removed) = removed {
                let mut descending = removed;
                descending.sort_unstable_by(|a, b| b.cmp(a));
                for remove_at in descending {
                    statements.remove(remove_at as usize);
                    index -= 1;
                }
                changed = true;
            }
            index += 1;
        }

        if changed {
            StructuredStatement::Block {
                statements: Arc::from(statements),
                evidence: block_evidence.clone(),
            }
        } else {
            block.clone()
        }
    }

    /// C# `Statement`。
    fn statement(
        statement: &StructuredStatement,
        counts: &IndexMap<i32, i32>,
        tail: Tail,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, counts, tail, lookup),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let then_block = Self::block(then, counts, tail, lookup);
                let else_block = otherwise
                    .as_ref()
                    .map(|otherwise| Self::block(otherwise, counts, tail, lookup));
                if then_block == **then && else_block.as_ref() == otherwise.as_deref() {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(then_block),
                        otherwise: else_block.map(Box::new),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let mapped = Self::block(body, counts, Tail::Continue, lookup);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(mapped),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let mapped = Self::block(body, counts, Tail::Continue, lookup);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::DoWhile {
                        body: Box::new(mapped),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => {
                let mapped = Self::block(body, counts, Tail::Continue, lookup);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(mapped),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    }
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let mapped = Self::block(body, counts, Tail::Continue, lookup);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(mapped),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let mapped = Self::block(body, counts, Tail::None, lookup);
                if mapped == **body {
                    statement.clone()
                } else {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(mapped),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let mapped_cases: Vec<(StructuredStatement, StructuredStatement)> = cases
                    .iter()
                    .map(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return (item.clone(), item.clone());
                        };
                        (item.clone(), Self::block(body, counts, Tail::None, lookup))
                    })
                    .collect();
                let fallback = Self::block(default, counts, Tail::None, lookup);
                let unchanged = fallback == **default
                    && mapped_cases.iter().all(|(original, mapped)| {
                        let StructuredStatement::SwitchCase {
                            body: original_body,
                            ..
                        } = original
                        else {
                            return true;
                        };
                        *mapped == **original_body
                    });
                if unchanged {
                    statement.clone()
                } else {
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(
                            mapped_cases
                                .into_iter()
                                .map(|(original, mapped)| {
                                    let StructuredStatement::SwitchCase {
                                        matches,
                                        evidence: case_evidence,
                                        includes_default,
                                        ..
                                    } = &original
                                    else {
                                        return mapped;
                                    };
                                    StructuredStatement::SwitchCase {
                                        matches: matches.clone(),
                                        body: Box::new(mapped),
                                        evidence: case_evidence.clone(),
                                        includes_default: *includes_default,
                                    }
                                })
                                .collect::<Vec<_>>(),
                        ),
                        default: Box::new(fallback),
                        evidence: evidence.clone(),
                    }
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
            } => {
                let mapped_body = Self::block(body, counts, Tail::None, lookup);
                let mapped_handler = Self::block(handler, counts, Tail::None, lookup);
                if mapped_body == **body && mapped_handler == **handler {
                    statement.clone()
                } else {
                    StructuredStatement::Try {
                        body: Box::new(mapped_body),
                        handler: Box::new(mapped_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    /// C# `TryInlineAdd`：返回（add 语句、要删的下标、尾部语句数、转移语句）。
    fn try_inline_add(
        statements: &[StructuredStatement],
        index: usize,
        conditional: &StructuredStatement,
        counts: &IndexMap<i32, i32>,
        tail: Tail,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<(
        StructuredStatement,
        Vec<i32>,
        usize,
        Option<StructuredStatement>,
    )> {
        let StructuredStatement::If {
            condition: conditional_condition,
            then: conditional_then,
            otherwise: conditional_otherwise,
            evidence: conditional_evidence,
        } = conditional
        else {
            return None;
        };
        let (size_expr, items, slow_when_true) =
            Self::try_capacity_test(conditional_condition.as_ref())?;
        let size_id = local_id(size_expr.as_ref())?;

        let mut transfer: Option<StructuredStatement> = None;
        let mut trailing = 0usize;
        let (slow, fast) = if let Some(otherwise) = conditional_otherwise {
            if slow_when_true {
                ((**conditional_then).clone(), (**otherwise).clone())
            } else {
                ((**otherwise).clone(), (**conditional_then).clone())
            }
        } else {
            // 没有 else：取进来的那一臂以落到块尾那一处的转移收尾，另一臂就是块尾剩下的语句。
            let mut arm = Self::without_transfer(conditional_then, tail);
            let mut rest =
                StructuredStatementFactory::block(statements[index + 1..].iter().cloned());
            if arm.is_none()
                && let Some((then_without, rest_without, shared)) =
                    Self::shared_transfer(conditional_then, &rest)
            {
                arm = Some(then_without);
                rest = rest_without;
                transfer = Some(shared);
            }
            let arm = arm?;
            if block_statements(&rest)
                .iter()
                .any(StructuredContinuation::always_transfers)
            {
                return None;
            }
            trailing = statements.len() - index - 1;
            if slow_when_true {
                (arm, rest)
            } else {
                (rest, arm)
            }
        };

        let sole = Self::sole(&slow)?;
        let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Expression { value: call_expr },
                    ..
                },
            ..
        } = &sole
        else {
            return None;
        };
        let SemanticExpressionKind::Call {
            display_name: resize_name,
            receiver: Some(receiver),
            arguments: resize_args,
            ..
        } = &call_expr.kind
        else {
            return None;
        };
        if resize_name.as_ref() != "AddWithResize" || resize_args.len() != 1 {
            return None;
        }
        let item = resize_args[0].clone();
        let list_type = Self::list_type(receiver.as_ref(), call_expr.as_ref())?;

        // _items 挂在别的局部上：那得是前面从 R 抄出来的副本（下面往前找它的定义）。
        let alias: Option<Arc<SemanticExpression>> = match &peel(items.as_ref()).kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(copy),
                ..
            } if key.name.as_ref() == "_items"
                && !StructuralEquality::equal_expression(copy.as_ref(), receiver.as_ref()) =>
            {
                Some(copy.clone())
            }
            _ => None,
        };
        let alias_id = alias.as_ref().and_then(|alias| local_id(alias.as_ref()));
        let list = ListRef {
            receiver: receiver.clone(),
            alias: alias.clone(),
        };
        if !Self::is_fast_path(&fast, &list, items.as_ref(), size_id) {
            return None;
        }

        // items 是局部时它的定义 `items = R._items` 要在前面；直接读字段时就是 R 自己的 _items。
        let items_local_id = local_id(items.as_ref());
        if items_local_id.is_none() && !Self::is_list_field(items.as_ref(), "_items", &list) {
            return None;
        }

        let mut size_at: i32 = -1;
        let mut items_at: i32 = -1;
        let mut version_at: i32 = -1;
        let mut version_read_at: i32 = -1;
        let mut alias_at: i32 = -1;
        let mut version_local: Option<Arc<SemanticExpression>> = None;
        let mut size_definition: Option<Arc<SemanticExpression>> = None;
        for at in (0..index as i32).rev() {
            let statement = &statements[at as usize];
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            if size_at < 0
                && let Some(size_value) = Self::is_local_assign(statement, size_id)
                && Self::is_size_read(size_value.as_ref(), &list)
            {
                size_at = at;
                size_definition = Some(size_value);
                continue;
            }

            if let Some(items_id) = items_local_id
                && items_at < 0
                && let Some(items_value) = Self::is_local_assign(statement, items_id)
                && Self::is_list_field(items_value.as_ref(), "_items", &list)
            {
                items_at = at;
                continue;
            }

            if version_at < 0
                && let Some(read) = Self::is_version_increment(statement, &list)
            {
                version_at = at;
                version_local = read;
                continue;
            }

            if version_local.is_some()
                && version_read_at < 0
                && let Some(version_id) = version_local
                    .as_ref()
                    .and_then(|local| local_id(local.as_ref()))
                && let Some(version_value) = Self::is_local_assign(statement, version_id)
                && Self::is_list_field(version_value.as_ref(), "_version", &list)
            {
                version_read_at = at;
                continue;
            }

            // 副本 A = R 的定义：比它晚的几句都在只写局部的纯计算里，R 在这之间没变；再往前的不必看了。
            if let Some(alias_id_value) = alias_id
                && let Some(alias_value) = Self::is_local_assign(statement, alias_id_value)
            {
                if StructuralEquality::equal_expression(
                    peel(alias_value.as_ref()),
                    receiver.as_ref(),
                ) {
                    alias_at = at;
                }
                break;
            }

            // 有副本 A 时，A = R 与内联的 Add 之间求实参的几句可以带调用。
            if !(Self::is_interleaved(statement, &list)
                || alias.is_some() && Self::is_argument_work(statement, &list))
                || Self::writes_receiver_local(statement, receiver.as_ref())
                || alias.is_some()
                    && alias_id.is_some_and(|alias_id_value| {
                        Self::is_local_assign(statement, alias_id_value).is_some()
                    })
            {
                break;
            }
        }

        // 没有 else 时快路径在 if 之后：连同那几句一起算出现次数。
        let extent = StructuredStatementFactory::block(
            statements[index..].iter().take(trailing + 1).cloned(),
        );
        let mut pattern: Vec<StructuredStatement> =
            [size_at, items_at, version_at, version_read_at]
                .into_iter()
                .filter(|at| *at >= 0)
                .map(|at| statements[at as usize].clone())
                .collect();
        pattern.push(extent.clone());
        let version_local_id = version_local
            .as_ref()
            .and_then(|local| local_id(local.as_ref()));
        if size_at < 0
            || alias.is_some() && alias_at < 0
            || items_local_id.is_some() && items_at < 0
            || version_local.is_some() && version_read_at < 0
            || items_local_id.is_some_and(|items_id| {
                !Self::only_here(counts, items_id, &statements[items_at as usize], &extent)
            })
            || (version_local.is_some()
                && version_local_id.is_some_and(|version_id| {
                    !Self::only_here(
                        counts,
                        version_id,
                        &statements[version_read_at as usize],
                        &statements[version_at as usize],
                    )
                }))
        {
            return None;
        }

        // n 在这几句之外还有人读：用户代码自己也取了 Count。那句定义按 Count 留着，只收 Add。
        let keep_size = !Self::only_here(counts, size_id, &statements[size_at as usize], &extent);
        if keep_size
            && !matches!(
                peel(size_definition.as_ref()?.as_ref()).kind,
                SemanticExpressionKind::Call { .. }
            )
        {
            return None;
        }

        // 实参里读到要删的 n / items / v（或这个 List 的内部字段）就不是那次 Add 的 item。
        let deleted: [i32; 3] = [
            if keep_size { -1 } else { size_id },
            items_local_id.unwrap_or(-1),
            version_local_id.unwrap_or(-1),
        ];
        if let Some(transfer_stmt) = &transfer {
            let mentioned = StructuredExpressionWalk::count_locals(transfer_stmt);
            if deleted.iter().any(|id| mentioned.contains_key(id)) {
                return None;
            }
        }
        if walk_all(&item).iter().any(|node| {
            (matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if deleted.contains(id)))
                || (matches!(&node.kind,
                    SemanticExpressionKind::Field { key, receiver: Some(owner), .. }
                        if matches!(key.name.as_ref(), "_items" | "_size" | "_version")
                            && list.matches(owner.as_ref())))
        }) {
            return None;
        }

        let mut removed: Vec<i32> = [
            if keep_size { -1 } else { size_at },
            items_at,
            version_at,
            version_read_at,
        ]
        .into_iter()
        .filter(|at| *at >= 0)
        .collect();
        // 副本只在这几句里出现（连同它的定义）时一并删掉；别处还用就留着它的定义。
        if let Some(alias_id_value) = alias_id
            && counts.get(&alias_id_value).copied().unwrap_or(0)
                == pattern
                    .iter()
                    .map(|statement| {
                        StructuredExpressionWalk::count_locals(statement)
                            .get(&alias_id_value)
                            .copied()
                            .unwrap_or(0)
                    })
                    .sum::<i32>()
                    + StructuredExpressionWalk::count_locals(&statements[alias_at as usize])
                        .get(&alias_id_value)
                        .copied()
                        .unwrap_or(0)
        {
            removed.push(alias_at);
        }
        let add = StructuredStatement::Semantic {
            statement: khymics_core::ir::SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: CollectionAddFolding::add_call(
                        &list_type,
                        receiver,
                        &item,
                        conditional_evidence,
                        lookup,
                    ),
                },
                evidence: conditional_evidence.clone(),
            },
            evidence: conditional_evidence.clone(),
        };
        Some((add, removed, trailing, transfer))
    }

    /// C# `TryStrayVersion`。
    fn try_stray_version(
        statements: &[StructuredStatement],
        index: usize,
        call: &SemanticExpression,
        counts: &IndexMap<i32, i32>,
    ) -> Option<Vec<i32>> {
        let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(added),
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        if display_name.as_ref() != "Add" || arguments.len() != 1 {
            return None;
        }
        Self::list_type(added.as_ref(), call)?;
        let receiver = ListRef {
            receiver: added.clone(),
            alias: None,
        };

        for at in (0..index as i32).rev() {
            let statement = &statements[at as usize];
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            if let Some(read) = Self::is_version_increment(statement, &receiver) {
                if read.is_none() {
                    return Some(vec![at]);
                }
                let read = read.unwrap();
                let read_id = local_id(read.as_ref())?;
                for before in (0..at).rev() {
                    if let Some(value) =
                        Self::is_local_assign(&statements[before as usize], read_id)
                        && Self::is_list_field(value.as_ref(), "_version", &receiver)
                        && Self::only_here(counts, read_id, &statements[before as usize], statement)
                    {
                        return Some(vec![before, at]);
                    }
                    if !Self::is_interleaved(&statements[before as usize], &receiver) {
                        return None;
                    }
                }
                return None;
            }

            if !Self::is_interleaved(statement, &receiver) {
                return None;
            }
        }

        None
    }

    /// C# `TryCapacityTest`。
    fn try_capacity_test(
        condition: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, bool)> {
        let mut negated = false;
        let mut current = condition;
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind
            && operator.as_ref() == "!"
        {
            negated = !negated;
            current = operand.as_ref();
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };

        let left_peel = peel(left.as_ref());
        let right_peel = peel(right.as_ref());
        let (size, items, slow): (Arc<SemanticExpression>, Arc<SemanticExpression>, bool) =
            if let SemanticExpressionKind::Local { .. } = left_peel.kind
                && let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(array),
                    ..
                } = &right_peel.kind
                && key.name.as_ref() == "Length"
            {
                let slow = match operator.as_ref() {
                    ">=" => true,
                    "<" => false,
                    _ => return None,
                };
                (
                    Arc::new(left_peel.clone()),
                    Arc::new(peel(array.as_ref()).clone()),
                    slow,
                )
            } else if let SemanticExpressionKind::Local { .. } = right_peel.kind
                && let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(other),
                    ..
                } = &left_peel.kind
                && key.name.as_ref() == "Length"
            {
                let slow = match operator.as_ref() {
                    "<=" => true,
                    ">" => false,
                    _ => return None,
                };
                (
                    Arc::new(right_peel.clone()),
                    Arc::new(peel(other.as_ref()).clone()),
                    slow,
                )
            } else {
                return None;
            };

        Some((size, items, slow != negated))
    }

    /// C# `IsFastPath`。
    fn is_fast_path(
        block: &StructuredStatement,
        receiver: &ListRef,
        items: &SemanticExpression,
        size_id: i32,
    ) -> bool {
        let mut sized = 0;
        let mut slots = 0;
        for statement in block_statements(block) {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }
            // 元素的一段也可能已经折成内联的 setter（`items[n].set_center(v)`，二进制里就是字段写）。
            let (target, value): (Arc<SemanticExpression>, Option<Arc<SemanticExpression>>) =
                if let StructuredStatement::Semantic {
                    statement:
                        khymics_core::ir::SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } = statement
                {
                    (target.clone(), Some(value.clone()))
                } else if let StructuredStatement::Semantic {
                    statement:
                        khymics_core::ir::SemanticStatement {
                            kind: SemanticStatementKind::Expression { value },
                            ..
                        },
                    ..
                } = statement
                    && let SemanticExpressionKind::Call {
                        inlined_accessor: InlinedAccessorKind::Setter,
                        receiver: Some(setter_receiver),
                        ..
                    } = &value.kind
                {
                    (setter_receiver.clone(), None)
                } else {
                    return false;
                };

            if value.as_ref().is_some_and(|value| {
                Self::is_list_field(target.as_ref(), "_size", receiver)
                    && Self::is_increment(value.as_ref(), size_id)
            }) {
                sized += 1;
                continue;
            }

            let root = field_root(target.as_ref());
            if let SemanticExpressionKind::ArrayElement {
                array,
                index: slot,
                second: None,
                ..
            } = &root.kind
                && matches!(peel(slot.as_ref()).kind, SemanticExpressionKind::Local { id, .. } if id == size_id)
                && StructuralEquality::equal_expression(peel(array.as_ref()), items)
            {
                slots += 1;
                continue;
            }

            return false;
        }

        sized == 1 && slots >= 1
    }

    /// C# `IsInterleaved`。
    fn is_interleaved(statement: &StructuredStatement, receiver: &ListRef) -> bool {
        let StructuredStatement::Semantic {
            statement: assign_stmt,
            ..
        } = statement
        else {
            return false;
        };
        let SemanticStatementKind::Assign { target, .. } = &assign_stmt.kind else {
            return false;
        };

        matches!(
            field_root(target.as_ref()).kind,
            SemanticExpressionKind::Local { .. }
        ) && CoreWalk::all_statement(assign_stmt)
            .iter()
            .all(|item| match &item.kind {
                SemanticExpressionKind::Call { .. } => {
                    InlinedAccessorPurity::is_pure_load(item.as_ref())
                }
                SemanticExpressionKind::NewObject { .. } => {
                    matches!(item.ty, TypeConstraint::ManagedValue { .. })
                }
                SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::Unknown { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. } => false,
                SemanticExpressionKind::Field {
                    key,
                    receiver: owner,
                    ..
                } if matches!(key.name.as_ref(), "_items" | "_size" | "_version") => {
                    owner.is_none()
                        || !owner
                            .as_ref()
                            .is_some_and(|owner| receiver.matches(owner.as_ref()))
                }
                _ => true,
            })
    }

    /// C# `IsArgumentWork`。
    fn is_argument_work(statement: &StructuredStatement, receiver: &ListRef) -> bool {
        let StructuredStatement::Semantic {
            statement: assign_stmt,
            ..
        } = statement
        else {
            return false;
        };
        let SemanticStatementKind::Assign { target, .. } = &assign_stmt.kind else {
            return false;
        };

        matches!(
            field_root(target.as_ref()).kind,
            SemanticExpressionKind::Local { .. }
        ) && CoreWalk::all_statement(assign_stmt)
            .iter()
            .all(|item| match &item.kind {
                SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::Unknown { .. }
                | SemanticExpressionKind::RuntimeIntrinsic { .. } => false,
                SemanticExpressionKind::Field {
                    key,
                    receiver: owner,
                    ..
                } if matches!(key.name.as_ref(), "_items" | "_size" | "_version") => {
                    owner.is_none()
                        || !owner
                            .as_ref()
                            .is_some_and(|owner| receiver.matches(owner.as_ref()))
                }
                _ => true,
            })
    }

    /// C# `WritesReceiverLocal`。
    fn writes_receiver_local(
        statement: &StructuredStatement,
        receiver: &SemanticExpression,
    ) -> bool {
        let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, .. },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };

        let root = field_root(target.as_ref());
        let SemanticExpressionKind::Local { id: written_id, .. } = &root.kind else {
            return false;
        };
        walk_all(receiver)
            .iter()
            .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if id == written_id))
    }

    /// C# `IsVersionIncrement`：找到时返回（读到的局部；直接读字段时为 `None`）。
    fn is_version_increment(
        statement: &StructuredStatement,
        receiver: &ListRef,
    ) -> Option<Option<Arc<SemanticExpression>>> {
        let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return None;
        };
        if operator.as_ref() != "+" || !Self::is_list_field(target.as_ref(), "_version", receiver) {
            return None;
        }

        let left_peel = peel(left.as_ref());
        let right_peel = peel(right.as_ref());
        let other = if Self::is_one(left_peel) {
            right_peel
        } else if Self::is_one(right_peel) {
            left_peel
        } else {
            return None;
        };
        match &other.kind {
            SemanticExpressionKind::Local { .. } => Some(Some(Arc::new(other.clone()))),
            _ if Self::is_list_field(other, "_version", receiver) => Some(None),
            _ => None,
        }
    }

    /// C# `IsSizeRead`。
    fn is_size_read(value: &SemanticExpression, receiver: &ListRef) -> bool {
        let peeled = peel(value);
        if let SemanticExpressionKind::Call {
            display_name,
            arguments,
            receiver: Some(owner),
            ..
        } = &peeled.kind
            && arguments.is_empty()
            && matches!(display_name.as_ref(), "get_Count" | "Count")
        {
            return receiver.matches(owner.as_ref());
        }
        Self::is_list_field(peeled, "_size", receiver)
    }

    /// C# `IsIncrement`。
    fn is_increment(value: &SemanticExpression, size_id: i32) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peel(value).kind
        else {
            return false;
        };
        if operator.as_ref() != "+" {
            return false;
        }
        let left_peel = peel(left.as_ref());
        let right_peel = peel(right.as_ref());
        (Self::is_one(left_peel)
            && matches!(right_peel.kind, SemanticExpressionKind::Local { id, .. } if id == size_id))
            || (Self::is_one(right_peel)
                && matches!(left_peel.kind, SemanticExpressionKind::Local { id, .. } if id == size_id))
    }

    fn is_one(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(1)
    }

    /// C# `IsListField`。
    fn is_list_field(expression: &SemanticExpression, name: &str, receiver: &ListRef) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(owner),
            is_static: false,
        } = &peel(expression).kind
        else {
            return false;
        };
        key.name.as_ref() == name && receiver.matches(owner.as_ref())
    }

    /// C# `IsLocalAssign`。
    fn is_local_assign(
        statement: &StructuredStatement,
        id: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        if local_id(target.as_ref()) == Some(id) {
            Some(value.clone())
        } else {
            None
        }
    }

    /// C# `ListType`。
    fn list_type(receiver: &SemanticExpression, call: &SemanticExpression) -> Option<TypeKey> {
        if let TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } = &receiver.ty
            && CollectionAddFolding::is_list(owner)
        {
            return Some(owner.clone());
        }
        if let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
            && CollectionAddFolding::is_list(&method.declaring_type)
        {
            return Some(method.declaring_type.clone());
        }
        None
    }

    /// C# `OnlyHere`。
    fn only_here(
        counts: &IndexMap<i32, i32>,
        id: i32,
        first: &StructuredStatement,
        second: &StructuredStatement,
    ) -> bool {
        counts.get(&id).copied().unwrap_or(0)
            == StructuredExpressionWalk::count_locals(first)
                .get(&id)
                .copied()
                .unwrap_or(0)
                + StructuredExpressionWalk::count_locals(second)
                    .get(&id)
                    .copied()
                    .unwrap_or(0)
    }

    /// C# `WithoutTransfer`。
    fn without_transfer(block: &StructuredStatement, tail: Tail) -> Option<StructuredStatement> {
        let statements = block_statements(block);
        let last = StructuredContinuation::previous_visible(statements, statements.len() as i32);
        if last < 0 {
            return None;
        }
        let last_stmt = &statements[last as usize];
        let is_tail = (tail == Tail::Return
            && matches!(
                last_stmt,
                StructuredStatement::Semantic {
                    statement: khymics_core::ir::SemanticStatement {
                        kind: SemanticStatementKind::Return { value: None },
                        ..
                    },
                    ..
                }
            ))
            || (tail == Tail::Continue
                && matches!(last_stmt, StructuredStatement::Continue { .. }));
        if !is_tail {
            return None;
        }
        Some(StructuredStatementFactory::block(
            statements
                .iter()
                .enumerate()
                .filter(|(at, _)| *at as i32 != last)
                .map(|(_, item)| item.clone()),
        ))
    }

    /// C# `SharedTransfer`。
    fn shared_transfer(
        then: &StructuredStatement,
        rest: &StructuredStatement,
    ) -> Option<(
        StructuredStatement,
        StructuredStatement,
        StructuredStatement,
    )> {
        let then_statements = block_statements(then);
        let rest_statements = block_statements(rest);
        let then_last =
            StructuredContinuation::previous_visible(then_statements, then_statements.len() as i32);
        let rest_last =
            StructuredContinuation::previous_visible(rest_statements, rest_statements.len() as i32);
        if then_last < 0 || rest_last < 0 {
            return None;
        }
        let rest_last_stmt = &rest_statements[rest_last as usize];
        if !matches!(
            rest_last_stmt,
            StructuredStatement::Break { .. }
                | StructuredStatement::Continue { .. }
                | StructuredStatement::Semantic {
                    statement: khymics_core::ir::SemanticStatement {
                        kind: SemanticStatementKind::Return { .. },
                        ..
                    },
                    ..
                }
        ) || !StructuralEquality::equal_structured(
            &then_statements[then_last as usize],
            rest_last_stmt,
        ) {
            return None;
        }
        Some((
            StructuredStatementFactory::block(
                then_statements
                    .iter()
                    .enumerate()
                    .filter(|(at, _)| *at as i32 != then_last)
                    .map(|(_, item)| item.clone()),
            ),
            StructuredStatementFactory::block(
                rest_statements[..rest_last as usize].iter().cloned(),
            ),
            rest_last_stmt.clone(),
        ))
    }

    /// C# `Sole`。
    fn sole(block: &StructuredStatement) -> Option<StructuredStatement> {
        let mut found: Option<StructuredStatement> = None;
        for statement in block_statements(block) {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(statement.clone());
        }
        found
    }
}

/// C# `Peel`：剥掉宽度转换 / `cast`。
fn peel(expression: &SemanticExpression) -> &SemanticExpression {
    let mut current = expression;
    while let SemanticExpressionKind::Unary { operator, operand } = &current.kind
        && matches!(
            operator.as_ref(),
            "truncate" | "zero_extend" | "sign_extend" | "cast"
        )
    {
        current = operand.as_ref();
    }
    current
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// 一句表达式语句里的调用表达式（C# 模式 `Expression { Value: Call call }`）。
fn expression_call(statement: &StructuredStatement) -> Option<Arc<SemanticExpression>> {
    let StructuredStatement::Semantic {
        statement:
            khymics_core::ir::SemanticStatement {
                kind: SemanticStatementKind::Expression { value },
                ..
            },
        ..
    } = statement
    else {
        return None;
    };
    if matches!(value.kind, SemanticExpressionKind::Call { .. }) {
        Some(value.clone())
    } else {
        None
    }
}

/// 沿字段接收者链走到根（C# 各处 `while (root is Field { Receiver: { } owner }) root = owner;`）。
fn field_root(expression: &SemanticExpression) -> &SemanticExpression {
    let mut current = expression;
    while let SemanticExpressionKind::Field {
        receiver: Some(owner),
        ..
    } = &current.kind
    {
        current = owner.as_ref();
    }
    current
}

fn walk_all(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    let arc = Arc::new(expression.clone());
    CoreWalk::all(Some(&arc))
}
