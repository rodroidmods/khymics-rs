//! Port of `Khymics.Decompiler/Semantics/CallResultClobberFolding.cs`.
//!
//! NOTE(port): `HfaReturnUseFolding.{Predecessors,NextLocalId,TryUniqueSuccessor}`
//! are not ported in F6 yet, so faithful local copies live at the bottom.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

#[derive(Clone, Debug)]
pub struct CallResultClobberFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把被丢弃的 float/double 调用与随后读返回寄存器的 clobber 绑回一次求值。
pub struct CallResultClobberFolding;

type ExprRef = Arc<SemanticExpression>;
type Local = SemanticExpression;

impl CallResultClobberFolding {
    pub fn apply(method: SemanticMethod, declared_only: bool) -> CallResultClobberFoldingResult {
        if khymics_frontend::disasm::call_abi::is_arm32() {
            return CallResultClobberFoldingResult { method, folded: 0 };
        }
        let float_used = Self::float_used_locals(&method);

        // 阶段一：找"丢弃的调用 + 紧随其后的 clobber"，决定这次返回要绑到哪颗局部（整方法生效）。
        let mut bind_at: IndexMap<i32, IndexMap<usize, Local>> = IndexMap::new();
        let mut drop_at: IndexSet<(i32, usize)> = IndexSet::new();
        let mut bound: IndexMap<i32, Local> = IndexMap::new();
        let mut inline_at: IndexMap<(i32, usize), Local> = IndexMap::new();
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = Self::predecessors(&method);
        let mut next_local = Self::next_local_id(&method);
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let Some(call) = Self::try_discarded_call(statement) else {
                    continue;
                };
                let declared = Self::declared_float_return(&call);
                let mut clobber_at: i32 = -1;
                let mut local: Local = SemanticExpression::local(
                    -1,
                    None,
                    TypeConstraint::unknown(khymics_core::evidence::EvidenceSet::empty()),
                    khymics_core::evidence::EvidenceSet::empty(),
                );
                let mut inline: Vec<(i32, usize)> = Vec::new();
                if let Some(declared_ty) = &declared {
                    let found = Self::try_find_return_register_clobber(
                        &block.statements,
                        index + 1,
                        &mut clobber_at,
                        &mut local,
                    );
                    let _ = declared_ty;
                    inline = Self::inline_return_reads(block, index + 1, &blocks, &predecessors);
                    if !found {
                        if inline.is_empty() {
                            continue;
                        }
                        local = SemanticExpression::local(
                            next_local,
                            None,
                            declared.clone().unwrap(),
                            call.evidence.clone(),
                        );
                        next_local += 1;
                    }
                } else if declared_only
                    || !Self::try_find_float_clobber(
                        &block.statements,
                        index + 1,
                        &float_used,
                        &mut clobber_at,
                        &mut local,
                    )
                {
                    continue;
                }
                let SemanticExpressionKind::Local { id: local_id, .. } = &local.kind else {
                    continue;
                };
                if bound.contains_key(local_id) {
                    continue;
                }
                // 类型：lane 0 读的类型优先；没有时按"标量浮点返回多半是 double"猜 64 位。
                let lane_read_type = Self::lane_zero_read_type(&method, *local_id);
                let typed = if let Some(declared_ty) = &declared {
                    Self::with_local_type(&local, declared_ty.clone())
                } else if let Some(narrowed) = &lane_read_type {
                    Self::with_local_type(&local, narrowed.clone())
                } else if matches!(local.ty, TypeConstraint::Float { .. }) {
                    local.clone()
                } else {
                    Self::with_local_type(
                        &local,
                        TypeConstraint::Float {
                            width: 64,
                            evidence: local.evidence.clone(),
                        },
                    )
                };
                bind_at
                    .entry(block.id)
                    .or_default()
                    .insert(index, typed.clone());
                if clobber_at >= 0 {
                    drop_at.insert((block.id, clobber_at as usize));
                }
                bound.insert(*local_id, typed.clone());
                for site in inline {
                    inline_at.insert(site, typed.clone());
                }
            }
        }

        if bound.is_empty() {
            return Self::fold_joined_inline_return_reads(method);
        }

        // 阶段二：绑定 + 删 clobber + 把这次返回的 lane 0 读换成那颗局部。
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if drop_at.contains(&(block.id, index)) {
                    changed = true;
                    continue;
                }
                if let Some(per_block) = bind_at.get(&block.id)
                    && let Some(typed) = per_block.get(&index)
                    && let Some(call) = Self::try_discarded_call(statement)
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(typed.clone()),
                            value: call,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(Self::clobber_unknown(target, &statement.evidence)),
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    folded += 1;
                    changed = true;
                    continue;
                }
                let mut replaced = Self::lane_zero_reads_statement(statement, &bound);
                if let Some(returned) = inline_at.get(&(block.id, index)) {
                    replaced =
                        SemanticExpressionMap::map_statement(&replaced, &|expression: ExprRef| {
                            if Self::is_inline_return_register(&expression) {
                                Arc::new(returned.clone())
                            } else {
                                expression
                            }
                        });
                }
                if replaced != *statement {
                    statements.push(replaced);
                    folded += 1;
                    changed = true;
                    continue;
                }
                statements.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        let single_result = if folded == 0 {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let joined = Self::fold_joined_inline_return_reads(single_result);
        CallResultClobberFoldingResult {
            method: joined.method,
            folded: folded + joined.folded,
        }
    }

    fn clobber_unknown(
        stale: &SemanticExpression,
        evidence: &khymics_core::evidence::EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::Unknown {
                reason: Arc::from("调用破坏了 caller-saved 寄存器 x0"),
                address: None,
            },
            ty: stale.ty.clone(),
            evidence: evidence.clone(),
        }
    }

    fn with_local_type(local: &SemanticExpression, ty: TypeConstraint) -> Local {
        let mut typed = local.clone();
        typed.ty = ty;
        typed
    }

    /// 多前驱汇合块开头读到内联 `v0` 占位：各前驱尾的声明浮点丢弃调用写进同一汇合局部。
    fn fold_joined_inline_return_reads(method: SemanticMethod) -> CallResultClobberFoldingResult {
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = Self::predecessors(&method);
        let mut next_local = Self::next_local_id(&method);
        let mut bind_at: IndexMap<(i32, usize), Local> = IndexMap::new();
        let mut inline_at: IndexMap<(i32, usize), Local> = IndexMap::new();

        for join in &method.blocks {
            let Some(incoming) = predecessors.get(&join.id) else {
                continue;
            };
            if incoming.len() < 2 {
                continue;
            }
            let mut reads: Vec<usize> = Vec::new();
            for (index, statement) in join.statements.iter().enumerate() {
                let nodes = SemanticExpressionWalk::all_statement(statement);
                let calls = nodes.iter().filter(|n| Self::may_call(n)).count();
                let top_ok = calls == 0
                    || (calls == 1
                        && Self::top_level_call(statement).is_some_and(|top| Self::may_call(&top)));
                if top_ok && nodes.iter().any(|n| Self::is_inline_return_register(n)) {
                    reads.push(index);
                }
                if calls > 0 {
                    break;
                }
            }
            if reads.is_empty() {
                continue;
            }
            let mut sources: Vec<(i32, usize, TypeConstraint)> = Vec::new();
            let mut agreed_type: Option<TypeConstraint> = None;
            let mut ok = true;
            let mut distinct_preds: Vec<i32> = Vec::new();
            for pred in incoming {
                if !distinct_preds.contains(pred) {
                    distinct_preds.push(*pred);
                }
            }
            for pred_id in distinct_preds {
                let Some(found) = Self::find_trailing_float_call(pred_id, &blocks, &predecessors)
                else {
                    ok = false;
                    break;
                };
                if bind_at.contains_key(&(found.0, found.1)) {
                    ok = false;
                    break;
                }
                match &agreed_type {
                    None => agreed_type = Some(found.2.clone()),
                    Some(agreed) => {
                        if !khymics_core::ir::TypeConstraintShape::same(
                            Some(agreed),
                            Some(&found.2),
                        ) {
                            ok = false;
                            break;
                        }
                    }
                }
                sources.push(found);
            }
            if !ok || agreed_type.is_none() || sources.len() < 2 {
                continue;
            }
            let joined_local = SemanticExpression::local(
                next_local,
                None,
                agreed_type.unwrap(),
                join.statements[reads[0]].evidence.clone(),
            );
            next_local += 1;
            for (src_block, src_index, _) in &sources {
                bind_at.insert((*src_block, *src_index), joined_local.clone());
            }
            for read_index in &reads {
                inline_at.insert((join.id, *read_index), joined_local.clone());
            }
        }

        if bind_at.is_empty() {
            return CallResultClobberFoldingResult { method, folded: 0 };
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some(bound_local) = bind_at.get(&(block.id, index)).cloned()
                    && let Some(call) = Self::try_discarded_call(statement)
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(bound_local),
                            value: call,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    {
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: Arc::new(Self::clobber_unknown(target, &statement.evidence)),
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    folded += 1;
                    changed = true;
                    continue;
                }
                if let Some(replacement) = inline_at.get(&(block.id, index)) {
                    let replaced =
                        SemanticExpressionMap::map_statement(statement, &|expression: ExprRef| {
                            if Self::is_inline_return_register(&expression) {
                                Arc::new(replacement.clone())
                            } else {
                                expression
                            }
                        });
                    if replaced != *statement {
                        statements.push(replaced);
                        folded += 1;
                        changed = true;
                        continue;
                    }
                }
                statements.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded == 0 {
            CallResultClobberFoldingResult { method, folded: 0 }
        } else {
            CallResultClobberFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn find_trailing_float_call(
        start_block_id: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Option<(i32, usize, TypeConstraint)> {
        let mut current_id = start_block_id;
        let mut seen: IndexSet<i32> = IndexSet::new();
        for _depth in 0..4 {
            if !seen.insert(current_id) {
                return None;
            }
            let block = blocks.get(&current_id)?;
            for index in (0..block.statements.len()).rev() {
                let statement = &block.statements[index];
                if matches!(statement.kind, SemanticStatementKind::Branch { .. }) {
                    continue;
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&value.kind, SemanticExpressionKind::Unknown { reason, .. } if Self::is_caller_saved_clobber_reason(reason))
                {
                    continue;
                }
                if let Some(call) = Self::try_discarded_call(statement)
                    && let Some(float_type) = Self::declared_float_return(&call)
                {
                    return Some((block.id, index, float_type));
                }
                if SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|n| Self::may_call(n))
                {
                    return None;
                }
            }
            let above = predecessors.get(&current_id)?;
            if above.len() != 1 {
                return None;
            }
            current_id = above[0];
        }
        None
    }

    /// 这颗 clobber 局部被按 lane 0 读时的读类型。
    fn lane_zero_read_type(method: &SemanticMethod, local_id: i32) -> Option<TypeConstraint> {
        for expression in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                && SemanticConstants::try_int64(&arguments[1]) == Some(0)
                && matches!(&expression.ty, TypeConstraint::Float { width: 32, .. })
            {
                return Some(expression.ty.clone());
            }
        }
        None
    }

    /// `load.compound_part(clobber, 0)` → 绑定后的局部本身（没改就返回原对象）。
    fn lane_zero_reads_statement(
        statement: &SemanticStatement,
        bound: &IndexMap<i32, Local>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let next = Self::lane_zero_reads(value, bound);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: next,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let next = Self::lane_zero_reads(value, bound);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: next },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let next = Self::lane_zero_reads(value, bound);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value: Some(next) },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let next = Self::lane_zero_reads(value, bound);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: next,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let next = Self::lane_zero_reads(condition, bound);
                if Arc::ptr_eq(&next, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: next,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let next_arguments = Self::rewrite_all(arguments, bound);
                if Arc::ptr_eq(&next_arguments, arguments) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: next_arguments,
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        expressions: &Arc<[SemanticExpression]>,
        bound: &IndexMap<i32, Local>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, expression) in expressions.iter().enumerate() {
            let arc = Arc::new(expression.clone());
            let next = Self::lane_zero_reads(&arc, bound);
            if !Arc::ptr_eq(&next, &arc) {
                let builder = builder.get_or_insert_with(|| expressions.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder
            .map(Arc::from)
            .unwrap_or_else(|| expressions.clone())
    }

    fn lane_zero_reads(expression: &ExprRef, bound: &IndexMap<i32, Local>) -> ExprRef {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && SemanticConstants::try_int64(&arguments[1]) == Some(0)
            && let Some(replacement) = bound.get(id)
        {
            return Arc::new(replacement.clone());
        }
        // 只在子表达式真的变了的时候重建。
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let next_left = Self::lane_zero_reads(left, bound);
                let next_right = Self::lane_zero_reads(right, bound);
                if Arc::ptr_eq(&next_left, left) && Arc::ptr_eq(&next_right, right) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: next_left,
                            right: next_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let next = Self::lane_zero_reads(operand, bound);
                if Arc::ptr_eq(&next, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: next,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Call { .. } => {
                let SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } = &expression.kind
                else {
                    unreachable!()
                };
                let next_receiver = receiver.as_ref().map(|r| Self::lane_zero_reads(r, bound));
                let next_arguments = Self::rewrite_all(arguments, bound);
                let receiver_unchanged = match (&next_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if receiver_unchanged && Arc::ptr_eq(&next_arguments, arguments) {
                    expression.clone()
                } else {
                    Self::with_call_children(expression, next_receiver, next_arguments)
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let next = Self::lane_zero_reads(receiver, bound);
                if Arc::ptr_eq(&next, receiver) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(next),
                            is_static: *is_static,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let next_arguments = Self::rewrite_all(arguments, bound);
                if Arc::ptr_eq(&next_arguments, arguments) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: next_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => {
                let next_arguments = Self::rewrite_all(arguments, bound);
                if Arc::ptr_eq(&next_arguments, arguments) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: next_arguments,
                            access: access.clone(),
                            is_slot_address: *is_slot_address,
                            access_width: *access_width,
                            structure_return: structure_return.clone(),
                            calls_resolved_method: *calls_resolved_method,
                            float_registers: float_registers.clone(),
                            argument_registers: argument_registers.clone(),
                            usage_method: usage_method.clone(),
                            usage_field: usage_field.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let next_array = Self::lane_zero_reads(array, bound);
                let next_index = Self::lane_zero_reads(index, bound);
                let next_second = second.as_ref().map(|s| Self::lane_zero_reads(s, bound));
                let second_unchanged = match (&next_second, second) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if Arc::ptr_eq(&next_array, array)
                    && Arc::ptr_eq(&next_index, index)
                    && second_unchanged
                {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: next_array,
                            index: next_index,
                            second: next_second,
                            extra_indices: extra_indices.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        }
    }

    fn try_discarded_call(statement: &SemanticStatement) -> Option<ExprRef> {
        // 调用类型未知时按 x0 收了结果，后来解出来声明返回 float：x0 这时是被破坏的。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { preferred_name, .. } = &target.kind
            && preferred_name.as_deref() == Some("x0")
            && !matches!(target.ty, TypeConstraint::Float { .. })
            && Self::is_call_like(value)
            && Self::declared_float_return(value).is_some()
        {
            return Some(value.clone());
        }
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        if !Self::is_call_like(value) || !Self::could_return_float(&value.ty) {
            return None;
        }
        Some(value.clone())
    }

    fn try_find_float_clobber(
        statements: &[SemanticStatement],
        start: usize,
        float_used: &IndexSet<i32>,
        index: &mut i32,
        local: &mut Local,
    ) -> bool {
        *index = -1;
        for (i, statement) in statements.iter().enumerate().skip(start) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return false;
            };
            let (
                SemanticExpressionKind::Local { id, .. },
                SemanticExpressionKind::Unknown { reason, .. },
            ) = (&target.kind, &value.kind)
            else {
                return false;
            };
            if !Self::is_caller_saved_clobber_reason(reason) {
                return false;
            }
            if !float_used.contains(id) {
                continue;
            }
            *index = i as i32;
            *local = (**target).clone();
            return true;
        }
        false
    }

    /// 解析出的方法声明返回 float / double 时那个浮点类型。
    fn declared_float_return(call: &SemanticExpression) -> Option<TypeConstraint> {
        match &call.ty {
            TypeConstraint::Float { width: 32 | 64, .. } => Some(call.ty.clone()),
            TypeConstraint::ManagedValue { ty, evidence }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Single" =>
            {
                Some(TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                })
            }
            TypeConstraint::ManagedValue { ty, evidence }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Double" =>
            {
                Some(TypeConstraint::Float {
                    width: 64,
                    evidence: evidence.clone(),
                })
            }
            _ => None,
        }
    }

    /// 紧跟调用的那串 caller-saved clobber 里定义 v0 的那一句。
    fn try_find_return_register_clobber(
        statements: &[SemanticStatement],
        start: usize,
        index: &mut i32,
        local: &mut Local,
    ) -> bool {
        *index = -1;
        for (i, statement) in statements.iter().enumerate().skip(start) {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return false;
            };
            let SemanticExpressionKind::Unknown { reason, .. } = &value.kind else {
                return false;
            };
            if !Self::is_caller_saved_clobber_reason(reason)
                || !matches!(target.kind, SemanticExpressionKind::Local { .. })
            {
                return false;
            }
            if reason.ends_with(" v0") {
                *index = i as i32;
                *local = (**target).clone();
                return true;
            }
        }
        false
    }

    fn is_inline_return_register(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Unknown { reason, .. }
            if Self::is_caller_saved_clobber_reason(reason) && reason.ends_with(" v0"))
    }

    /// 调用之后、下一次可能的调用之前，沿同块与唯一后继读到内联 v0 占位的语句。
    fn inline_return_reads(
        start: &SemanticBlock,
        from: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Vec<(i32, usize)> {
        let mut reads: Vec<(i32, usize)> = Vec::new();
        let mut block = start.clone();
        let mut index = from;
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut run = true;
        while seen.insert(block.id) {
            while index < block.statements.len() {
                let statement = &block.statements[index];
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&value.kind, SemanticExpressionKind::Unknown { reason, .. } if Self::is_caller_saved_clobber_reason(reason))
                {
                    if run {
                        index += 1;
                        continue;
                    }
                    return reads;
                }
                run = false;
                let nodes = SemanticExpressionWalk::all_statement(statement);
                let calls = nodes.iter().filter(|n| Self::may_call(n)).count();
                let top_ok = calls == 0
                    || (calls == 1
                        && Self::top_level_call(statement).is_some_and(|top| Self::may_call(&top)));
                if top_ok && nodes.iter().any(|n| Self::is_inline_return_register(n)) {
                    reads.push((block.id, index));
                }
                if calls > 0 {
                    return reads;
                }
                index += 1;
            }
            let Some(next) = Self::try_unique_successor(&block, blocks, predecessors) else {
                break;
            };
            block = blocks[&next].clone();
            index = 0;
            run = false;
        }
        reads
    }

    /// 机器上可能是一次调用的节点（内联 getter 只是一次字段读）。
    fn may_call(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Call {
                inlined_accessor, ..
            } => *inlined_accessor != InlinedAccessorKind::Getter,
            SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::Lambda { .. }
            | SemanticExpressionKind::Await { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                !name.starts_with("load.")
                    && !matches!(
                        name.as_ref(),
                        "ssa.select" | "cselect" | "Default" | "abi.return_cast"
                    )
            }
            _ => false,
        }
    }

    fn top_level_call(statement: &SemanticStatement) -> Option<ExprRef> {
        let top = match &statement.kind {
            SemanticStatementKind::Expression { value } => value.clone(),
            SemanticStatementKind::Assign { value, .. } => value.clone(),
            SemanticStatementKind::Return { value: Some(value) } => value.clone(),
            _ => return None,
        };
        if Self::is_call_like(&top) {
            Some(top)
        } else {
            None
        }
    }

    fn is_call_like(value: &SemanticExpression) -> bool {
        matches!(value.kind, SemanticExpressionKind::Call { .. })
            || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "call.unknown" | "call.indirect"))
    }

    /// 已知整数/引用/非 System 值类型返回不会走 v0 标量。void 更不能当成返回值。
    fn could_return_float(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Unknown { .. }
                | TypeConstraint::Conflict { .. }
                | TypeConstraint::Float { .. }
        ) || matches!(ty, TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System"
                    && matches!(ty.name.as_ref(), "Single" | "Double" | "Decimal"))
    }

    fn is_caller_saved_clobber_reason(reason: &Arc<str>) -> bool {
        reason.starts_with("调用破坏了 caller-saved")
    }

    fn float_used_locals(method: &SemanticMethod) -> IndexSet<i32> {
        let mut ids: IndexSet<i32> = IndexSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    Self::visit(target, &mut ids);
                    Self::visit(value, &mut ids);
                }
                SemanticStatementKind::Expression { value } => Self::visit(value, &mut ids),
                SemanticStatementKind::Return { value: Some(value) } => {
                    Self::visit(value, &mut ids)
                }
                SemanticStatementKind::Throw { value, .. } => Self::visit(value, &mut ids),
                SemanticStatementKind::ConditionalBranch { condition, .. } => {
                    Self::visit(condition, &mut ids)
                }
                SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                    for argument in arguments.iter() {
                        Self::visit(&Arc::new(argument.clone()), &mut ids);
                    }
                }
                SemanticStatementKind::IndirectBranch { target } => Self::visit(target, &mut ids),
                _ => {}
            }
        }
        ids
    }

    fn visit(expression: &ExprRef, ids: &mut IndexSet<i32>) {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") => {
                Self::add_local(left, ids);
                Self::add_local(right, ids);
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "float_convert" =>
            {
                Self::add_local(operand, ids);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(0) =>
            {
                Self::add_local(&Arc::new(arguments[0].clone()), ids);
            }
            _ => {}
        }
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::visit(receiver, ids);
                }
                for (index, argument) in arguments.iter().enumerate() {
                    // 当 float / double 形参传出去也是当浮点用。
                    if !parameter_types.is_empty()
                        && index < parameter_types.len()
                        && matches!(parameter_types[index], TypeConstraint::Float { .. })
                    {
                        Self::add_local(&Arc::new(argument.clone()), ids);
                    }
                    Self::visit(&Arc::new(argument.clone()), ids);
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                Self::visit(receiver, ids);
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::visit(left, ids);
                Self::visit(right, ids);
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::visit(operand, ids),
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::visit(&Arc::new(argument.clone()), ids);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::visit(&Arc::new(argument.clone()), ids);
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::visit(array, ids);
                Self::visit(index, ids);
                if let Some(trailing) = second {
                    Self::visit(trailing, ids);
                }
            }
            SemanticExpressionKind::Await { expression } => Self::visit(expression, ids),
            _ => {
                // NewArray operands are visited through `operands()` in C#; the
                // Rust kind carries lengths/elements separately.
                if let SemanticExpressionKind::NewArray { .. } = &expression.kind {
                    for operand in expression.operands() {
                        Self::visit(&operand, ids);
                    }
                }
            }
        }
    }

    fn add_local(expression: &Arc<SemanticExpression>, ids: &mut IndexSet<i32>) {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            ids.insert(*id);
        }
    }

    fn with_call_children(
        expression: &ExprRef,
        receiver: Option<ExprRef>,
        arguments: Arc<[SemanticExpression]>,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver,
                arguments,
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    // ---- HfaReturnUseFolding helpers (not ported in F6 yet) -----------------

    fn predecessors(method: &SemanticMethod) -> IndexMap<i32, Vec<i32>> {
        super::semantic_flow::SemanticFlow::predecessors(method, true, None)
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .map(|max| max + 1)
            .unwrap_or(0)
    }

    fn try_unique_successor(
        block: &SemanticBlock,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Option<i32> {
        let target = match block.statements.last().map(|s| &s.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => *target_block,
            Some(SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            }) if Self::is_dead_end(*true_block, blocks)
                != Self::is_dead_end(*false_block, blocks) =>
            {
                if Self::is_dead_end(*true_block, blocks) {
                    *false_block
                } else {
                    *true_block
                }
            }
            _ => return None,
        };
        if !blocks.contains_key(&target) {
            return None;
        }
        let incoming = predecessors.get(&target)?;
        if incoming.len() != 1 || incoming[0] != block.id {
            return None;
        }
        Some(target)
    }

    /// 沿无条件跳转最多走几步就撞上 throw 的死胡同。
    fn is_dead_end(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        let mut current = block_id;
        for _hop in 0..4 {
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            if block.statements.is_empty() {
                return false;
            }
            match &block.statements.last().unwrap().kind {
                SemanticStatementKind::Throw { .. } => return true,
                SemanticStatementKind::Branch { target_block } => current = *target_block,
                _ => return false,
            }
        }
        false
    }
}
