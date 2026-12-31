//! Port of `Khymics.Decompiler/Structuring/StructuredValuePropertyWritePass.cs` (239 lines):
//! 写值类型属性的成员收成读出、改成员、写回（连着写同一个属性的几句收在一起）。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreMap, SemanticExpressionWalk as CoreWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::callee_outlining_facts::ICalleeOutliningFacts;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredValuePropertyWritePass : IStructuredResugaringPass`。
pub struct StructuredValuePropertyWritePass {
    callees: Option<Arc<dyn ICalleeOutliningFacts>>,
}

impl Default for StructuredValuePropertyWritePass {
    fn default() -> Self {
        Self { callees: None }
    }
}

impl StructuredValuePropertyWritePass {
    pub fn new() -> Self {
        Self::default()
    }

    /// NOTE(port): C# 从 `context.Callees` 取事实面；Rust 装配点亦可经此槽位传入
    /// （槽位缺失时回落到 `context.callees`）。
    pub fn with_lookups(mut self, callees: Option<Arc<dyn ICalleeOutliningFacts>>) -> Self {
        self.callees = callees;
        self
    }
}

impl IStructuredResugaringPass for StructuredValuePropertyWritePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let facts = self.callees.clone().or_else(|| context.callees.clone());
        let Some(facts) = facts else {
            return body;
        };
        let has_candidate = StructuredExpressionWalk::all(&body).iter().any(|expression| {
            matches!(&expression.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. } if matches!(receiver.kind, SemanticExpressionKind::Call { .. } | SemanticExpressionKind::Field { .. }))
                || matches!(&expression.kind, SemanticExpressionKind::ArrayElement { array, .. } if matches!(array.kind, SemanticExpressionKind::Field { .. }))
        });
        if !has_candidate {
            return body;
        }
        let caller = context.semantic.method.clone();
        let next = Cell::new(
            super::structured_local_numbering::StructuredLocalNumbering::next_outer_id(
                StructuredExpressionWalk::all(&body)
                    .iter()
                    .filter_map(|node| {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            Some(*id)
                        } else {
                            None
                        }
                    })
                    .chain(
                        super::semantic_local_collector::SemanticLocalCollector::collect(
                            &context.semantic,
                        )
                        .into_iter(),
                    ),
            ),
        );
        Box::new(block_pass(&body, &caller, facts.as_ref(), &next))
    }
}

fn semantic_stmt(statement: SemanticStatement, evidence: &EvidenceSet) -> StructuredStatement {
    StructuredStatement::Semantic {
        statement,
        evidence: evidence.clone(),
    }
}

fn local_expr(id: i32, ty: TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Local {
            id,
            preferred_name: None,
            ssa_identity: 0,
        },
        ty,
        evidence.clone(),
    ))
}

/// C# `Block`。
fn block_pass(
    block: &StructuredStatement,
    caller: &MethodKey,
    facts: &dyn ICalleeOutliningFacts,
    next: &Cell<i32>,
) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    let mut changed = false;
    let mut index = 0usize;
    while index < statements.len() {
        let statement = nested(&statements[index], caller, facts, next);
        if !std::ptr::eq(&statement, &statements[index]) {
            // 值语义近似：结构不等即视为改动。
            if statement != statements[index] {
                changed = true;
            }
        }
        // 只读属性索引器写：无 setter 时把属性读提到临时局部。
        if let Some(readonly_getter) = indexer_on_value_property(&statement) {
            if setter(&readonly_getter, caller, facts).is_none() {
                let ro_evidence = readonly_getter.evidence.clone();
                let ro_id = next.get();
                next.set(ro_id + 1);
                let ro_copy = local_expr(ro_id, readonly_getter.ty.clone(), &ro_evidence);
                output.push(semantic_stmt(
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: ro_copy.clone(),
                            value: readonly_getter.clone(),
                        },
                        evidence: ro_evidence.clone(),
                    },
                    &ro_evidence,
                ));
                let mut ro_last = index;
                let mut cursor = index;
                while cursor < statements.len() {
                    let current_owned;
                    let current: &StructuredStatement = if cursor == index {
                        &statement
                    } else {
                        current_owned = statements[cursor].clone();
                        // 注：非首句按 C# 取原 block 语句（未 Nested 改写）。
                        &current_owned
                    };
                    let Some(same) = indexer_on_value_property(current) else {
                        break;
                    };
                    if !StructuralEquality::equal_expression(&same, &readonly_getter) {
                        break;
                    }
                    // SAFETY of 借用：current 可能指向栈上克隆，replace 内部只读它并产出新值。
                    let replaced = replace_indexer_getter(current, &readonly_getter, &ro_copy);
                    output.push(replaced);
                    ro_last = cursor;
                    cursor += 1;
                    if cursor != index {
                        // current_owned 已随迭代消亡，下面靠 ro_last 索引控制即可。
                    }
                }
                index = ro_last + 1;
                changed = true;
                continue;
            }
        }

        let write_parts = if let StructuredStatement::Semantic { statement: sem, .. } = &statement
            && let SemanticStatementKind::Assign { target, .. } = &sem.kind
        {
            property(target).and_then(|getter| setter(&getter, caller, facts).map(|s| (getter, s)))
        } else {
            None
        };
        let Some((getter, setter_key)) = write_parts else {
            output.push(statement);
            index += 1;
            continue;
        };
        let evidence_v = getter.evidence.clone();
        let copy_id = next.get();
        next.set(copy_id + 1);
        let copy = local_expr(copy_id, getter.ty.clone(), &evidence_v);
        output.push(semantic_stmt(
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: copy.clone(),
                    value: getter.clone(),
                },
                evidence: evidence_v.clone(),
            },
            &evidence_v,
        ));
        let mut last = index;
        let mut cursor = index;
        while cursor < statements.len() {
            let (written, value, assign_stmt, stmt_evidence) =
                if let StructuredStatement::Semantic {
                    statement: sem,
                    evidence: sev,
                } = &statements[cursor]
                    && let SemanticStatementKind::Assign { target, value } = &sem.kind
                {
                    (target.clone(), value.clone(), sem.clone(), sev.clone())
                } else {
                    break;
                };
            let Some(same) = property(&written) else {
                break;
            };
            if !StructuralEquality::equal_expression(&same, &getter) {
                break;
            }
            if CoreWalk::all(Some(&value))
                .iter()
                .any(|node| StructuralEquality::equal_expression(node, &getter))
            {
                break;
            }
            let new_target = CoreMap::map(written, &|node: Arc<SemanticExpression>| {
                if matches!(node.kind, SemanticExpressionKind::Call { .. })
                    && StructuralEquality::equal_expression(&node, &getter)
                {
                    copy.clone()
                } else {
                    node
                }
            });
            let _ = (assign_stmt, stmt_evidence);
            // C# `semantic with { Statement = assign with { Target = … } }`：保留原证据面。
            output.push(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value,
                    },
                    evidence: if let StructuredStatement::Semantic { statement: sem, .. } =
                        &statements[cursor]
                    {
                        sem.evidence.clone()
                    } else {
                        evidence_v.clone()
                    },
                },
                evidence: if let StructuredStatement::Semantic { evidence: sev, .. } =
                    &statements[cursor]
                {
                    sev.clone()
                } else {
                    evidence_v.clone()
                },
            });
            last = cursor;
            cursor += 1;
        }
        // 写回调用。
        let (inlined_accessor, inlined_field) = if let SemanticExpressionKind::Call {
            inlined_accessor: acc,
            inlined_field: field,
            ..
        } = &getter.kind
        {
            if *acc == InlinedAccessorKind::Getter && field.is_some() {
                (InlinedAccessorKind::Setter, field.clone())
            } else if *acc == InlinedAccessorKind::Getter {
                (InlinedAccessorKind::Setter, None)
            } else {
                (InlinedAccessorKind::None, None)
            }
        } else {
            (InlinedAccessorKind::None, None)
        };
        let receiver = if let SemanticExpressionKind::Call { receiver, .. } = &getter.kind {
            receiver.clone()
        } else {
            None
        };
        let dispatch = if let SemanticExpressionKind::Call { dispatch, .. } = &getter.kind {
            *dispatch
        } else {
            CallDispatch::Direct
        };
        let void_ty = TypeConstraint::ManagedValue {
            ty: TypeKey::new("mscorlib.dll", "System", "Void"),
            evidence: evidence_v.clone(),
        };
        let call = SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(setter_key),
                display_name: Arc::from(setter_display_name(&getter)),
                receiver,
                arguments: Arc::from(vec![(*copy).clone()]),
                dispatch,
                parameter_types: Arc::from(vec![getter.ty.clone()]),
                structure_return: None,
                inlined_accessor,
                inlined_field,
                hidden_method_info: None,
                runtime_method_stack_offset: None,
                generic_arguments_proven: false,
                instance_value_return: None,
                usage_instance: None,
                receiver_read: None,
                limited_argument: None,
                is_fully_shared_callee: false,
                shared_generic_pointer_param_mask: 0,
            },
            void_ty,
            evidence_v.clone(),
        );
        output.push(semantic_stmt(
            SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(call),
                },
                evidence: evidence_v.clone(),
            },
            &evidence_v,
        ));
        index = last + 1;
        changed = true;
    }
    if changed {
        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: evidence.clone(),
        }
    } else {
        block.clone()
    }
}

fn setter_display_name(getter: &Arc<SemanticExpression>) -> String {
    if let SemanticExpressionKind::Call {
        method: Some(m), ..
    } = &getter.kind
    {
        let name = m.name.as_ref();
        if let Some(stripped) = name.strip_prefix("get_") {
            return format!("set_{stripped}");
        }
    }
    if let SemanticExpressionKind::Call { display_name, .. } = &getter.kind {
        let name = display_name.as_ref();
        if let Some(stripped) = name.strip_prefix("get_") {
            return format!("set_{stripped}");
        }
        return name.to_string();
    }
    String::new()
}

/// C# `Property`。
fn property(target: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Field {
        receiver: Some(current),
        ..
    } = &target.kind
    else {
        return None;
    };
    let mut current = current.clone();
    while let SemanticExpressionKind::Field {
        receiver: Some(inner),
        ..
    } = &current.kind
    {
        if !matches!(current.ty, TypeConstraint::ManagedValue { .. }) {
            break;
        }
        current = inner.clone();
    }
    if let SemanticExpressionKind::Call {
        method: Some(method),
        arguments,
        ..
    } = &current.kind
        && arguments.is_empty()
        && method.name.starts_with("get_")
        && matches!(current.ty, TypeConstraint::ManagedValue { .. })
    {
        return Some(current.clone());
    }
    None
}

fn indexer_on_value_property(statement: &StructuredStatement) -> Option<Arc<SemanticExpression>> {
    match statement {
        StructuredStatement::Semantic { statement: sem, .. } => match &sem.kind {
            SemanticStatementKind::Expression { value } => {
                if let SemanticExpressionKind::Call {
                    method: Some(method),
                    receiver: Some(recv),
                    ..
                } = &value.kind
                    && method.name.as_ref() == "set_Item"
                {
                    return property(recv);
                }
                None
            }
            SemanticStatementKind::Assign { target, .. } => {
                if let SemanticExpressionKind::ArrayElement { array, .. } = &target.kind {
                    return property(array);
                }
                None
            }
            _ => None,
        },
        _ => None,
    }
}

fn replace_indexer_getter(
    statement: &StructuredStatement,
    getter: &Arc<SemanticExpression>,
    copy: &Arc<SemanticExpression>,
) -> StructuredStatement {
    let StructuredStatement::Semantic {
        statement: sem,
        evidence,
    } = statement
    else {
        return statement.clone();
    };
    let replace_in = |expr: Arc<SemanticExpression>| {
        CoreMap::map(expr, &|node: Arc<SemanticExpression>| {
            if matches!(node.kind, SemanticExpressionKind::Call { .. })
                && StructuralEquality::equal_expression(&node, getter)
            {
                copy.clone()
            } else {
                node
            }
        })
    };
    match &sem.kind {
        SemanticStatementKind::Expression { value } => {
            if let SemanticExpressionKind::Call {
                receiver: Some(recv),
                ..
            } = &value.kind
            {
                let new_recv = replace_in(recv.clone());
                let mut rebuilt = (**value).clone();
                if let SemanticExpressionKind::Call { receiver, .. } = &mut rebuilt.kind {
                    *receiver = Some(new_recv);
                }
                return StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: Arc::new(rebuilt),
                        },
                        evidence: sem.evidence.clone(),
                    },
                    evidence: evidence.clone(),
                };
            }
            statement.clone()
        }
        SemanticStatementKind::Assign { target, value } => {
            if let SemanticExpressionKind::ArrayElement { array, .. } = &target.kind {
                let new_array = replace_in(array.clone());
                let mut rebuilt_target = (**target).clone();
                if let SemanticExpressionKind::ArrayElement { array: slot, .. } =
                    &mut rebuilt_target.kind
                {
                    *slot = new_array;
                }
                return StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(rebuilt_target),
                            value: value.clone(),
                        },
                        evidence: sem.evidence.clone(),
                    },
                    evidence: evidence.clone(),
                };
            }
            statement.clone()
        }
        _ => statement.clone(),
    }
}

/// C# `Setter`。
fn setter(
    getter: &Arc<SemanticExpression>,
    caller: &MethodKey,
    facts: &dyn ICalleeOutliningFacts,
) -> Option<MethodKey> {
    let SemanticExpressionKind::Call {
        method: Some(method),
        ..
    } = &getter.kind
    else {
        return None;
    };
    let name = method.name.as_ref();
    let stripped = name.strip_prefix("get_")?;
    let setter_key = MethodKey::new(method.declaring_type.clone(), format!("set_{stripped}"));
    let member = facts.resolve_method(&setter_key)?;
    if facts.is_accessible(caller, &member) == Some(true) {
        Some(setter_key)
    } else {
        None
    }
}

/// C# `Nested`。
fn nested(
    statement: &StructuredStatement,
    caller: &MethodKey,
    facts: &dyn ICalleeOutliningFacts,
    next: &Cell<i32>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => block_pass(statement, caller, facts, next),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(block_pass(then, caller, facts, next)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(block_pass(otherwise, caller, facts, next))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(block_pass(body, caller, facts, next)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(block_pass(body, caller, facts, next)),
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
            body: Box::new(block_pass(body, caller, facts, next)),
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
            collection: collection.clone(),
            body: Box::new(block_pass(body, caller, facts, next)),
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
            initializer: initializer.clone(),
            body: Box::new(block_pass(body, caller, facts, next)),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        },
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(
                cases
                    .iter()
                    .map(|case| match case {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(block_pass(body, caller, facts, next)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(block_pass(default, caller, facts, next)),
            evidence: evidence.clone(),
        },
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
            body: Box::new(block_pass(body, caller, facts, next)),
            handler: Box::new(block_pass(handler, caller, facts, next)),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: if catches.is_empty() {
                catches.clone()
            } else {
                Arc::from(
                    catches
                        .iter()
                        .map(|clause: &CatchClause| CatchClause {
                            body: Box::new(block_pass(&clause.body, caller, facts, next)),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.clone(),
                        })
                        .collect::<Vec<_>>(),
                )
            },
            finally: finally.clone(),
            is_fault: *is_fault,
        },
        _ => statement.clone(),
    }
}
