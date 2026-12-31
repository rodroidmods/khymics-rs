//! Port of `Khymics.Decompiler/Semantics/SunkCallSplitting.cs`.
//!
//! NOTE(port): two helpers are not ported by their owning families yet:
//! `SharedGenericUseFolding.UsageInstantiationArgument` (F5) — `instance_in_arm`
//! returns None for that arm shape; and `ArrayAddressing.TrySlot` (F2) —
//! `is_address`'s slot fallback returns false. `BoxCall`'s
//! `Operation == Box` test uses the provable `il2cpp.box` name parse only.

use std::collections::VecDeque;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::method_info_call_folding::MethodInfoCallFolding;

use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_flow::SemanticFlow;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IMethodReturnTypeLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;

#[derive(Clone, Debug)]
pub struct SunkCallSplittingResult {
    pub method: SemanticMethod,
    pub split: i32,
}

/// clang 把 `if (c) a.F(); else a.G();` 下沉的共同调用拆回各分支。
pub struct SunkCallSplitting;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

impl SunkCallSplitting {
    pub fn apply(
        method: SemanticMethod,
        signatures: Option<&dyn IMethodReturnTypeLookup>,
    ) -> SunkCallSplittingResult {
        let (instances, split_instances) = Self::split_generic_instances(method, signatures);
        let mut duplications: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
        let mut rest = Self::apply_core(instances, &mut duplications);
        let mut total = rest.split;
        for _round in 0..3 {
            if duplications.is_empty() {
                break;
            }
            let Some(duplicated) = Self::duplicate_chains(&rest.method, &duplications) else {
                break;
            };
            let mut next_duplications: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
            let again = Self::apply_core(duplicated, &mut next_duplications);
            duplications = next_duplications;
            if again.split == 0 && duplications.is_empty() {
                break;
            }
            total += again.split;
            rest = again;
        }
        SunkCallSplittingResult {
            method: rest.method,
            split: total + split_instances,
        }
    }

    fn duplicate_chains(
        method: &SemanticMethod,
        requests: &[(Vec<i32>, Vec<i32>)],
    ) -> Option<SemanticMethod> {
        let mut blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let mut claimed: IndexSet<i32> = IndexSet::new();
        let mut next_block = method.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
        let mut changed = false;
        for (chain, uppers) in requests {
            if chain
                .iter()
                .any(|id| !blocks.contains_key(id) || !claimed.insert(*id))
                || uppers
                    .iter()
                    .any(|id| !blocks.contains_key(id) || chain.contains(id))
                || blocks.len() + chain.len() * uppers.len() > 4096
            {
                continue;
            }
            for upper in uppers {
                let map: IndexMap<i32, i32> = chain
                    .iter()
                    .map(|id| {
                        (*id, {
                            let v = next_block;
                            next_block += 1;
                            v
                        })
                    })
                    .collect();
                for id in chain.iter() {
                    let original = blocks[id].clone();
                    let statements: Vec<SemanticStatement> = original
                        .statements
                        .iter()
                        .map(|statement| Self::retarget(&Self::clone_statement(statement), &map))
                        .collect();
                    blocks.insert(
                        map[id],
                        SemanticBlock::with_exception_successors(
                            map[id],
                            statements,
                            original.exception_successors.clone(),
                        ),
                    );
                }
                let top = blocks[upper].clone();
                let mut statements: Vec<SemanticStatement> = top.statements.to_vec();
                let last_index = statements.len() - 1;
                let single: IndexMap<i32, i32> = IndexMap::from([(chain[0], map[&chain[0]])]);
                statements[last_index] = Self::retarget(&statements[last_index].clone(), &single);
                blocks.insert(
                    *upper,
                    SemanticBlock::with_exception_successors(
                        top.id,
                        statements,
                        top.exception_successors.clone(),
                    ),
                );
            }
            changed = true;
        }
        if !changed {
            return None;
        }
        let mut ordered: Vec<SemanticBlock> = blocks.into_values().collect();
        ordered.sort_by_key(|block| block.id);
        Some(SemanticReachability::keep_reachable(
            &AccessPathFolding::with_blocks(method, ordered),
            &IndexMap::<i32, SemanticBlock>::new(),
        ))
    }

    fn clone_statement(statement: &SemanticStatement) -> SemanticStatement {
        // C#: `SemanticExpressionRewrite.Statement(statement, node => node with {})`
        // forces fresh node instances so later `with` edits don't alias.
        SemanticExpressionRewrite::statement(
            statement,
            &|expression: ExprRef| {
                Arc::new(SemanticExpression {
                    kind: expression.kind.clone(),
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            },
            true,
        )
    }

    fn retarget(statement: &SemanticStatement, map: &IndexMap<i32, i32>) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Branch { target_block } => SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: map.get(target_block).copied().unwrap_or(*target_block),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: map.get(true_block).copied().unwrap_or(*true_block),
                    false_block: map.get(false_block).copied().unwrap_or(*false_block),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    // ---- 泛型实例拆分 -------------------------------------------------------

    fn split_generic_instances(
        method: SemanticMethod,
        signatures: Option<&dyn IMethodReturnTypeLookup>,
    ) -> (SemanticMethod, i32) {
        let mut work: VecDeque<i32> = method
            .blocks
            .iter()
            .filter(|block| block.statements.iter().any(Self::is_marked))
            .map(|block| block.id)
            .collect();
        if work.is_empty() {
            return (method, 0);
        }
        let mut blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = SemanticFlow::predecessors(&method, false, None);
        let mut split = 0;
        let mut budget = 64;
        while budget > 0 {
            budget -= 1;
            let Some(id) = work.pop_front() else {
                break;
            };
            let Some(join) = blocks.get(&id).cloned() else {
                continue;
            };
            if let Some(moved) = Self::split_instance(&join, &blocks, &predecessors, signatures) {
                for (arm_id, arm) in moved {
                    let marked = arm.statements.iter().any(Self::is_marked);
                    blocks.insert(arm_id, arm);
                    if arm_id != id && marked {
                        work.push_back(arm_id);
                    }
                }
                split += 1;
            }
        }
        // 记号只活到这一趟。
        let cleared: IndexMap<i32, SemanticBlock> = blocks
            .iter()
            .map(|(id, block)| {
                (
                    *id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        block
                            .statements
                            .iter()
                            .map(|statement| {
                                SemanticExpressionRewrite::statement(
                                    statement,
                                    &|expression: ExprRef| {
                                        if matches!(
                                            &expression.kind,
                                            SemanticExpressionKind::Call {
                                                hidden_method_info: Some(_),
                                                ..
                                            }
                                        ) {
                                            Self::with_hidden(&expression, None, None)
                                        } else {
                                            expression
                                        }
                                    },
                                    true,
                                )
                            })
                            .collect::<Vec<_>>(),
                        block.exception_successors.clone(),
                    ),
                )
            })
            .collect();
        (
            SemanticReachability::keep_reachable(&method, &cleared),
            split,
        )
    }

    fn is_marked(statement: &SemanticStatement) -> bool {
        Self::marked_call(statement).is_some()
    }

    /// 经栈传的那一枚（RuntimeMethodStackOffset）只有一个来路，不归这里拆。
    fn marked_call(statement: &SemanticStatement) -> Option<ExprRef> {
        let candidate = match &statement.kind {
            SemanticStatementKind::Return { value: Some(value) }
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                Some(value.clone())
            }
            _ => Self::direct_call(statement),
        }?;
        match &candidate.kind {
            SemanticExpressionKind::Call {
                hidden_method_info: Some(_),
                runtime_method_stack_offset: None,
                ..
            } => Some(candidate),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn split_instance(
        join: &SemanticBlock,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        signatures: Option<&dyn IMethodReturnTypeLookup>,
    ) -> Option<IndexMap<i32, SemanticBlock>> {
        let at = join.statements.iter().position(Self::is_marked)?;
        let call = Self::marked_call(&join.statements[at])?;
        let SemanticExpressionKind::Call {
            hidden_method_info: Some(hidden),
            method: call_method,
            ..
        } = &call.kind
        else {
            Self::trace(join.id, "泛型实例：汇合块不合要求");
            return None;
        };
        let SemanticExpressionKind::Local { id: hidden_id, .. } = &hidden.kind else {
            Self::trace(join.id, "泛型实例：汇合块不合要求");
            return None;
        };
        let arms = predecessors.get(&join.id)?;
        if arms.is_empty() {
            Self::trace(join.id, "泛型实例：汇合块不合要求");
            return None;
        }
        let distinct_arms: IndexSet<i32> = arms.iter().copied().collect();
        if distinct_arms.len() != arms.len() || arms.contains(&join.id) {
            Self::trace(join.id, "泛型实例：汇合块不合要求");
            return None;
        }
        let hidden_id = *hidden_id;

        // 隐藏实参在汇合块里、调用之前就赋好了：原地定，不用再拆。
        let name = SharedGenericUseFolding::method_definition_name(
            call_method.as_ref().map(|m| m.name.as_ref()).unwrap_or(""),
        );
        let before: Vec<SemanticStatement> = join.statements[..at].to_vec();
        if let Some(own) = Self::last_assignment(&before, hidden_id) {
            let SemanticStatementKind::Assign {
                value: own_value, ..
            } = &before[own].kind
            else {
                unreachable!()
            };
            let closed_here = if let Some(single) = Self::instance_in_arm(&before, hidden_id, &name)
            {
                Some(MethodInfoCallFolding::with_method_type_argument(
                    Self::with_hidden(&call, None, Some(hidden_id)),
                    &single,
                    None,
                ))
            } else if let Some(usage_here) = Self::usage_in_arm(&before, hidden_id, &name) {
                Some(Self::with_usage_instance(
                    &Self::with_hidden(&call, None, Some(hidden_id)),
                    &usage_here,
                    signatures,
                ))
            } else if let Some(holder) = Self::slot_holder(own_value)
                && Self::last_assignment(&before, holder_id(&holder)).is_some()
            {
                if let Some(single_slot) = Self::instance_in_arm(&before, holder_id(&holder), &name)
                {
                    Some(MethodInfoCallFolding::with_method_type_argument(
                        Self::with_hidden(&call, None, Some(hidden_id)),
                        &single_slot,
                        None,
                    ))
                } else if let Some(usage_slot) =
                    Self::usage_in_arm(&before, holder_id(&holder), &name)
                {
                    Some(Self::with_usage_instance(
                        &Self::with_hidden(&call, None, Some(hidden_id)),
                        &usage_slot,
                        signatures,
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(closed_here) = closed_here {
                return Some(IndexMap::from([(
                    join.id,
                    SemanticBlock::with_exception_successors(
                        join.id,
                        {
                            let mut statements = join.statements.to_vec();
                            statements[at] =
                                Self::replace_statement(&statements[at].clone(), &closed_here);
                            statements
                        },
                        join.exception_successors.clone(),
                    ),
                )]));
            }
        }

        // 调用要用的那几句随调用搬进各臂；剩下的只能是寄存器运算和取 MethodInfo。
        let earlier: Vec<SemanticStatement> = before.clone();
        let setup = Self::argument_setup(&call, &earlier);
        let mut chooser_id = hidden_id;
        for statement in &earlier {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == hidden_id)
                && let Some(slot) = Self::slot_holder(value)
            {
                chooser_id = holder_id(&slot);
            } else if setup.contains(statement) {
                continue;
            } else if !matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) && Self::is_register_value(value))
            {
                Self::trace(
                    join.id,
                    &format!("泛型实例：调用前有不能越过的语句 {:?}", statement.kind),
                );
                return None;
            }
        }

        // 每条臂装的都是同一个实例：调用本来就是一次。
        let stated: Vec<Option<TypeKey>> = arms
            .iter()
            .map(|arm_id| {
                blocks.get(arm_id).and_then(|arm| {
                    Self::instance_in_arm(
                        &Self::straight_line(arm, join.id, blocks, predecessors),
                        chooser_id,
                        &name,
                    )
                })
            })
            .collect();
        if stated.iter().all(|instance| instance.is_some())
            && stated
                .iter()
                .filter(|i| i.is_some())
                .map(|i| i.clone().unwrap())
                .collect::<IndexSet<_>>()
                .len()
                == 1
        {
            let closed = MethodInfoCallFolding::with_method_type_argument(
                Self::with_hidden(&call, None, Some(hidden_id)),
                &stated[0].clone().unwrap(),
                None,
            );
            return Some(IndexMap::from([(
                join.id,
                SemanticBlock::with_exception_successors(
                    join.id,
                    {
                        let mut statements = join.statements.to_vec();
                        statements[at] = Self::replace_statement(&statements[at].clone(), &closed);
                        statements
                    },
                    join.exception_successors.clone(),
                ),
            )]));
        }

        let mut result: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for arm_id in arms {
            let Some(arm) = blocks.get(arm_id) else {
                return None;
            };
            let Some(SemanticStatementKind::Branch { target_block: next }) =
                arm.statements.last().map(|s| &s.kind)
            else {
                return None;
            };
            if *next != join.id || arm.exception_successors[..] != join.exception_successors[..] {
                return None;
            }
            let line = Self::straight_line(arm, join.id, blocks, predecessors);
            let moved: ExprRef =
                if let Some(instance) = Self::instance_in_arm(&line, chooser_id, &name) {
                    MethodInfoCallFolding::with_method_type_argument(
                        Self::with_hidden(&call, None, Some(hidden_id)),
                        &instance,
                        None,
                    )
                } else if let Some(usage) = Self::usage_in_arm(&line, chooser_id, &name) {
                    Self::with_usage_instance(
                        &Self::with_hidden(&call, None, Some(hidden_id)),
                        &usage,
                        signatures,
                    )
                } else if Self::last_assignment(&line, chooser_id).is_some_and(|assigned| {
                    Self::slot_holder(&assign_value(&line[assigned])).is_some()
                }) || predecessors.contains_key(arm_id)
                {
                    // 这条臂自己又是汇合：记号留着，轮到它时接着拆。
                    Self::with_hidden(
                        &call,
                        Some(Arc::new(SemanticExpression::local(
                            chooser_id,
                            None,
                            hidden.ty.clone(),
                            call.evidence.clone(),
                        ))),
                        Some(hidden_id),
                    )
                } else {
                    Self::trace(join.id, &format!("泛型实例：臂 B{} 说不出实例", arm_id));
                    return None;
                };

            let mut statements: Vec<SemanticStatement> =
                arm.statements[..arm.statements.len() - 1].to_vec();
            statements.extend(setup.iter().cloned());
            match &join.statements[at].kind {
                SemanticStatementKind::Assign { .. } | SemanticStatementKind::Expression { .. } => {
                    statements.push(Self::replace_statement(
                        &join.statements[at].clone(),
                        &moved,
                    ));
                    statements.push(arm.statements.last().unwrap().clone());
                }
                SemanticStatementKind::Return { .. } => {
                    statements.push(Self::replace_statement(
                        &join.statements[at].clone(),
                        &moved,
                    ));
                }
                _ => return None,
            }
            result.insert(
                *arm_id,
                SemanticBlock::with_exception_successors(
                    arm.id,
                    statements,
                    arm.exception_successors.clone(),
                ),
            );
        }

        if !matches!(
            join.statements[at].kind,
            SemanticStatementKind::Return { .. }
        ) {
            let kept: Vec<SemanticStatement> = join
                .statements
                .iter()
                .enumerate()
                .filter(|(i, statement)| *i != at && !setup.contains(statement))
                .map(|(_, statement)| statement.clone())
                .collect();
            result.insert(
                join.id,
                SemanticBlock::with_exception_successors(
                    join.id,
                    kept,
                    join.exception_successors.clone(),
                ),
            );
        }
        Some(result)
    }

    fn slot_holder(value: &SemanticExpression) -> Option<ExprRef> {
        match &value.kind {
            SemanticExpressionKind::Local { .. } => Some(Arc::new(value.clone())),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.")
                && arguments.len() == 1
                && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) =>
            {
                Some(Arc::new(arguments[0].clone()))
            }
            _ => None,
        }
    }

    fn is_register_value(value: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    matches!(name.as_ref(), "ptr.add" | "ptr.sub")
                }
                _ => false,
            })
    }

    fn argument_setup(call: &ExprRef, earlier: &[SemanticStatement]) -> Vec<SemanticStatement> {
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return Vec::new();
        };
        let mut wanted: IndexSet<i32> = IndexSet::new();
        let mut roots: Vec<ExprRef> = arguments.iter().map(|a| Arc::new(a.clone())).collect();
        if let Some(receiver) = receiver {
            roots.push(receiver.clone());
        }
        for root in &roots {
            for node in SemanticExpressionWalk::all(Some(root)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    wanted.insert(*id);
                }
            }
        }
        let mut setup: Vec<SemanticStatement> = Vec::new();
        for statement in earlier.iter().rev() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && wanted.shift_remove(id)
            {
                setup.insert(0, statement.clone());
                for node in SemanticExpressionWalk::all(Some(value)) {
                    if let SemanticExpressionKind::Local { id: nid, .. } = &node.kind {
                        wanted.insert(*nid);
                    }
                }
            }
        }
        setup
    }

    fn usage_in_arm(line: &[SemanticStatement], chooser: i32, name: &str) -> Option<MethodKey> {
        let assigned = Self::last_assignment(line, chooser)?;
        let value = assign_value(&line[assigned]);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: usage_name,
            usage_method: Some(instance),
            ..
        } = &value.kind
        else {
            return None;
        };
        if usage_name.starts_with("metadata.method:")
            && !instance.generic_arguments.is_empty()
            && SharedGenericUseFolding::method_definition_name(&instance.name) == name
        {
            Some(instance.clone())
        } else {
            None
        }
    }

    fn with_usage_instance(
        call: &ExprRef,
        instance: &MethodKey,
        signatures: Option<&dyn IMethodReturnTypeLookup>,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
            method: Some(method),
            parameter_types,
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        let mut closed_method = method.clone();
        closed_method.name =
            Arc::from(SharedGenericUseFolding::strip_shared_suffix(&method.name).as_str());
        closed_method.generic_arguments = instance.generic_arguments.clone();
        if !instance.declaring_type.generic_arguments.is_empty() {
            closed_method.declaring_type = instance.declaring_type.clone();
        }
        let mut new_parameter_types: Arc<[TypeConstraint]> = parameter_types.clone();
        if let Some(exact) =
            signatures.and_then(|signatures| signatures.method_parameter_types(&closed_method))
            && !parameter_types.is_empty()
            && exact.len() == parameter_types.len()
        {
            new_parameter_types = Arc::from(
                parameter_types
                    .iter()
                    .zip(exact.iter())
                    .map(|(declared, exact)| {
                        if SharedGenericUseFolding::may_hold_shared_argument(declared)
                            && !SharedGenericUseFolding::may_hold_shared_argument(exact)
                        {
                            exact.clone()
                        } else {
                            declared.clone()
                        }
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let ty = if SharedGenericUseFolding::is_open_type(&call.ty)
            && let Some(returned) = signatures.and_then(|s| s.method_return_type(&closed_method))
            && !SharedGenericUseFolding::is_open_type(&returned)
        {
            returned
        } else {
            call.ty.clone()
        };
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            dispatch,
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
            display_name,
            ..
        } = &call.kind
        else {
            unreachable!()
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(closed_method),
                display_name: Arc::from(
                    SharedGenericUseFolding::strip_shared_suffix(display_name).as_str(),
                ),
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: new_parameter_types,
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
            ty,
            evidence: call.evidence.clone(),
        })
    }

    fn replace_statement(statement: &SemanticStatement, call: &ExprRef) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: call.clone(),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { .. } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: call.clone(),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { .. } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(call.clone()),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn instance_in_arm(line: &[SemanticStatement], chooser: i32, name: &str) -> Option<TypeKey> {
        let assigned = Self::last_assignment(line, chooser)?;
        let value = assign_value(&line[assigned]);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: usage_name, ..
        } = &value.kind
        else {
            return None;
        };
        if !usage_name.starts_with("metadata.method:")
            || !usage_name.contains(&format!("::{}`", name))
        {
            return None;
        }
        // NOTE(port): `SharedGenericUseFolding.UsageInstantiationArgument` (F5)
        // is not ported yet, so this arm shape cannot be resolved here.
        None
    }

    // ---- 主拆分 (ApplyCore) --------------------------------------------------

    fn apply_core(
        method: SemanticMethod,
        duplications: &mut Vec<(Vec<i32>, Vec<i32>)>,
    ) -> SunkCallSplittingResult {
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let predecessors = SemanticFlow::predecessors(&method, false, None);
        let mut assignment_counts: IndexMap<i32, i32> = IndexMap::new();
        let mut assigns_by_local: IndexMap<i32, Vec<ExprRef>> = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *assignment_counts.entry(*id).or_insert(0) += 1;
                assigns_by_local.entry(*id).or_default().push(value.clone());
            }
        }
        // 各次赋值都是同一个常量 / 元数据常量的局部：汇合处读到的就是它，不是要按臂分开的 φ。
        let uniform: IndexSet<i32> = assigns_by_local
            .iter()
            .filter(|(_, values)| {
                values.len() >= 2
                    && (matches!(values[0].kind, SemanticExpressionKind::Constant { .. })
                        || Self::is_metadata_constant(&values[0]))
                    && values
                        .iter()
                        .all(|value| SemanticDefinitions::structurally_equal(value, &values[0]))
            })
            .map(|(id, _)| *id)
            .collect();
        let definitions = SemanticDefinitions::collect(&method);
        let reaching = ReachingValues::new(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut split = 0i32;

        for join in &method.blocks {
            if join.statements.is_empty() {
                continue;
            }
            let Some(arms) = predecessors.get(&join.id) else {
                continue;
            };
            if arms.is_empty() {
                continue;
            }
            let distinct_arms: IndexSet<i32> = arms.iter().copied().collect();
            if distinct_arms.len() != arms.len()
                || arms
                    .iter()
                    .any(|arm| *arm == join.id || rewritten.contains_key(arm))
            {
                continue;
            }
            let first = &join.statements[0];

            enum ArmKind {
                Indirect(ExprRef),
                Constructor(ExprRef),
                Direct(ExprRef, Vec<i32>),
                Box(ExprRef, Vec<i32>),
            }
            let arm_kind: Option<ArmKind> = if let Some(call) = Self::indirect_call(first)
                && matches!(&call.kind, SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                        if matches!(arguments.last().map(|a| &a.kind), Some(SemanticExpressionKind::Local { id, .. }) if assignment_counts.get(id).copied().unwrap_or(0) >= 2))
            {
                Some(ArmKind::Indirect(call))
            } else if let SemanticStatementKind::Expression { value } = &first.kind
                && matches!(&value.kind, SemanticExpressionKind::Call { method: Some(m), receiver: Some(r), .. }
                        if m.name.as_ref() == ".ctor" && matches!(r.kind, SemanticExpressionKind::Local { id, .. } if assignment_counts.get(&id).copied().unwrap_or(0) >= 2))
            {
                Some(ArmKind::Constructor(value.clone()))
            } else if let Some(direct) = Self::direct_call(first)
                && !Self::address_operands(&direct, &assignment_counts).is_empty()
            {
                let addresses = Self::address_operands(&direct, &assignment_counts);
                Some(ArmKind::Direct(direct, addresses))
            } else if let Some(r#box) = Self::box_call(first)
                && !Self::box_phi_operands(&r#box, &assignment_counts, &uniform, &definitions)
                    .is_empty()
            {
                let operands =
                    Self::box_phi_operands(&r#box, &assignment_counts, &uniform, &definitions);
                Some(ArmKind::Box(r#box, operands))
            } else {
                None
            };
            let Some(arm_kind) = arm_kind else {
                continue;
            };

            let mut copies: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let mut pending: VecDeque<(i32, i32, Vec<SemanticStatement>, i32)> = arms
                .iter()
                .map(|arm| (*arm, join.id, Vec::new(), 0))
                .collect();
            let mut failed = false;
            while let Some((arm_id, next_id, downstream, depth)) = pending.pop_front() {
                let Some(arm) = blocks.get(&arm_id) else {
                    failed = true;
                    break;
                };
                if arm.statements.is_empty()
                    || !matches!(arm.statements.last().map(|s| &s.kind), Some(SemanticStatementKind::Branch { target_block }) if *target_block == next_id)
                    || copies.contains_key(&arm_id)
                    || rewritten.contains_key(&arm_id)
                    || arm.exception_successors[..] != join.exception_successors[..]
                {
                    Self::trace(
                        join.id,
                        &format!(
                            "臂 B{} 不是只跳到 B{} 的块，或已拆过 / 处理器不同",
                            arm_id, next_id
                        ),
                    );
                    failed = true;
                    break;
                }
                let chain = Self::straight_chain(arm, join.id, &blocks, &predecessors);
                let line: Vec<SemanticStatement> = chain
                    .iter()
                    .flat_map(|block| {
                        block.statements[..block.statements.len() - 1]
                            .iter()
                            .cloned()
                    })
                    .collect();
                let full_line: Vec<SemanticStatement> = line
                    .iter()
                    .cloned()
                    .chain(downstream.iter().cloned())
                    .collect();
                let moved: Option<SemanticStatement> = match &arm_kind {
                    ArmKind::Indirect(call) => {
                        Self::arm_call(first, call, &full_line, line.len() as i32)
                    }
                    ArmKind::Constructor(call) => {
                        Self::arm_constructor_call(first, call, &full_line, &definitions)
                    }
                    ArmKind::Direct(call, addresses) => {
                        Self::arm_direct_call(first, call, addresses, &full_line, &definitions)
                    }
                    ArmKind::Box(call, operands) => Self::arm_box_call(
                        first,
                        call,
                        operands,
                        &uniform,
                        &full_line,
                        &definitions,
                        &reaching,
                        chain[0].id,
                    ),
                };
                if let Some(moved) = moved
                    && Self::evaluable_before(&moved, &downstream)
                {
                    let mut statements: Vec<SemanticStatement> = arm.statements.to_vec();
                    if matches!(moved.kind, SemanticStatementKind::Return { .. }) {
                        let last = statements.len() - 1;
                        statements[last] = moved;
                    } else {
                        statements.insert(statements.len() - 1, moved);
                    }
                    copies.insert(
                        arm_id,
                        SemanticBlock::with_exception_successors(
                            arm.id,
                            statements,
                            arm.exception_successors.clone(),
                        ),
                    );
                    continue;
                }

                // 这条臂往上一路只有寄存器拷贝：展开到段首块的各个前驱。
                let top = &chain[0];
                let above = predecessors.get(&top.id);
                if depth >= 4
                    || !line.iter().all(Self::is_pure_step)
                    || above.is_none_or(|above| {
                        above.len() < 2
                            || {
                                let distinct: IndexSet<i32> = above.iter().copied().collect();
                                distinct.len() != above.len()
                            }
                            || above.contains(&join.id)
                            || copies.len() + pending.len() + above.len() > 48
                    })
                {
                    Self::trace(
                        join.id,
                        &format!(
                            "臂 B{}（段首 B{}，深 {}）这里认不出调用、也不能再往上展开",
                            arm_id, top.id, depth
                        ),
                    );
                    // 段里有写内存 / 调用挡着：请求按前驱抄这一段（下一轮再拆）。
                    if depth < 4
                        && !line.iter().all(Self::is_pure_step)
                        && let Some(uppers) = predecessors.get(&top.id)
                        && uppers.len() >= 2
                        && {
                            let distinct: IndexSet<i32> = uppers.iter().copied().collect();
                            distinct.len() == uppers.len()
                        }
                        && !uppers.contains(&join.id)
                        && uppers.iter().all(|upper| {
                            *upper != top.id
                                && blocks.get(upper).is_some_and(|upper_block| {
                                    matches!(
                                        upper_block.statements.last().map(|s| &s.kind),
                                        Some(SemanticStatementKind::Branch { .. })
                                            | Some(SemanticStatementKind::ConditionalBranch { .. })
                                    ) && upper_block.exception_successors[..]
                                        == top.exception_successors[..]
                                })
                        })
                        && uppers.len() * chain.len() <= 16
                    {
                        duplications
                            .push((chain.iter().map(|block| block.id).collect(), uppers.clone()));
                    }
                    failed = true;
                    break;
                }
                let above = above.unwrap().clone();
                for upper in above {
                    let mut next_downstream: Vec<SemanticStatement> = line.clone();
                    next_downstream.extend(downstream.iter().cloned());
                    pending.push_back((upper, top.id, next_downstream, depth + 1));
                }
            }

            if failed || copies.is_empty() {
                continue;
            }
            for (arm_id, copy) in copies {
                rewritten.insert(arm_id, copy);
            }
            if !matches!(first.kind, SemanticStatementKind::Return { .. }) {
                rewritten.insert(
                    join.id,
                    SemanticBlock::with_exception_successors(
                        join.id,
                        join.statements[1..].to_vec(),
                        join.exception_successors.clone(),
                    ),
                );
            }
            split += 1;
        }

        if split == 0 {
            SunkCallSplittingResult { method, split: 0 }
        } else {
            SunkCallSplittingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                split,
            }
        }
    }

    fn straight_line(
        arm: &SemanticBlock,
        join: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Vec<SemanticStatement> {
        Self::straight_chain(arm, join, blocks, predecessors)
            .iter()
            .flat_map(|block| {
                block.statements[..block.statements.len() - 1]
                    .iter()
                    .cloned()
            })
            .collect()
    }

    fn straight_chain(
        arm: &SemanticBlock,
        join: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Vec<SemanticBlock> {
        let mut chain: Vec<SemanticBlock> = vec![arm.clone()];
        while chain.len() < 4 {
            let Some(above) = predecessors.get(&chain[0].id) else {
                break;
            };
            if above.len() != 1 || above[0] == join || chain.iter().any(|b| b.id == above[0]) {
                break;
            }
            let Some(upper) = blocks.get(&above[0]) else {
                break;
            };
            let target_ok = matches!(upper.statements.last().map(|s| &s.kind),
                Some(SemanticStatementKind::Branch { target_block }) if *target_block == chain[0].id);
            if !target_ok {
                break;
            }
            chain.insert(0, upper.clone());
        }
        chain
    }

    fn is_pure_copy(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        matches!(
            value.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
        ) || Self::is_metadata_constant(value)
    }

    fn is_pure_step(statement: &SemanticStatement) -> bool {
        Self::is_pure_copy(statement)
            || matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && super::phi_address_load_splitting::pure(value))
    }

    /// 元数据常量：`metadata.type:T(…)` 这类 usage 读，实参只是槽地址。
    fn is_metadata_constant(value: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return false;
        };
        name.starts_with("metadata.")
            && arguments.iter().all(|argument| {
                matches!(
                    argument.kind,
                    SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                ) || Self::is_metadata_constant(argument)
            })
    }

    fn evaluable_before(moved: &SemanticStatement, downstream: &[SemanticStatement]) -> bool {
        if downstream.is_empty() {
            return true;
        }
        let mut read: IndexSet<i32> = IndexSet::new();
        for node in SemanticExpressionWalk::roots(moved)
            .iter()
            .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
        {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                read.insert(*id);
            }
        }
        !downstream.iter().any(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if read.contains(id)))
        })
    }

    fn indirect_call(statement: &SemanticStatement) -> Option<ExprRef> {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Some(value.clone())
            }
            SemanticStatementKind::Return { value: Some(value) } => Some(value.clone()),
            _ => None,
        }?;
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "call.indirect" =>
            {
                Some(value)
            }
            _ => None,
        }
    }

    fn direct_call(statement: &SemanticStatement) -> Option<ExprRef> {
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Some(value.clone())
            }
            _ => None,
        }?;
        match &value.kind {
            SemanticExpressionKind::Call { .. } => Some(value),
            _ => None,
        }
    }

    fn box_call(statement: &SemanticStatement) -> Option<ExprRef> {
        // NOTE(port): C# matches `Operation == RuntimeOperation.Box`; the Rust
        // IR has no Operation field, so only the provable canonical name parses.
        let value = match &statement.kind {
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Some(value.clone())
            }
            _ => None,
        }?;
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                if arguments.len() >= 2
                    && value.runtime_operation() == Some(RuntimeOperation::Box) =>
            {
                Some(value)
            }
            _ => None,
        }
    }

    fn address_operands(call: &ExprRef, assignment_counts: &IndexMap<i32, i32>) -> Vec<i32> {
        let mut result: Vec<i32> = Vec::new();
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return result;
        };
        if let Some(receiver) = receiver
            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if assignment_counts.get(id).copied().unwrap_or(0) >= 2)
        {
            let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                unreachable!()
            };
            result.push(*id);
        }
        for (argument, param_ty) in arguments.iter().zip(parameter_types.iter()) {
            if matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                && matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if assignment_counts.get(id).copied().unwrap_or(0) >= 2)
            {
                let SemanticExpressionKind::Local { id, .. } = &argument.kind else {
                    unreachable!()
                };
                result.push(*id);
            }
        }
        result
    }

    fn arm_direct_call(
        original: &SemanticStatement,
        call: &ExprRef,
        addresses: &[i32],
        arm: &[SemanticStatement],
        definitions: &Definitions,
    ) -> Option<SemanticStatement> {
        let mut values: IndexMap<i32, ExprRef> = IndexMap::new();
        for id in addresses.iter().copied().collect::<IndexSet<_>>() {
            let at = Self::last_assignment(arm, id)?;
            let value = assign_value(&arm[at]);
            let read: IndexSet<i32> = SemanticExpressionWalk::all(Some(&value))
                .iter()
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .collect();
            if !Self::is_address(&value, definitions, 0)
                || arm[at + 1..].iter().any(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if read.contains(id)))
                })
            {
                return None;
            }
            values.insert(id, value);
        }
        let swap = |operand: &SemanticExpression| -> ExprRef {
            if let SemanticExpressionKind::Local { id, .. } = &operand.kind
                && let Some(value) = values.get(id)
            {
                value.clone()
            } else {
                Arc::new(operand.clone())
            }
        };
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };
        let new_receiver = receiver.as_ref().map(|r| swap(r));
        let new_arguments: Vec<SemanticExpression> = arguments
            .iter()
            .enumerate()
            .map(|(index, argument)| {
                if !parameter_types.is_empty()
                    && index < parameter_types.len()
                    && matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                {
                    (*swap(argument)).clone()
                } else {
                    argument.clone()
                }
            })
            .collect();
        let moved = Self::with_call_children(call, new_receiver, Arc::from(new_arguments));
        match &original.kind {
            SemanticStatementKind::Assign { target, .. } => Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: moved,
                },
                evidence: original.evidence.clone(),
            }),
            SemanticStatementKind::Expression { .. } => Some(SemanticStatement {
                kind: SemanticStatementKind::Expression { value: moved },
                evidence: original.evidence.clone(),
            }),
            _ => None,
        }
    }

    fn arm_constructor_call(
        original: &SemanticStatement,
        call: &ExprRef,
        line: &[SemanticStatement],
        _definitions: &Definitions,
    ) -> Option<SemanticStatement> {
        let mut values: IndexMap<i32, ExprRef> = IndexMap::new();
        let locals_in_call: IndexSet<i32> = SemanticExpressionWalk::all(Some(call))
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        for local in locals_in_call {
            let Some(at) = Self::last_assignment(line, local) else {
                continue;
            };
            let value = assign_value(&line[at]);
            if !matches!(
                value.kind,
                SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. }
            ) {
                // 各臂各自算出来的值留在臂里。
                continue;
            }
            // 拷贝的来源在拷贝之后又被赋值的，代进去读到的就不是那一颗了。
            if let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                && line[at + 1..].iter().any(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if id == source_id))
                })
            {
                return None;
            }
            values.insert(local, value);
        }
        let swap = |operand: &ExprRef| -> ExprRef {
            SemanticExpressionMap::map(operand.clone(), &|node: ExprRef| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some(value) = values.get(id)
                {
                    return value.clone();
                }
                node
            })
        };
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let receiver = receiver.as_ref()?;
        let swapped_receiver = swap(receiver);
        let SemanticExpressionKind::Local {
            id: receiver_id, ..
        } = &swapped_receiver.kind
        else {
            return None;
        };
        let allocated_at = Self::last_assignment(line, *receiver_id)?;
        let allocated_value = assign_value(&line[allocated_at]);
        // NOTE(port): C# also requires `Operation == RuntimeOperation.ObjectNew`.
        let is_object_new = matches!(&allocated_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "call.unknown" | "object_new")
                || allocated_value.runtime_operation() == Some(RuntimeOperation::ObjectNew));
        if !is_object_new {
            return None;
        }
        let SemanticStatementKind::Expression { .. } = &original.kind else {
            return None;
        };
        let new_arguments: Vec<SemanticExpression> = arguments
            .iter()
            .map(|argument| (*swap(&Arc::new(argument.clone()))).clone())
            .collect();
        let moved =
            Self::with_call_children(call, Some(swapped_receiver), Arc::from(new_arguments));
        Some(SemanticStatement {
            kind: SemanticStatementKind::Expression { value: moved },
            evidence: original.evidence.clone(),
        })
    }

    /// 不读内存的地址：带非零位移的内部地址、栈槽地址，或数组元素。
    fn is_address(value: &SemanticExpression, definitions: &Definitions, depth: i32) -> bool {
        // 栈指针本身（位移 0 的那一格）。
        if matches!(&value.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "sp")
        {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &value.kind {
            return depth < 3
                && definitions
                    .get(id)
                    .is_some_and(|defined| Self::is_address(defined, definitions, depth + 1));
        }
        if !super::phi_address_load_splitting::pure(value) {
            return false;
        }
        let (basis, offset): (Option<&SemanticExpression>, Option<&SemanticExpression>) =
            match &value.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+" => (Some(left), Some(right)),
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                    (Some(&arguments[0]), Some(&arguments[1]))
                }
                _ => (None, None),
            };
        if let (Some(left), Some(right)) = (basis, offset) {
            let (basis, offset) = if matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
                (left, right)
            } else {
                (right, left)
            };
            if matches!(basis.kind, SemanticExpressionKind::Constant { .. }) {
                return false;
            }
            if matches!(&basis.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. }
                if matches!(name.as_ref(), "sp" | "x29"))
            {
                return true;
            }
            if matches!(
                basis.ty,
                TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::NativePointer { .. }
            ) && matches!(&offset.kind, SemanticExpressionKind::Constant { .. })
                && SemanticConstants::try_int64(offset) != Some(0)
            {
                return true;
            }
        }
        // NOTE(port): `ArrayAddressing.TrySlot` (F2) is not ported yet.
        let _ = definitions;
        false
    }

    fn arm_call(
        original: &SemanticStatement,
        call: &ExprRef,
        arm: &[SemanticStatement],
        own: i32,
    ) -> Option<SemanticStatement> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
            return None;
        };
        let mut new_arguments: Vec<SemanticExpression> = Vec::new();
        for (index, argument) in arguments.iter().enumerate() {
            if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                && let Some(at) = Self::last_assignment(arm, *id)
            {
                // 那次赋值本身有副作用：那句还留在臂里，代进去就调了两遍。
                if Self::writes_memory(&arm[at]) {
                    new_arguments.push(argument.clone());
                    continue;
                }
                let value = assign_value(&arm[at]);
                let read: IndexSet<i32> = SemanticExpressionWalk::all(Some(&value))
                    .iter()
                    .filter_map(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect();
                let after = &arm[at + 1..];
                if !Self::duplicable(&value)
                    || after.iter().any(Self::writes_memory)
                    || after.iter().any(|statement| {
                        matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if read.contains(id)))
                    })
                {
                    if (at as i32) >= own {
                        return None;
                    }
                    new_arguments.push(argument.clone());
                    continue;
                }
                new_arguments.push((*value).clone());
                continue;
            }
            if index == arguments.len() - 1 {
                return None;
            }
            new_arguments.push(argument.clone());
        }
        let moved = Self::with_intrinsic_arguments(call, Arc::from(new_arguments));
        match &original.kind {
            SemanticStatementKind::Assign { target, .. } => Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: moved,
                },
                evidence: original.evidence.clone(),
            }),
            SemanticStatementKind::Expression { .. } => Some(SemanticStatement {
                kind: SemanticStatementKind::Expression { value: moved },
                evidence: original.evidence.clone(),
            }),
            SemanticStatementKind::Return { .. } => Some(SemanticStatement {
                kind: SemanticStatementKind::Return { value: Some(moved) },
                evidence: original.evidence.clone(),
            }),
            _ => None,
        }
    }

    /// 可以照抄到调用处的值：不读写内存、没有副作用。
    fn duplicable(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Unary { operand, .. } => Self::duplicable(operand),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::duplicable(left) && Self::duplicable(right)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "ptr.sub" | "ptr.subtract" | "arm64.add"
            ) =>
            {
                arguments.iter().all(Self::duplicable)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane")
                && !arguments.is_empty() =>
            {
                matches!(
                    arguments[0].kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) && arguments.iter().all(Self::duplicable)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                Self::duplicable(receiver)
            }
            _ => Self::is_metadata_constant(value),
        }
    }

    fn box_phi_operands(
        r#box: &ExprRef,
        assignment_counts: &IndexMap<i32, i32>,
        uniform: &IndexSet<i32>,
        definitions: &Definitions,
    ) -> Vec<i32> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &r#box.kind else {
            return Vec::new();
        };
        [0usize, 1]
            .into_iter()
            .filter(|index| {
                matches!(&arguments[*index].kind, SemanticExpressionKind::Local { .. })
                    && matches!(&Self::copied_from(&arguments[*index], definitions).kind,
                        SemanticExpressionKind::Local { id, .. }
                    if assignment_counts.get(id).copied().unwrap_or(0) >= 2 && !uniform.contains(id))
            })
            .map(|index| index as i32)
            .collect()
    }

    /// 只赋值一次、赋的是另一颗局部的拷贝链往上走到头。
    fn copied_from(value: &SemanticExpression, definitions: &Definitions) -> ExprRef {
        let mut current = Arc::new(value.clone());
        for _ in 0..4 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let Some(defined) = definitions.get(id) else {
                break;
            };
            if !matches!(defined.kind, SemanticExpressionKind::Local { .. }) {
                break;
            }
            current = defined.clone();
        }
        current
    }

    #[allow(clippy::too_many_arguments)]
    fn arm_box_call(
        original: &SemanticStatement,
        r#box: &ExprRef,
        operands: &[i32],
        uniform: &IndexSet<i32>,
        arm: &[SemanticStatement],
        definitions: &Definitions,
        reaching: &ReachingValues,
        head: i32,
    ) -> Option<SemanticStatement> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &r#box.kind else {
            return None;
        };
        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
        for index in [0usize, 1] {
            if operands.contains(&(index as i32)) {
                continue;
            }
            if let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                && uniform.contains(id)
                && let Some(assigned) = Self::last_assignment(arm, *id)
            {
                new_arguments[index] = (*assign_value(&arm[assigned])).clone();
            }
        }
        for index in operands {
            let index = *index as usize;
            let SemanticExpressionKind::Local { id: local_id, .. } = &arguments[index].kind else {
                return None;
            };
            if index == 0 {
                let klass = Self::class_in_arm(*local_id, arm, arm.len(), reaching, head, 0)?;
                new_arguments[index] = (*klass).clone();
                continue;
            }
            let at = Self::last_assignment(arm, *local_id)?;
            let value = assign_value(&arm[at]);
            let read: IndexSet<i32> = SemanticExpressionWalk::all(Some(&value))
                .iter()
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .collect();
            if !Self::is_address(&value, definitions, 0)
                || arm[at + 1..].iter().any(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if read.contains(id)))
                })
            {
                return None;
            }
            new_arguments[index] = (*value).clone();
        }
        let moved = Self::with_intrinsic_arguments(r#box, Arc::from(new_arguments));
        match &original.kind {
            SemanticStatementKind::Assign { target, .. } => Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: moved,
                },
                evidence: original.evidence.clone(),
            }),
            SemanticStatementKind::Expression { .. } => Some(SemanticStatement {
                kind: SemanticStatementKind::Expression { value: moved },
                evidence: original.evidence.clone(),
            }),
            _ => None,
        }
    }

    fn class_in_arm(
        local_id: i32,
        arm: &[SemanticStatement],
        before: usize,
        reaching: &ReachingValues,
        head: i32,
        depth: i32,
    ) -> Option<ExprRef> {
        if depth > 6 {
            return None;
        }
        for index in (0..before).rev() {
            let SemanticStatementKind::Assign { target, value } = &arm[index].kind else {
                continue;
            };
            if !matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                continue;
            }
            if let SemanticExpressionKind::Local { id: copied_id, .. } = &value.kind {
                return Self::class_in_arm(*copied_id, arm, index, reaching, head, depth + 1);
            }
            if !Self::is_metadata_constant(value) {
                return None;
            }
            // usage 槽的地址只是这次读的来历；装着它的寄存器后来改写过的话不带着它。
            let read: IndexSet<i32> = SemanticExpressionWalk::all(Some(value))
                .iter()
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                })
                .collect();
            let reassigned = arm[index + 1..].iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if read.contains(id)))
            });
            return Some(if reassigned {
                Self::detached(value)
            } else {
                value.clone()
            });
        }
        let mut agreed: Option<ExprRef> = None;
        for definition in reaching.at_entry(local_id, head) {
            let Some(constant) = definition else {
                return None;
            };
            let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &constant.kind else {
                return None;
            };
            if !Self::is_metadata_constant(&constant) {
                return None;
            }
            if agreed.as_ref().is_some_and(|agreed| {
                matches!(&agreed.kind, SemanticExpressionKind::RuntimeIntrinsic { name: agreed_name, .. } if agreed_name != name)
            }) {
                return None;
            }
            agreed = Some(constant.clone());
        }
        agreed.map(|agreed| Self::detached(&agreed))
    }

    fn detached(constant: &ExprRef) -> ExprRef {
        match &constant.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
                ..
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
                ty: constant.ty.clone(),
                evidence: constant.evidence.clone(),
            }),
            _ => constant.clone(),
        }
    }

    fn last_assignment(statements: &[SemanticStatement], local: i32) -> Option<usize> {
        statements.iter().rposition(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local))
        })
    }

    fn writes_memory(statement: &SemanticStatement) -> bool {
        matches!(
            statement.kind,
            SemanticStatementKind::StoreIntrinsic { .. } | SemanticStatementKind::Throw { .. }
        ) || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
            if !matches!(target.kind, SemanticExpressionKind::Local { .. }))
            || SemanticExpressionWalk::all_statement(statement).iter().any(|item| {
                matches!(item.kind, SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. })
                    || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.starts_with("call.") || name.starts_with("store.") || name.starts_with("il2cpp."))
            })
    }

    fn trace(join: i32, message: &str) {
        if crate::cached_env!("IL2CPP_TRACE_SUNKCALL") == Some("1") {
            eprintln!("[sunkcall] B{}: {}", join, message);
        }
    }

    fn with_hidden(
        call: &ExprRef,
        hidden: Option<ExprRef>,
        _keep_offset_of: Option<i32>,
    ) -> ExprRef {
        let SemanticExpressionKind::Call { .. } = &call.kind else {
            return call.clone();
        };
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &call.kind
        else {
            unreachable!()
        };
        let clear_offset = hidden.is_none();
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden,
                runtime_method_stack_offset: if clear_offset {
                    None
                } else {
                    *runtime_method_stack_offset
                },
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    fn with_call_children(
        call: &ExprRef,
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
        } = &call.kind
        else {
            return call.clone();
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
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    fn with_intrinsic_arguments(
        intrinsic: &ExprRef,
        arguments: Arc<[SemanticExpression]>,
    ) -> ExprRef {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
            ..
        } = &intrinsic.kind
        else {
            return intrinsic.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments,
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
            ty: intrinsic.ty.clone(),
            evidence: intrinsic.evidence.clone(),
        })
    }
}

fn assign_value(statement: &SemanticStatement) -> ExprRef {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => value.clone(),
        _ => unreachable!("last_assignment only matches Assign"),
    }
}

fn holder_id(holder: &ExprRef) -> i32 {
    match &holder.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

/// 一颗局部在各块入口上的到达定义（可能到达口径）。
struct ReachingValues {
    successors: IndexMap<i32, Vec<i32>>,
    solved: std::cell::RefCell<IndexMap<i32, IndexMap<i32, IndexSet<Option<ExprRef>>>>>,
    method: SemanticMethod,
}

impl ReachingValues {
    fn new(method: &SemanticMethod) -> Self {
        Self {
            successors: SemanticReachability::liveness_successors(&method.blocks),
            solved: std::cell::RefCell::new(IndexMap::new()),
            method: method.clone(),
        }
    }

    fn at_entry(&self, local: i32, block: i32) -> Vec<Option<ExprRef>> {
        let mut solved = self.solved.borrow_mut();
        let entries = solved.entry(local).or_insert_with(|| self.solve(local));
        entries
            .get(&block)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default()
    }

    fn solve(&self, local: i32) -> IndexMap<i32, IndexSet<Option<ExprRef>>> {
        let mut last: IndexMap<i32, ExprRef> = IndexMap::new();
        for block in &self.method.blocks {
            for statement in block.statements.iter().rev() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                {
                    last.insert(block.id, value.clone());
                    break;
                }
            }
        }
        let mut entries: IndexMap<i32, IndexSet<Option<ExprRef>>> = self
            .method
            .blocks
            .iter()
            .map(|block| (block.id, IndexSet::new()))
            .collect();
        if let Some(start) = entries.get_mut(&self.method.entry_block_id) {
            start.insert(None);
        }
        let mut pending: VecDeque<i32> = entries.keys().copied().collect();
        let mut queued: IndexSet<i32> = entries.keys().copied().collect();
        while let Some(id) = pending.pop_front() {
            queued.shift_remove(&id);
            let leaving: Vec<Option<ExprRef>> = match last.get(&id) {
                Some(written) => vec![Some(written.clone())],
                None => entries[&id].iter().cloned().collect(),
            };
            let Some(successors) = self.successors.get(&id) else {
                continue;
            };
            for successor in successors.iter().copied().collect::<Vec<_>>() {
                let Some(into) = entries.get_mut(&successor) else {
                    continue;
                };
                let mut grew = false;
                for value in &leaving {
                    grew |= into.insert(value.clone());
                }
                if grew && queued.insert(successor) {
                    pending.push_back(successor);
                }
            }
        }
        entries
    }
}
