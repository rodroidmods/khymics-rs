//! Port of `Khymics.Decompiler/Structuring/StructuredPrivateStructFieldPass.cs` (532 lines):
//! 把私有单字段结构体的字段读写折回「那个被包住的值」本身（<c>this.f.Value = x</c> → <c>this.f = new Wrapper(x)</c>、
//! <c>x = this.f.Value</c> → <c>x = this.f</c>；`this` 的字段和私有字段一样处理、静态字段不处理），
//! 还包括 `Raw16`/字节的四个字节拼成一个四字节结构体、以及把「拆成单个字段的副本」收回成整个结构体。
//! 字段在当前类里声明就不折（当前类的字段没被包上一层）；只读局部（foreach 元素、using 资源）不许写。
//!
//! NOTE(port): C# 里 `context.FieldLookup as IDeclaredFieldAccessibility` / `as IInlinedAccessorPolicy`
//! 的向下转型在 Rust 里以显式槽位承载（`with_lookups`，默认 `None`），找不到槽位等价于转型失败。
//! `RawValueReinterpretationFolding` 的 `TryCollapseSoleFieldCopy` / `TryUnwrapSoleFieldForType` /
//! `TryCollapseSoleFieldExpression` / `TryRewriteStructuredTarget` 在已落地的 Rust 文件里还是私有
//! <c>fn</c>（未公开），这里以 NOTE(port) 桩承载（恒等 / `None`）；公开的 `try_rewrite_structured_expr`
//! 内部仍会跑 `try_collapse_sole_field_new_object`，故「收回整结构体」的新对象折叠仍生效。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, CallDispatch, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticLocalRenumbering, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::inlined_accessors::{
    IInlinedAccessorPolicy, InlinedAccessorBodies, InlinedTransformingSetter,
};
use crate::semantics::raw_value_reinterpretation_folding::{
    RawValueReinterpretationFolding, try_collapse_sole_field_copy,
    try_collapse_sole_field_new_object, try_rewrite_private_field, try_unwrap_sole_field_for_type,
};
use crate::semantics::semantic_resolvers::{IDeclaredFieldAccessibility, IInstanceFieldLookup};

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredPrivateStructFieldPass : IStructuredResugaringPass`。
pub struct StructuredPrivateStructFieldPass {
    accessibility: Option<Arc<dyn IDeclaredFieldAccessibility + Send + Sync>>,
    policy: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
}

impl Default for StructuredPrivateStructFieldPass {
    fn default() -> Self {
        Self::new()
    }
}

impl StructuredPrivateStructFieldPass {
    pub fn new() -> Self {
        Self {
            accessibility: None,
            policy: None,
        }
    }

    /// 槽位装配（组件遍 sibling 约定）：C# 的 `context.FieldLookup as …` 下转。
    pub fn with_lookups(
        mut self,
        accessibility: Option<Arc<dyn IDeclaredFieldAccessibility + Send + Sync>>,
        policy: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
    ) -> Self {
        self.accessibility = accessibility;
        self.policy = policy;
        self
    }
}

impl IStructuredResugaringPass for StructuredPrivateStructFieldPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.as_ref() else {
            return body;
        };
        let accessibility_face = self
            .accessibility
            .clone()
            .or_else(|| context.declared_access.clone());
        let policy_face = self
            .policy
            .clone()
            .or_else(|| context.accessor_policy.clone());
        let rewriter = Rewriter {
            lookup: lookup.as_ref(),
            accessibility: accessibility_face.as_deref(),
            policy: policy_face.as_deref(),
            declaring: context.semantic.method.declaring_type.clone(),
            return_type: context.semantic.return_type.clone(),
            changed: Cell::new(false),
        };
        let next_local = Cell::new(rewriter.next_local_id(&body));
        let rewritten =
            rewriter.rewrite_block(&body, &mut HashSet::new(), &HashSet::new(), &next_local);
        if rewriter.changed.get() {
            Box::new(rewritten)
        } else {
            body
        }
    }
}

struct Rewriter<'a> {
    lookup: &'a dyn IInstanceFieldLookup,
    accessibility: Option<&'a (dyn IDeclaredFieldAccessibility + Send + Sync)>,
    policy: Option<&'a (dyn IInlinedAccessorPolicy + Send + Sync)>,
    declaring: TypeKey,
    return_type: TypeConstraint,
    changed: Cell<bool>,
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn make_block_evidence(
    items: Vec<StructuredStatement>,
    evidence: EvidenceSet,
) -> StructuredStatement {
    StructuredStatement::Block {
        statements: Arc::from(items),
        evidence,
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

impl Rewriter<'_> {
    fn next_local_id(&self, body: &StructuredStatement) -> i32 {
        let mut max = 1;
        for id in StructuredExpressionWalk::count_locals(body).keys() {
            if *id < SemanticLocalRenumbering::NESTED_BASE && *id >= max {
                max = id + 1;
            }
        }
        max
    }

    fn rewrite_block(
        &self,
        block: &StructuredStatement,
        readonly: &mut HashSet<i32>,
        initialized: &HashSet<i32>,
        next_local: &Cell<i32>,
    ) -> StructuredStatement {
        let mut output: Vec<StructuredStatement> = Vec::new();
        let mut block_changed = false;
        let mut scoped_init: HashSet<i32> = initialized.clone();
        for statement in block_items(block) {
            if matches!(statement, StructuredStatement::Label { .. }) {
                scoped_init.clear();
            }
            let mut prefix: Vec<SemanticStatement> = Vec::new();
            let rewritten =
                self.rewrite_statement(&statement, readonly, &scoped_init, &mut prefix, next_local);
            if !prefix.is_empty() {
                block_changed = true;
                output.extend(
                    prefix
                        .into_iter()
                        .map(|plain| StructuredStatement::Semantic {
                            evidence: plain.evidence.clone(),
                            statement: plain,
                        }),
                );
            }
            output.push(rewritten.clone());
            Self::record_initialized_locals(&rewritten, &mut scoped_init);
        }
        if block_changed {
            self.changed.set(true);
            make_block_evidence(output, block.evidence().clone())
        } else {
            block.clone()
        }
    }

    fn record_initialized_locals(statement: &StructuredStatement, initialized: &mut HashSet<i32>) {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return;
        };
        if let SemanticStatementKind::Assign { target, .. } = &sem.kind
            && let Some(id) = local_id(target)
        {
            initialized.insert(id);
        }
        for node in CoreWalk::all_statement(sem) {
            if let SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } = &node.kind
            {
                for (index, argument) in arguments.iter().enumerate() {
                    if index < parameter_types.len()
                        && matches!(
                            &parameter_types[index],
                            TypeConstraint::ManagedByRef {
                                direction: ByRefDirection::Out,
                                ..
                            }
                        )
                        && let Some(id) = local_id(argument)
                    {
                        initialized.insert(id);
                    }
                }
            }
        }
    }

    fn rewrite_statement(
        &self,
        statement: &StructuredStatement,
        readonly: &mut HashSet<i32>,
        initialized: &HashSet<i32>,
        prefix: &mut Vec<SemanticStatement>,
        next_local: &Cell<i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => {
                if let Some(collapsed) =
                    try_collapse_sole_field_copy(statement, self.lookup, &self.declaring)
                {
                    self.changed.set(true);
                    return StructuredStatement::Semantic {
                        statement: collapsed,
                        evidence: evidence.clone(),
                    };
                }
                let mut updated = statement.clone();
                let mut updated_changed = false;
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        let rhs = try_unwrap_sole_field_for_type(
                            value,
                            &target.ty,
                            self.lookup,
                            &self.declaring,
                        )
                        .unwrap_or_else(|| value.clone());
                        let new_value = self.rewrite_expr(&rhs, readonly, prefix, next_local);
                        if let SemanticExpressionKind::Field {
                            key,
                            receiver,
                            is_static,
                        } = &target.kind
                            && (!*is_static || receiver.is_none())
                            && let Some(setter_call) = self.try_fold_setter(
                                statement,
                                key,
                                receiver.clone(),
                                *is_static,
                                &new_value,
                            )
                        {
                            self.changed.set(true);
                            return StructuredStatement::Semantic {
                                statement: setter_call,
                                evidence: evidence.clone(),
                            };
                        }
                        let new_target = if matches!(
                            &target.kind,
                            SemanticExpressionKind::Field {
                                is_static: false,
                                ..
                            }
                        ) {
                            let mut scratch_id = next_local.get();
                            try_rewrite_private_field(
                                target,
                                self.lookup,
                                self.accessibility,
                                self.policy,
                                &self.declaring,
                                prefix,
                                &mut scratch_id,
                                Some(readonly),
                            )
                            .unwrap_or_else(|| target.clone())
                        } else {
                            self.rewrite_expr(target, readonly, prefix, next_local)
                        };
                        updated_changed =
                            !(Arc::ptr_eq(&new_value, value) && Arc::ptr_eq(&new_target, target));
                        if updated_changed {
                            updated = SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: new_target,
                                    value: new_value,
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    SemanticStatementKind::Return {
                        value: Some(ret_val),
                    } => {
                        let unwrapped = try_unwrap_sole_field_for_type(
                            ret_val,
                            &self.return_type,
                            self.lookup,
                            &self.declaring,
                        )
                        .unwrap_or_else(|| ret_val.clone());
                        let new_ret = self.rewrite_expr(&unwrapped, readonly, prefix, next_local);
                        updated_changed = !Arc::ptr_eq(&new_ret, ret_val);
                        if updated_changed {
                            updated = SemanticStatement {
                                kind: SemanticStatementKind::Return {
                                    value: Some(new_ret),
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    SemanticStatementKind::Expression { value } => {
                        let new_value = self.rewrite_expr(value, readonly, prefix, next_local);
                        updated_changed = !Arc::ptr_eq(&new_value, value);
                        if updated_changed {
                            updated = SemanticStatement {
                                kind: SemanticStatementKind::Expression { value: new_value },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    SemanticStatementKind::Throw {
                        value,
                        runtime_raised,
                        is_rethrow,
                    } => {
                        let new_value = self.rewrite_expr(value, readonly, prefix, next_local);
                        updated_changed = !Arc::ptr_eq(&new_value, value);
                        if updated_changed {
                            updated = SemanticStatement {
                                kind: SemanticStatementKind::Throw {
                                    value: new_value,
                                    runtime_raised: *runtime_raised,
                                    is_rethrow: *is_rethrow,
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } => {
                        let new_condition =
                            self.rewrite_expr(condition, readonly, prefix, next_local);
                        updated_changed = !Arc::ptr_eq(&new_condition, condition);
                        if updated_changed {
                            updated = SemanticStatement {
                                kind: SemanticStatementKind::ConditionalBranch {
                                    condition: new_condition,
                                    true_block: *true_block,
                                    false_block: *false_block,
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    SemanticStatementKind::IndirectBranch { target } => {
                        let new_target = self.rewrite_expr(target, readonly, prefix, next_local);
                        updated_changed = !Arc::ptr_eq(&new_target, target);
                        if updated_changed {
                            updated = SemanticStatement {
                                kind: SemanticStatementKind::IndirectBranch { target: new_target },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    SemanticStatementKind::StoreIntrinsic {
                        name,
                        arguments,
                        access_width,
                        value_count,
                        zero_from,
                    } => {
                        let mut args_changed = false;
                        let mut new_arguments: Vec<SemanticExpression> =
                            Vec::with_capacity(arguments.len());
                        for argument in arguments.iter() {
                            let item_arc = Arc::new(argument.clone());
                            let rewritten =
                                self.rewrite_expr(&item_arc, readonly, prefix, next_local);
                            args_changed |= !Arc::ptr_eq(&rewritten, &item_arc);
                            new_arguments.push((*rewritten).clone());
                        }
                        updated_changed = args_changed;
                        if args_changed {
                            updated = SemanticStatement {
                                kind: SemanticStatementKind::StoreIntrinsic {
                                    name: name.clone(),
                                    arguments: Arc::from(new_arguments),
                                    access_width: *access_width,
                                    value_count: *value_count,
                                    zero_from: *zero_from,
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    _ => {}
                }
                if updated_changed {
                    self.changed.set(true);
                    StructuredStatement::Semantic {
                        statement: updated,
                        evidence: evidence.clone(),
                    }
                } else {
                    StructuredStatement::Semantic {
                        statement: statement.clone(),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::Block { .. } => {
                self.rewrite_block(statement, readonly, initialized, next_local)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let new_condition = self.rewrite_expr(condition, readonly, prefix, next_local);
                let new_then = self.rewrite_block(then, readonly, initialized, next_local);
                let new_else = otherwise.as_ref().map(|otherwise| {
                    Box::new(self.rewrite_block(otherwise, readonly, initialized, next_local))
                });
                let any_changed = !Arc::ptr_eq(&new_condition, condition)
                    || new_then != **then
                    || new_else.as_deref() != otherwise.as_deref();
                if any_changed {
                    self.changed.set(true);
                }
                StructuredStatement::If {
                    condition: new_condition,
                    then: Box::new(new_then),
                    otherwise: new_else,
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.rewrite_block(body, readonly, initialized, next_local)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.rewrite_block(body, readonly, initialized, next_local)),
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
                body: Box::new(self.rewrite_block(body, readonly, initialized, next_local)),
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
            } => {
                let item_id = item.as_ref().and_then(|item| local_id(item));
                let added = item_id.is_some_and(|id| readonly.insert(id));
                let new_body = self.rewrite_block(body, readonly, initialized, next_local);
                if added && let Some(id) = item_id {
                    readonly.remove(&id);
                }
                StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let resource_id = local_id(resource);
                let added = resource_id.is_some_and(|id| readonly.insert(id));
                let new_body = self.rewrite_block(body, readonly, initialized, next_local);
                if added && let Some(id) = resource_id {
                    readonly.remove(&id);
                }
                StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let new_selector = self.rewrite_expr(selector, readonly, prefix, next_local);
                let new_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|case| match case {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(self.rewrite_block(
                                body,
                                readonly,
                                initialized,
                                next_local,
                            )),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect();
                let new_default = self.rewrite_block(default, readonly, initialized, next_local);
                let any_changed = !Arc::ptr_eq(&new_selector, selector)
                    || new_cases.iter().zip(cases.iter()).any(|(a, b)| a != b)
                    || new_default != **default;
                if any_changed {
                    self.changed.set(true);
                }
                StructuredStatement::Switch {
                    selector: new_selector,
                    cases: Arc::from(new_cases),
                    default: Box::new(new_default),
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
            } => {
                let new_body = self.rewrite_block(body, readonly, initialized, next_local);
                let new_handler = self.rewrite_block(handler, readonly, initialized, next_local);
                let new_catches: Vec<CatchClause> = if catches.is_empty() {
                    catches.iter().cloned().collect()
                } else {
                    catches
                        .iter()
                        .map(|clause| CatchClause {
                            body: Box::new(self.rewrite_block(
                                &clause.body,
                                readonly,
                                initialized,
                                next_local,
                            )),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.clone(),
                        })
                        .collect()
                };
                let new_finally = finally.as_ref().map(|finally| {
                    Box::new(self.rewrite_block(finally, readonly, initialized, next_local))
                });
                let any_changed = new_body != **body
                    || new_handler != **handler
                    || new_catches.iter().zip(catches.iter()).any(|(a, b)| a != b)
                    || new_finally.as_deref() != finally.as_deref();
                if any_changed {
                    self.changed.set(true);
                }
                StructuredStatement::Try {
                    body: Box::new(new_body),
                    handler: Box::new(new_handler),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: Arc::from(new_catches),
                    finally: new_finally,
                    is_fault: *is_fault,
                }
            }
            _ => statement.clone(),
        }
    }

    fn rewrite_expr(
        &self,
        expression: &Arc<SemanticExpression>,
        readonly: &HashSet<i32>,
        prefix: &mut Vec<SemanticStatement>,
        next_local: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let pre_collapsed =
            try_collapse_sole_field_new_object(expression, self.lookup, &self.declaring)
                .unwrap_or_else(|| expression.clone());
        self.rewrite_expr_core(&pre_collapsed, true, readonly, prefix, next_local)
    }

    fn rewrite_list(
        &self,
        items: &Arc<[SemanticExpression]>,
        allow_hoist: bool,
        readonly: &HashSet<i32>,
        prefix: &mut Vec<SemanticStatement>,
        next_local: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        let mut changed = false;
        let mut rewritten_items: Vec<SemanticExpression> = Vec::with_capacity(items.len());
        for item in items.iter() {
            let item_arc = Arc::new(item.clone());
            let rewritten =
                self.rewrite_expr_core(&item_arc, allow_hoist, readonly, prefix, next_local);
            changed |= !Arc::ptr_eq(&rewritten, &item_arc);
            rewritten_items.push((*rewritten).clone());
        }
        if changed {
            Arc::from(rewritten_items)
        } else {
            items.clone()
        }
    }

    fn rewrite_expr_core(
        &self,
        expression: &Arc<SemanticExpression>,
        allow_hoist: bool,
        readonly: &HashSet<i32>,
        prefix: &mut Vec<SemanticStatement>,
        next_local: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let rewritten: Arc<SemanticExpression> = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let logical = matches!(operator.as_ref(), "&&" | "||");
                let new_left =
                    self.rewrite_expr_core(left, allow_hoist, readonly, prefix, next_local);
                let new_right = self.rewrite_expr_core(
                    right,
                    allow_hoist && !logical,
                    readonly,
                    prefix,
                    next_local,
                );
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::Binary { left, right, .. } = &mut rebuilt.kind {
                        *left = new_left;
                        *right = new_right;
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let new_operand =
                    self.rewrite_expr_core(operand, allow_hoist, readonly, prefix, next_local);
                if Arc::ptr_eq(&new_operand, operand) {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::Unary { operand, .. } = &mut rebuilt.kind {
                        *operand = new_operand;
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let new_receiver =
                    self.rewrite_expr_core(receiver, allow_hoist, readonly, prefix, next_local);
                if Arc::ptr_eq(&new_receiver, receiver) {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::Field { receiver, .. } = &mut rebuilt.kind {
                        *receiver = Some(new_receiver);
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array =
                    self.rewrite_expr_core(array, allow_hoist, readonly, prefix, next_local);
                let new_index =
                    self.rewrite_expr_core(index, allow_hoist, readonly, prefix, next_local);
                let new_second = second.as_ref().map(|second| {
                    self.rewrite_expr_core(second, allow_hoist, readonly, prefix, next_local)
                });
                let new_extra: Vec<SemanticExpression> = extra_indices
                    .iter()
                    .map(|extra| {
                        let extra_arc = Arc::new(extra.clone());
                        (*self.rewrite_expr_core(
                            &extra_arc,
                            allow_hoist,
                            readonly,
                            prefix,
                            next_local,
                        ))
                        .clone()
                    })
                    .collect();
                let unchanged = Arc::ptr_eq(&new_array, array)
                    && Arc::ptr_eq(&new_index, index)
                    && new_second
                        .as_ref()
                        .zip(second.as_ref())
                        .map(|(a, b)| Arc::ptr_eq(a, b))
                        .unwrap_or_else(|| new_second.is_none() && second.is_none());
                if unchanged {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::ArrayElement {
                        array,
                        index,
                        second,
                        extra_indices,
                    } = &mut rebuilt.kind
                    {
                        *array = new_array;
                        *index = new_index;
                        *second = new_second;
                        *extra_indices = Arc::from(new_extra);
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let new_receiver = receiver.as_ref().map(|receiver| {
                    self.rewrite_expr_core(receiver, allow_hoist, readonly, prefix, next_local)
                });
                let new_arguments =
                    self.rewrite_list(arguments, allow_hoist, readonly, prefix, next_local);
                let unchanged = new_receiver
                    .as_ref()
                    .zip(receiver.as_ref())
                    .map(|(a, b)| Arc::ptr_eq(a, b))
                    .unwrap_or_else(|| new_receiver.is_none() && receiver.is_none())
                    && Arc::ptr_eq(&new_arguments, arguments);
                if unchanged {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        ..
                    } = &mut rebuilt.kind
                    {
                        *receiver = new_receiver;
                        *arguments = new_arguments;
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let new_arguments =
                    self.rewrite_list(arguments, allow_hoist, readonly, prefix, next_local);
                if Arc::ptr_eq(&new_arguments, arguments) {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::NewObject { arguments, .. } = &mut rebuilt.kind {
                        *arguments = new_arguments;
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "cselect" | "ssa.select") && arguments.len() == 3 => {
                let condition_arc = Arc::new(arguments[0].clone());
                let yes_arc = Arc::new(arguments[1].clone());
                let no_arc = Arc::new(arguments[2].clone());
                let new_condition = self.rewrite_expr_core(
                    &condition_arc,
                    allow_hoist,
                    readonly,
                    prefix,
                    next_local,
                );
                let new_yes = self.rewrite_expr_core(&yes_arc, false, readonly, prefix, next_local);
                let new_no = self.rewrite_expr_core(&no_arc, false, readonly, prefix, next_local);
                if Arc::ptr_eq(&new_condition, &condition_arc)
                    && Arc::ptr_eq(&new_yes, &yes_arc)
                    && Arc::ptr_eq(&new_no, &no_arc)
                {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                        &mut rebuilt.kind
                    {
                        *arguments = Arc::from(vec![
                            (*new_condition).clone(),
                            (*new_yes).clone(),
                            (*new_no).clone(),
                        ]);
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let new_arguments =
                    self.rewrite_list(arguments, allow_hoist, readonly, prefix, next_local);
                if Arc::ptr_eq(&new_arguments, arguments) {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                        &mut rebuilt.kind
                    {
                        *arguments = new_arguments;
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::Await {
                expression: operand,
            } => {
                let new_operand =
                    self.rewrite_expr_core(operand, allow_hoist, readonly, prefix, next_local);
                if Arc::ptr_eq(&new_operand, operand) {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::Await { expression } = &mut rebuilt.kind {
                        *expression = new_operand;
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::AddressOf { target } => {
                let new_target =
                    self.rewrite_expr_core(target, allow_hoist, readonly, prefix, next_local);
                if Arc::ptr_eq(&new_target, target) {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::AddressOf { target } = &mut rebuilt.kind {
                        *target = new_target;
                    }
                    Arc::new(rebuilt)
                }
            }
            SemanticExpressionKind::Dereference { pointer } => {
                let new_pointer =
                    self.rewrite_expr_core(pointer, allow_hoist, readonly, prefix, next_local);
                if Arc::ptr_eq(&new_pointer, pointer) {
                    expression.clone()
                } else {
                    let mut rebuilt = (**expression).clone();
                    if let SemanticExpressionKind::Dereference { pointer } = &mut rebuilt.kind {
                        *pointer = new_pointer;
                    }
                    Arc::new(rebuilt)
                }
            }
            _ => expression.clone(),
        };

        if allow_hoist {
            let mut next = next_local.get();
            let mapped = RawValueReinterpretationFolding::try_rewrite_structured_expr(
                &rewritten,
                self.lookup,
                self.accessibility,
                self.policy,
                &self.declaring,
                prefix,
                &mut next,
                Some(readonly),
            );
            next_local.set(next);
            mapped.unwrap_or(rewritten)
        } else {
            let mut scratch_prefix: Vec<SemanticStatement> = Vec::new();
            let mut scratch_id = next_local.get();
            let mapped = RawValueReinterpretationFolding::try_rewrite_structured_expr(
                &rewritten,
                self.lookup,
                self.accessibility,
                self.policy,
                &self.declaring,
                &mut scratch_prefix,
                &mut scratch_id,
                Some(readonly),
            );
            match mapped {
                Some(mapped) if scratch_prefix.is_empty() => mapped,
                _ => rewritten,
            }
        }
    }

    fn try_fold_setter(
        &self,
        assign: &SemanticStatement,
        field: &FieldKey,
        receiver: Option<Arc<SemanticExpression>>,
        is_static: bool,
        value: &Arc<SemanticExpression>,
    ) -> Option<SemanticStatement> {
        if TypeKey::same_definition(&field.declaring_type, &self.declaring) {
            return None;
        }
        let policy = self.policy?;
        for candidate in policy.find_transforming_setters(field, is_static, &self.declaring) {
            let InlinedTransformingSetter {
                method,
                value_template,
                parameter_type,
            } = candidate;
            if let Some(matched) =
                InlinedAccessorBodies::try_unify_parameter_template(&value_template, value)
            {
                let display_name: Arc<str> = Arc::from(method.name.as_ref());
                let call = SemanticExpression::new(
                    SemanticExpressionKind::Call {
                        method: Some(method),
                        display_name,
                        receiver,
                        arguments: Arc::from(vec![(*matched).clone()]),
                        dispatch: CallDispatch::Direct,
                        parameter_types: Arc::from(vec![parameter_type]),
                        structure_return: None,
                        hidden_method_info: None,
                        inlined_accessor: InlinedAccessorKind::Setter,
                        inlined_field: Some(field.clone()),
                        runtime_method_stack_offset: None,
                        generic_arguments_proven: false,
                        instance_value_return: None,
                        usage_instance: None,
                        receiver_read: None,
                        limited_argument: None,
                        is_fully_shared_callee: false,
                        shared_generic_pointer_param_mask: 0,
                    },
                    TypeConstraint::ManagedValue {
                        ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                        evidence: assign.evidence.clone(),
                    },
                    assign.evidence.clone(),
                );
                return Some(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(call),
                    },
                    evidence: assign.evidence.clone(),
                });
            }
        }
        None
    }
}
