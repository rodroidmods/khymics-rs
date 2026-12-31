//! Port of `Khymics.Decompiler/Structuring/StructuredWidthMaskPass.cs` (899 lines):
//! 结构化之后再剥一次整宽相与，并把 `t = c` 的纯拷贝代回使用点。
//!
//! 语义层已经收过一遍，但内联 / 作用域提升之后还会长出 `x8 = 65535 & chars`，
//! 发射层若按掩码的 i32 类型去套目标 `char`，就会写成 `char character = (char)chars`。
//! 必须先证明操作数是字符，不能把任意 `ushort & 0xFFFF` 收成 char。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};

use crate::semantics::integer_width_masks::IntegerWidthMasks;
use crate::semantics::semantic_definitions::SemanticDefinitions;

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_labels::StructuredLabels;
use super::structured_liveness::StructuredLiveness;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredWidthMaskPass : IStructuredResugaringPass`。
pub struct StructuredWidthMaskPass;

impl Default for StructuredWidthMaskPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredWidthMaskPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_block(
        block: &StructuredStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        characters: &IndexSet<i32>,
    ) -> StructuredStatement {
        match block {
            StructuredStatement::Block { statements, .. } => StructuredStatementFactory::block(
                statements
                    .iter()
                    .map(|statement| Self::rewrite_nested(statement, definitions, characters)),
            ),
            _ => Self::rewrite_nested(block, definitions, characters),
        }
    }

    fn rewrite_nested(
        statement: &StructuredStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        characters: &IndexSet<i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => {
                Self::rewrite_block(statement, definitions, characters)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Self::rewrite_expr(condition, definitions, characters),
                then: Box::new(Self::rewrite_block(then, definitions, characters)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::rewrite_block(otherwise, definitions, characters))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Self::rewrite_expr(condition, definitions, characters),
                body: Box::new(Self::rewrite_block(body, definitions, characters)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, definitions, characters)),
                condition: Self::rewrite_expr(condition, definitions, characters),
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
                initializer: Self::rewrite_semantic(initializer, definitions, characters),
                condition: Self::rewrite_expr(condition, definitions, characters),
                iterator: Self::rewrite_semantic(iterator, definitions, characters),
                body: Box::new(Self::rewrite_block(body, definitions, characters)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers
                    .iter()
                    .map(|extra| Self::rewrite_semantic(extra, definitions, characters))
                    .collect(),
                extra_iterators: extra_iterators
                    .iter()
                    .map(|extra| Self::rewrite_semantic(extra, definitions, characters))
                    .collect(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: Self::rewrite_expr(collection, definitions, characters),
                body: Box::new(Self::rewrite_block(body, definitions, characters)),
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
                initializer: Self::rewrite_expr(initializer, definitions, characters),
                body: Box::new(Self::rewrite_block(body, definitions, characters)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: Self::rewrite_expr(selector, definitions, characters),
                cases: cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = case
                        else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches
                                .iter()
                                .map(|m| {
                                    (*Self::rewrite_expr(
                                        &Arc::new(m.clone()),
                                        definitions,
                                        characters,
                                    ))
                                    .clone()
                                })
                                .collect(),
                            body: Box::new(Self::rewrite_block(body, definitions, characters)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect(),
                default: Box::new(Self::rewrite_block(default, definitions, characters)),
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
                body: Box::new(Self::rewrite_block(body, definitions, characters)),
                handler: Box::new(Self::rewrite_block(handler, definitions, characters)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches
                    .iter()
                    .map(|clause| CatchClause {
                        body: Box::new(Self::rewrite_block(&clause.body, definitions, characters)),
                        evidence: clause.evidence.clone(),
                        exception: clause.exception.clone(),
                        catch_type: clause.catch_type.clone(),
                        filter: clause
                            .filter
                            .as_ref()
                            .map(|filter| Self::rewrite_expr(filter, definitions, characters)),
                    })
                    .collect(),
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::rewrite_block(fin, definitions, characters))),
                is_fault: *is_fault,
            },
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::rewrite_semantic(statement, definitions, characters),
                evidence: evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_semantic(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        characters: &IndexSet<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_expr(value, definitions, characters),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_expr(value, definitions, characters),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expr(value, definitions, characters)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw { value, .. } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_expr(value, definitions, characters),
                    runtime_raised: matches!(
                        statement.kind,
                        SemanticStatementKind::Throw {
                            runtime_raised: true,
                            ..
                        }
                    ),
                    is_rethrow: matches!(
                        statement.kind,
                        SemanticStatementKind::Throw {
                            is_rethrow: true,
                            ..
                        }
                    ),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_expr(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        characters: &IndexSet<i32>,
    ) -> Arc<SemanticExpression> {
        let rewritten = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_expr(left, definitions, characters),
                    right: Self::rewrite_expr(right, definitions, characters),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_expr(operand, definitions, characters),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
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
            } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::Call {
                    receiver: call_receiver,
                    arguments: call_arguments,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *call_receiver = receiver
                    .as_ref()
                    .map(|receiver| Self::rewrite_expr(receiver, definitions, characters));
                *call_arguments = arguments
                    .iter()
                    .map(|argument| {
                        (*Self::rewrite_expr(&Arc::new(argument.clone()), definitions, characters))
                            .clone()
                    })
                    .collect();
                let _ = (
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
                );
                Arc::new(cloned)
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::Field {
                    receiver: field_receiver,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                let _ = (key, is_static);
                *field_receiver = receiver
                    .as_ref()
                    .map(|receiver| Self::rewrite_expr(receiver, definitions, characters));
                Arc::new(cloned)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite_expr(array, definitions, characters),
                    index: Self::rewrite_expr(index, definitions, characters),
                    second: second
                        .as_ref()
                        .map(|trailing| Self::rewrite_expr(trailing, definitions, characters)),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: intrinsic_arguments,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                let _ = name;
                *intrinsic_arguments = arguments
                    .iter()
                    .map(|argument| {
                        (*Self::rewrite_expr(&Arc::new(argument.clone()), definitions, characters))
                            .clone()
                    })
                    .collect();
                Arc::new(cloned)
            }
            _ => expression.clone(),
        };

        IntegerWidthMasks::try_peel(
            &rewritten,
            Some(&|operand: &SemanticExpression| {
                IntegerWidthMasks::is_character_like(operand, Some(definitions), Some(characters))
            }),
        )
        .unwrap_or(rewritten)
    }

    fn collect_assigns(
        statement: &StructuredStatement,
        definitions: &mut IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                for nested in statements.iter() {
                    Self::collect_assigns(nested, definitions);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_assigns(then, definitions);
                if let Some(otherwise) = otherwise {
                    Self::collect_assigns(otherwise, definitions);
                }
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::collect_assigns(body, definitions);
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                Self::note_assign(initializer, definitions);
                Self::collect_assigns(body, definitions);
                Self::note_assign(iterator, definitions);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = case {
                        Self::collect_assigns(body, definitions);
                    }
                }
                Self::collect_assigns(default, definitions);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_assigns(body, definitions);
                Self::collect_assigns(handler, definitions);
            }
            StructuredStatement::Semantic { statement, .. } => {
                Self::note_assign(statement, definitions);
            }
            _ => {}
        }
    }

    fn note_assign(
        statement: &SemanticStatement,
        definitions: &mut IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
            definitions.entry(*id).or_insert_with(|| value.clone());
        }
    }

    fn character_locals(
        body: &StructuredStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> IndexSet<i32> {
        let mut assigns: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        Self::collect_character_assigns(body, &mut assigns);
        let mut characters: IndexSet<i32> = IndexSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (id, values) in assigns.iter() {
                if !characters.insert(*id) {
                    continue;
                }

                if !values.iter().all(|value| {
                    IntegerWidthMasks::is_character_like(
                        value,
                        Some(definitions),
                        Some(&characters),
                    )
                }) {
                    characters.shift_remove(id);
                    continue;
                }

                changed = true;
            }
        }

        characters
    }

    fn collect_character_assigns(
        statement: &StructuredStatement,
        assigns: &mut IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    ) {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                for nested in statements.iter() {
                    Self::collect_character_assigns(nested, assigns);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_character_assigns(then, assigns);
                if let Some(otherwise) = otherwise {
                    Self::collect_character_assigns(otherwise, assigns);
                }
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::collect_character_assigns(body, assigns);
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                extra_initializers,
                extra_iterators,
                ..
            } => {
                Self::note_character_assign(initializer, assigns);
                for extra in extra_initializers.iter() {
                    Self::note_character_assign(extra, assigns);
                }
                Self::collect_character_assigns(body, assigns);
                Self::note_character_assign(iterator, assigns);
                for extra in extra_iterators.iter() {
                    Self::note_character_assign(extra, assigns);
                }
            }
            StructuredStatement::ForEach { body, .. } => {
                Self::collect_character_assigns(body, assigns);
            }
            StructuredStatement::Using { body, .. } => {
                Self::collect_character_assigns(body, assigns);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = case {
                        Self::collect_character_assigns(body, assigns);
                    }
                }
                Self::collect_character_assigns(default, assigns);
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::collect_character_assigns(body, assigns);
                Self::collect_character_assigns(handler, assigns);
                for clause in catches.iter() {
                    Self::collect_character_assigns(&clause.body, assigns);
                }
                if let Some(fin) = finally {
                    Self::collect_character_assigns(fin, assigns);
                }
            }
            StructuredStatement::Semantic { statement, .. } => {
                Self::note_character_assign(statement, assigns);
            }
            _ => {}
        }
    }

    fn note_character_assign(
        statement: &SemanticStatement,
        assigns: &mut IndexMap<i32, Vec<Arc<SemanticExpression>>>,
    ) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return;
        };
        assigns.entry(*id).or_default().push(value.clone());
    }

    fn propagate_copies(body: &StructuredStatement) -> StructuredStatement {
        let mut gotos: IndexMap<Arc<str>, i32> = IndexMap::new();
        StructuredLabels::count_gotos(body, &mut gotos);
        let captured = StructuredLiveness::collect_captured(body);
        let rewritten = Self::propagate_block(body, &gotos, &captured);
        Self::drop_unused_copies(&rewritten, &captured)
    }

    fn propagate_block(
        block: &StructuredStatement,
        gotos: &IndexMap<Arc<str>, i32>,
        captured: &HashSet<i32>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return Self::propagate_nested(block, gotos, captured);
        };
        let flattened = StructuredBlocks::flatten(&StructuredStatementFactory::block(
            statements
                .iter()
                .map(|statement| Self::propagate_nested(statement, gotos, captured)),
        ));
        let StructuredStatement::Block {
            statements: flat_statements,
            ..
        } = flattened
        else {
            return flattened;
        };
        let mut statements: Vec<StructuredStatement> = flat_statements.iter().cloned().collect();
        for index in 0..statements.len() {
            let (target_id, target_ty, source, source_ty) = match &statements[index] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target,
                                    value: source,
                                },
                            ..
                        },
                    ..
                } => {
                    let target_id = match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => continue,
                    };
                    let source_id = match &source.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => continue,
                    };
                    let _ = source_id;
                    (
                        target_id,
                        target.ty.clone(),
                        source.clone(),
                        source.ty.clone(),
                    )
                }
                _ => continue,
            };
            let source_id = match &source.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => unreachable!("checked above"),
            };
            if target_id == source_id
                || captured.contains(&target_id)
                || captured.contains(&source_id)
                || !Self::compatible_copy_type(&target_ty, &source_ty)
            {
                continue;
            }

            // 字段写、ref/out 实参也改写局部：值类型局部被部分改写或交给调用之后，t 不再等于 s。
            let mut end = index + 1;
            while end < statements.len()
                && !StructuredLocalWrites::writes(&statements[end], target_id)
                && !StructuredLocalWrites::writes(&statements[end], source_id)
            {
                end += 1;
            }

            if !gotos.is_empty() {
                end = Self::without_foreign_labels(&statements, index + 1, end, gotos);
            }
            for use_index in index + 1..end {
                statements[use_index] =
                    Self::replace_local(&statements[use_index].clone(), target_id, &source);
            }
        }

        StructuredStatementFactory::block(statements)
    }

    fn compatible_copy_type(target: &TypeConstraint, source: &TypeConstraint) -> bool {
        matches!(target, TypeConstraint::Unknown { .. })
            || matches!(source, TypeConstraint::Unknown { .. })
            || TypeConstraintShape::same(Some(target), Some(source))
    }

    /// 拷贝 `t = s` 之后 [start, end) 这段里 t、s 都没被改写。段里的标签若有段外的 goto 进来，
    /// 那条路没走过这次拷贝，传播只能停在那个标签之前；段收窄之后，原先算作段内、实则落在被切掉部分
    /// 的 goto 也成了段外，再查一遍直到不动。goto 全在段内的标签，进来的路径上 t 仍等于 s。
    fn without_foreign_labels(
        statements: &[StructuredStatement],
        start: usize,
        mut end: usize,
        gotos: &IndexMap<Arc<str>, i32>,
    ) -> usize {
        loop {
            let mut inside: IndexMap<Arc<str>, i32> = IndexMap::new();
            for index in start..end {
                StructuredLabels::count_gotos(&statements[index], &mut inside);
            }

            let mut narrowed = end;
            for index in start..end {
                let mut labels: Vec<Arc<str>> = Vec::new();
                StructuredLabels::collect_labels(&statements[index], &mut labels);
                if labels.iter().any(|label| {
                    inside.get(label).copied().unwrap_or(0)
                        != gotos.get(label).copied().unwrap_or(0)
                }) {
                    narrowed = index;
                    break;
                }
            }

            if narrowed == end {
                return end;
            }

            end = narrowed;
        }
    }

    fn propagate_nested(
        statement: &StructuredStatement,
        gotos: &IndexMap<Arc<str>, i32>,
        captured: &HashSet<i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::propagate_block(statement, gotos, captured),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::propagate_block(then, gotos, captured)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::propagate_block(otherwise, gotos, captured))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::propagate_block(body, gotos, captured)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::propagate_block(body, gotos, captured)),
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
                body: Box::new(Self::propagate_block(body, gotos, captured)),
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
                body: Box::new(Self::propagate_block(body, gotos, captured)),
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
                body: Box::new(Self::propagate_block(body, gotos, captured)),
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
                cases: cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = case
                        else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::propagate_block(body, gotos, captured)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect(),
                default: Box::new(Self::propagate_block(default, gotos, captured)),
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
                body: Box::new(Self::propagate_block(body, gotos, captured)),
                handler: Box::new(Self::propagate_block(handler, gotos, captured)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches
                    .iter()
                    .map(|clause| CatchClause {
                        body: Box::new(Self::propagate_block(&clause.body, gotos, captured)),
                        evidence: clause.evidence.clone(),
                        exception: clause.exception.clone(),
                        catch_type: clause.catch_type.clone(),
                        filter: clause.filter.clone(),
                    })
                    .collect(),
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::propagate_block(fin, gotos, captured))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn drop_unused_copies(
        body: &StructuredStatement,
        captured: &HashSet<i32>,
    ) -> StructuredStatement {
        let mut uses: IndexMap<i32, i32> = IndexMap::new();
        Self::count_reads(body, &mut uses);
        Self::drop_unused_block(body, &uses, captured)
    }

    fn drop_unused_block(
        block: &StructuredStatement,
        uses: &IndexMap<i32, i32>,
        captured: &HashSet<i32>,
    ) -> StructuredStatement {
        match block {
            StructuredStatement::Block { statements, .. } => StructuredStatementFactory::block(
                statements
                    .iter()
                    .map(|statement| Self::drop_unused_nested(statement, uses, captured))
                    .filter(|statement| !Self::is_unused_copy(statement, uses, captured)),
            ),
            _ => Self::drop_unused_nested(block, uses, captured),
        }
    }

    fn drop_unused_nested(
        statement: &StructuredStatement,
        uses: &IndexMap<i32, i32>,
        captured: &HashSet<i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::drop_unused_block(statement, uses, captured),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::drop_unused_block(then, uses, captured)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::drop_unused_block(otherwise, uses, captured))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::drop_unused_block(body, uses, captured)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::drop_unused_block(body, uses, captured)),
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
                body: Box::new(Self::drop_unused_block(body, uses, captured)),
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
                body: Box::new(Self::drop_unused_block(body, uses, captured)),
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
                body: Box::new(Self::drop_unused_block(body, uses, captured)),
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
                cases: cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = case
                        else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::drop_unused_block(body, uses, captured)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect(),
                default: Box::new(Self::drop_unused_block(default, uses, captured)),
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
                body: Box::new(Self::drop_unused_block(body, uses, captured)),
                handler: Box::new(Self::drop_unused_block(handler, uses, captured)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches
                    .iter()
                    .map(|clause| CatchClause {
                        body: Box::new(Self::drop_unused_block(&clause.body, uses, captured)),
                        evidence: clause.evidence.clone(),
                        exception: clause.exception.clone(),
                        catch_type: clause.catch_type.clone(),
                        filter: clause.filter.clone(),
                    })
                    .collect(),
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(Self::drop_unused_block(fin, uses, captured))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn is_unused_copy(
        statement: &StructuredStatement,
        uses: &IndexMap<i32, i32>,
        captured: &HashSet<i32>,
    ) -> bool {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind:
                        SemanticStatementKind::Assign {
                            target,
                            value: source,
                        },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };
        let (target_id, source_id) = match (&target.kind, &source.kind) {
            (
                SemanticExpressionKind::Local { id: target_id, .. },
                SemanticExpressionKind::Local { id: source_id, .. },
            ) => (*target_id, *source_id),
            _ => return false,
        };
        target_id != source_id
            && !captured.contains(&target_id)
            && uses.get(&target_id).copied().unwrap_or(0) == 0
    }

    fn count_reads(statement: &StructuredStatement, uses: &mut IndexMap<i32, i32>) {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                for nested in statements.iter() {
                    Self::count_reads(nested, uses);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::count_reads_expr(condition, uses);
                Self::count_reads(then, uses);
                if let Some(otherwise) = otherwise {
                    Self::count_reads(otherwise, uses);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::count_reads_expr(condition, uses);
                Self::count_reads(body, uses);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::count_reads_expr(condition, uses);
                Self::count_reads(body, uses);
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
                Self::count_reads_value(initializer, uses);
                for extra in extra_initializers.iter() {
                    Self::count_reads_semantic(extra, uses);
                }
                Self::count_reads_expr(condition, uses);
                Self::count_reads_value(iterator, uses);
                for extra in extra_iterators.iter() {
                    Self::count_reads_semantic(extra, uses);
                }
                Self::count_reads(body, uses);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::count_reads_expr(selector, uses);
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase { matches, body, .. } = case {
                        for m in matches.iter() {
                            Self::count_reads_expr(&Arc::new(m.clone()), uses);
                        }
                        Self::count_reads(body, uses);
                    }
                }
                Self::count_reads(default, uses);
            }
            StructuredStatement::Semantic { statement, .. } => {
                Self::count_reads_semantic(statement, uses);
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::count_reads(body, uses);
                Self::count_reads(handler, uses);
                for clause in catches.iter() {
                    if let Some(filter) = &clause.filter {
                        Self::count_reads_expr(filter, uses);
                    }
                    Self::count_reads(&clause.body, uses);
                }
                if let Some(fin) = finally {
                    Self::count_reads(fin, uses);
                }
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                Self::count_reads_expr(collection, uses);
                Self::count_reads(body, uses);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                Self::count_reads_expr(initializer, uses);
                Self::count_reads(body, uses);
            }
            _ => {}
        }
    }

    fn count_reads_value(statement: &SemanticStatement, uses: &mut IndexMap<i32, i32>) {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => Self::count_reads_expr(value, uses),
            SemanticStatementKind::Expression { value } => Self::count_reads_expr(value, uses),
            kind => {
                let _ = kind;
                Self::count_reads_semantic(statement, uses);
            }
        }
    }

    /// 赋值之外的语句（存储、条件跳转……）里出现的局部都是读。g3 I2.Loc.HindiFixer.Fix 的
    /// `arr[i + 1] = (char)0`：一条路上地址是游标的拷贝 `x10 = x24`，唯一的用处是
    /// `store.unknown(0, x10)`，以前不算读，拷贝被当成没人用删掉，
    /// x10 只剩定值补的 `char[] array3 = null`，写进了 null（错码）。
    fn count_reads_semantic(statement: &SemanticStatement, uses: &mut IndexMap<i32, i32>) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    *uses.entry(*id).or_insert(0) += 1;
                }
            }
            return;
        };

        Self::count_reads_expr(value, uses);
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            Self::count_reads_expr(target, uses);
        }
    }

    fn count_reads_expr(expression: &Arc<SemanticExpression>, uses: &mut IndexMap<i32, i32>) {
        for node in SemanticExpressionWalk::all(Some(expression)) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *uses.entry(*id).or_insert(0) += 1;
            }
        }
    }

    #[allow(dead_code)]
    fn assigns_local(statement: &StructuredStatement, id: i32) -> bool {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target,
                                ..
                            },
                        ..
                    },
                ..
            } => matches!(&target.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id),
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|nested| Self::assigns_local(nested, id))
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::assigns_local(then, id)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::assigns_local(otherwise, id))
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::assigns_local(body, id)
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                matches!(&initializer.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id: init_id, .. } if *init_id == id))
                    || matches!(&iterator.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id: step_id, .. } if *step_id == id))
                    || Self::assigns_local(body, id)
            }
            StructuredStatement::Switch {
                cases, default, ..
            } => {
                cases.iter().any(|case| {
                    matches!(case, StructuredStatement::SwitchCase { body, .. } if Self::assigns_local(body, id))
                }) || Self::assigns_local(default, id)
            }
            StructuredStatement::Try {
                body, handler, ..
            } => Self::assigns_local(body, id) || Self::assigns_local(handler, id),
            _ => false,
        }
    }

    fn replace_local(
        statement: &StructuredStatement,
        id: i32,
        source: &Arc<SemanticExpression>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { statements, .. } => StructuredStatementFactory::block(
                statements
                    .iter()
                    .map(|nested| Self::replace_local(nested, id, source)),
            ),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Self::replace_local_expr(condition, id, source),
                then: Box::new(Self::replace_local(then, id, source)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::replace_local(otherwise, id, source))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Self::replace_local_expr(condition, id, source),
                body: Box::new(Self::replace_local(body, id, source)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::replace_local(body, id, source)),
                condition: Self::replace_local_expr(condition, id, source),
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
                condition: Self::replace_local_expr(condition, id, source),
                iterator: iterator.clone(),
                body: Box::new(Self::replace_local(body, id, source)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: Self::replace_local_expr(selector, id, source),
                cases: cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = case
                        else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(Self::replace_local(body, id, source)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect(),
                default: Box::new(Self::replace_local(default, id, source)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::replace_local_statement(statement, id, source),
                evidence: evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn replace_local_statement(
        statement: &SemanticStatement,
        id: i32,
        source: &Arc<SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::replace_local_expr(value, id, source),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::replace_local_expr(value, id, source),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::replace_local_expr(value, id, source)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw { value, .. } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::replace_local_expr(value, id, source),
                    runtime_raised: matches!(
                        statement.kind,
                        SemanticStatementKind::Throw {
                            runtime_raised: true,
                            ..
                        }
                    ),
                    is_rethrow: matches!(
                        statement.kind,
                        SemanticStatementKind::Throw {
                            is_rethrow: true,
                            ..
                        }
                    ),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn replace_local_expr(
        expression: &Arc<SemanticExpression>,
        id: i32,
        source: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
        {
            return source.clone();
        }

        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::replace_local_expr(left, id, source),
                    right: Self::replace_local_expr(right, id, source),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::replace_local_expr(operand, id, source),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::Call {
                    receiver: call_receiver,
                    arguments: call_arguments,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *call_receiver = receiver
                    .as_ref()
                    .map(|receiver| Self::replace_local_expr(receiver, id, source));
                *call_arguments = arguments
                    .iter()
                    .map(|argument| {
                        (*Self::replace_local_expr(&Arc::new(argument.clone()), id, source)).clone()
                    })
                    .collect();
                Arc::new(cloned)
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::Field {
                    receiver: field_receiver,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *field_receiver = receiver
                    .as_ref()
                    .map(|receiver| Self::replace_local_expr(receiver, id, source));
                Arc::new(cloned)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::replace_local_expr(array, id, source),
                    index: Self::replace_local_expr(index, id, source),
                    second: second
                        .as_ref()
                        .map(|trailing| Self::replace_local_expr(trailing, id, source)),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut cloned = (**expression).clone();
                let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: intrinsic_arguments,
                    ..
                } = &mut cloned.kind
                else {
                    unreachable!("checked above")
                };
                *intrinsic_arguments = arguments
                    .iter()
                    .map(|argument| {
                        (*Self::replace_local_expr(&Arc::new(argument.clone()), id, source)).clone()
                    })
                    .collect();
                Arc::new(cloned)
            }
            _ => expression.clone(),
        }
    }
}

impl IStructuredResugaringPass for StructuredWidthMaskPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if !matches!(&*body, StructuredStatement::Block { .. }) {
            return body;
        }
        let mut definitions = SemanticDefinitions::collect(&context.semantic);
        StructuredWidthMaskPass::collect_assigns(&body, &mut definitions);
        let characters = StructuredWidthMaskPass::character_locals(&body, &definitions);
        let peeled = StructuredWidthMaskPass::rewrite_block(&body, &definitions, &characters);
        Box::new(StructuredWidthMaskPass::propagate_copies(&peeled))
    }
}
