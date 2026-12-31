//! Port of `Khymics.Decompiler/Structuring/StructuredRepeatedGuardPass.cs` (107 lines):
//! 把跳转穿线造成的嵌套拆回并列：`if (c) { X; if (c) { Y } }` 就是 `if (c) { X } if (c) { Y }`。
//! 源码写的是几段并列的 `if (s != null && s.Has(k)) { … }`；clang 知道 s 为空时后面每一段都不用测，把假边一路穿到最后，
//! 归约出来每段都嵌进上一段的 then 里，段数多了就是十几层缩进（BlockDefenders FighterDataBase.CalcAttackDamage）。
//! 条件没有副作用才拆：c 为假时原来只算一次，拆完算两次，但两次之间什么也没发生、读到的是同一个值，所以都走假；c 为真时两种写法逐句相同。
//! 拆完 `ConditionMergePass` 再把只包一条 if 的那几段并回 `&&`。判据只看结构与条件的读，与类型名、版本无关。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredRepeatedGuardPass : IStructuredResugaringPass`。
pub struct StructuredRepeatedGuardPass;

impl Default for StructuredRepeatedGuardPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredRepeatedGuardPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredRepeatedGuardPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let changed = Cell::new(false);
        let result = Self::visit(&body, &changed);
        if changed.get() {
            Box::new(result)
        } else {
            body
        }
    }
}

impl StructuredRepeatedGuardPass {
    fn visit(block: &StructuredStatement, changed: &Cell<bool>) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            match statement {
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence: if_evidence,
                } => {
                    let new_then = Self::visit(then, changed);
                    let new_otherwise = otherwise.as_ref().map(|other| Self::visit(other, changed));
                    let rebuilt = StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(new_then.clone()),
                        otherwise: new_otherwise.map(Box::new),
                        evidence: if_evidence.clone(),
                    };
                    let then_statements = block_statements(&new_then);
                    if matches!(
                        rebuilt,
                        StructuredStatement::If {
                            otherwise: None,
                            ..
                        }
                    ) && Self::is_pure(condition)
                    {
                        let mut trailing = 0;
                        while trailing < then_statements.len() {
                            let candidate = &then_statements[then_statements.len() - 1 - trailing];
                            let StructuredStatement::If {
                                condition: inner_condition,
                                otherwise: None,
                                ..
                            } = candidate
                            else {
                                break;
                            };
                            if !StructuralEquality::equal_expression(inner_condition, condition) {
                                break;
                            }
                            trailing += 1;
                        }

                        if trailing > 0 {
                            changed.set(true);
                            let kept = then_statements.len() - trailing;
                            if kept > 0 {
                                output.push(StructuredStatement::If {
                                    condition: condition.clone(),
                                    then: Box::new(StructuredStatement::Block {
                                        statements: Arc::from(then_statements[..kept].to_vec()),
                                        evidence: block_evidence(&new_then),
                                    }),
                                    otherwise: None,
                                    evidence: if_evidence.clone(),
                                });
                            }

                            output.extend(then_statements[kept..].iter().cloned());
                            continue;
                        }
                    }

                    output.push(rebuilt);
                }
                StructuredStatement::Block { .. } => {
                    output.push(Self::visit(statement, changed));
                }
                StructuredStatement::While {
                    condition,
                    body,
                    evidence: loop_evidence,
                } => output.push(StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(Self::visit(body, changed)),
                    evidence: loop_evidence.clone(),
                }),
                StructuredStatement::DoWhile {
                    body,
                    condition,
                    evidence: loop_evidence,
                } => output.push(StructuredStatement::DoWhile {
                    body: Box::new(Self::visit(body, changed)),
                    condition: condition.clone(),
                    evidence: loop_evidence.clone(),
                }),
                StructuredStatement::For {
                    initializer,
                    condition,
                    iterator,
                    body,
                    evidence: loop_evidence,
                    extra_initializers,
                    extra_iterators,
                } => output.push(StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(Self::visit(body, changed)),
                    evidence: loop_evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }),
                StructuredStatement::ForEach {
                    item,
                    collection,
                    body,
                    evidence: loop_evidence,
                    typed_item,
                } => output.push(StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(Self::visit(body, changed)),
                    evidence: loop_evidence.clone(),
                    typed_item: *typed_item,
                }),
                StructuredStatement::Using {
                    resource,
                    initializer,
                    body,
                    evidence: loop_evidence,
                    is_lock,
                } => output.push(StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(Self::visit(body, changed)),
                    evidence: loop_evidence.clone(),
                    is_lock: *is_lock,
                }),
                StructuredStatement::Switch {
                    selector,
                    cases,
                    default,
                    evidence: switch_evidence,
                } => output.push(StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(
                        cases
                            .iter()
                            .map(|item| match item {
                                StructuredStatement::SwitchCase {
                                    matches,
                                    body,
                                    evidence: case_evidence,
                                    includes_default,
                                } => StructuredStatement::SwitchCase {
                                    matches: matches.clone(),
                                    body: Box::new(Self::visit(body, changed)),
                                    evidence: case_evidence.clone(),
                                    includes_default: *includes_default,
                                },
                                other => other.clone(),
                            })
                            .collect::<Vec<_>>(),
                    ),
                    default: Box::new(Self::visit(default, changed)),
                    evidence: switch_evidence.clone(),
                }),
                StructuredStatement::Try {
                    body,
                    handler,
                    evidence: try_evidence,
                    exception,
                    catch_type,
                    is_finally,
                    catches,
                    finally,
                    is_fault,
                } => output.push(StructuredStatement::Try {
                    body: Box::new(Self::visit(body, changed)),
                    handler: Box::new(Self::visit(handler, changed)),
                    evidence: try_evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: catches.clone(),
                    finally: finally.clone(),
                    is_fault: *is_fault,
                }),
                other => output.push(other.clone()),
            }
        }

        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: evidence.clone(),
        }
    }

    fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_pure(receiver),
            },
            SemanticExpressionKind::Unary { operand, .. } => Self::is_pure(operand),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure(left) && Self::is_pure(right)
            }
            SemanticExpressionKind::Call { receiver, .. } => {
                InlinedAccessorPurity::is_pure_load(expression)
                    && receiver
                        .as_ref()
                        .is_some_and(|receiver| Self::is_pure(receiver))
            }
            _ => false,
        }
    }
}

fn block_statements(block: &StructuredStatement) -> Vec<StructuredStatement> {
    match block {
        StructuredStatement::Block { statements, .. } => statements.to_vec(),
        _ => Vec::new(),
    }
}

fn block_evidence(block: &StructuredStatement) -> khymics_core::evidence::EvidenceSet {
    block.evidence().clone()
}
