//! Port of `Khymics.Decompiler/Structuring/StructuredJoinTempPass.cs` (124 lines):
//! 汇合处的第二层拷贝：<c>T t; if (c) { t = a; } else { t = b; } x = t;</c> 就是两臂直接写 x。
//! 公共尾巴（LLVM 抄进几条路的 <c>x.Equals(y)</c>）一层层并回来时，每并一层多一个汇合局部，外层的 if 也因为臂里多了这一句而成不了 else-if 链。
//! 条件：t 除了这句拷贝只出现在紧挨着的这条 if 里；落得出去的路都写过 t；x 不出现在 if 里（否则改写之后的写会让它的读看到新值）；两边类型相同。

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatementKind, TypeConstraintShape,
};

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredJoinTempPass : IStructuredResugaringPass`。
pub struct StructuredJoinTempPass;

impl IStructuredResugaringPass for StructuredJoinTempPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut mentions: HashMap<i32, i32> = HashMap::new();
        Self::count(&body, &mut mentions);
        Box::new(Self::block(&body, &mentions))
    }
}

impl StructuredJoinTempPass {
    /// C# `Count`。
    fn count(statement: &StructuredStatement, mentions: &mut HashMap<i32, i32>) {
        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        let cell = RefCell::new(mentions);
        StructuredExpressionMap::map(
            statement,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    *cell.borrow_mut().entry(*id).or_insert(0) += 1;
                }
                expression
            },
            none,
        );
    }

    /// C# `Block`。
    fn block(block: &StructuredStatement, mentions: &HashMap<i32, i32>) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| Self::nested(statement, mentions))
            .collect();

        let mut index = 1;
        while index < output.len() {
            let (target, target_id, temporary_id) = match &output[index] {
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        &statement.kind,
                        SemanticStatementKind::Assign { target, value }
                            if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                                && matches!(&value.kind, SemanticExpressionKind::Local { .. })
                    ) =>
                {
                    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                        unreachable!("checked above")
                    };
                    let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                        unreachable!("checked above")
                    };
                    let SemanticExpressionKind::Local {
                        id: temporary_id, ..
                    } = &value.kind
                    else {
                        unreachable!("checked above")
                    };
                    if target_id == temporary_id
                        || !TypeConstraintShape::same(Some(&target.ty), Some(&value.ty))
                    {
                        index += 1;
                        continue;
                    }
                    (target.clone(), *target_id, *temporary_id)
                }
                _ => {
                    index += 1;
                    continue;
                }
            };

            let StructuredStatement::If { .. } = &output[index - 1] else {
                index += 1;
                continue;
            };
            if !Self::definitely_writes(&output[index - 1], temporary_id) {
                index += 1;
                continue;
            }

            let mut inside_map: HashMap<i32, i32> = HashMap::new();
            Self::count(&output[index - 1], &mut inside_map);
            let declaration = output[..index - 1]
                .iter()
                .rposition(|statement| Self::is_declaration_of(statement, temporary_id));
            if inside_map.contains_key(&target_id)
                || mentions.get(&temporary_id).copied().unwrap_or(0)
                    != inside_map.get(&temporary_id).copied().unwrap_or(0)
                        + 1
                        + if declaration.is_some() { 1 } else { 0 }
                || StructuredExpressionWalk::all(&output[index - 1])
                    .iter()
                    .any(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
            {
                index += 1;
                continue;
            }

            let replacement = target.clone();
            let none: Option<
                &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
            > = None;
            output[index - 1] = StructuredExpressionMap::map(
                &output[index - 1],
                &|expression: Arc<SemanticExpression>| {
                    if matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == temporary_id)
                    {
                        replacement.clone()
                    } else {
                        expression
                    }
                },
                none,
            );
            output.remove(index);
            if let Some(declaration) = declaration {
                output.remove(declaration);
                // C# 两次 index--（去掉声明那次 + 循环尾）：下一句复查的是紧跟在这对语句之后的那句。
                index = index.saturating_sub(1);
            }
            // 无声明时 C# index-- 后循环自增回到当前 index 复查下一句；有声明时回到 index-1。
            // 上面已按有声明情形回退一格；两种情形都不再额外推进。
        }

        if output.iter().eq(statements.iter()) {
            block.clone()
        } else {
            StructuredStatement::Block {
                statements: Arc::from(output),
                evidence: evidence.clone(),
            }
        }
    }

    /// C# `IsDeclarationOf`。
    fn is_declaration_of(statement: &StructuredStatement, id: i32) -> bool {
        let StructuredStatement::Semantic { statement, .. } = statement else {
            return false;
        };
        matches!(
            &statement.kind,
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id)
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Uninitialized")
        )
    }

    /// <summary>这句走完还落得出去的话，一定写过这个局部（转移走的路不算）。</summary>
    fn definitely_writes(statement: &StructuredStatement, id: i32) -> bool {
        match statement {
            StructuredStatement::Semantic { statement, .. } => matches!(
                &statement.kind,
                SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: written, .. } if *written == id)
            ),
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => Self::definitely_writes(then, id) && Self::definitely_writes(otherwise, id),
            StructuredStatement::Block { statements, .. } => statements.iter().any(|item| {
                Self::definitely_writes(item, id) || StructuredContinuation::always_transfers(item)
            }),
            _ => StructuredContinuation::always_transfers(statement),
        }
    }

    /// C# `Nested`。
    fn nested(
        statement: &StructuredStatement,
        mentions: &HashMap<i32, i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement, mentions),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::block(then, mentions)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::block(otherwise, mentions))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::block(body, mentions)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::block(body, mentions)),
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
                body: Box::new(Self::block(body, mentions)),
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
                body: Box::new(Self::block(body, mentions)),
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
                body: Box::new(Self::block(body, mentions)),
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
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::block(body, mentions)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::block(default, mentions)),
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
                body: Box::new(Self::block(body, mentions)),
                handler: Box::new(Self::block(handler, mentions)),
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
}
