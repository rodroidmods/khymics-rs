//! Port of `Khymics.Decompiler/Structuring/StructuredExpressionMap.cs`
//! (202 lines): 对结构化树里出现的每个语义表达式做自底向上改写，
//! 树的形状不变。用于结构化收尾时给嵌套 lambda 的块图补上结构化体。

use std::sync::Arc;

use super::semantic_expression_map::SemanticExpressionMap;
use super::semantic_ir::{SemanticExpression, SemanticStatement, SemanticStatementKind};
use super::structured_ast::{CatchClause, StructuredStatement};

/// C# `StructuredExpressionMap`。
pub struct StructuredExpressionMap;

impl StructuredExpressionMap {
    /// C# `Map(block, map, semantic?)`。
    pub fn map_block<F, S>(
        block: &StructuredStatement,
        map: &F,
        semantic: Option<&S>,
    ) -> StructuredStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
        S: Fn(&SemanticStatement) -> SemanticStatement,
    {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .map(|statement| Self::map(statement, map, semantic))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    }

    /// C# `MapReads(statement, map)`：只改写被「读取」的表达式位置。
    pub fn map_reads<F>(statement: &StructuredStatement, map: &F) -> StructuredStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::map(
            statement,
            map,
            Some(&|plain: &SemanticStatement| {
                SemanticExpressionMap::map_reads_without_written(plain, map)
            }),
        )
    }

    /// C# `MapReads(block, map)`：只改写被「读取」的表达式位置。
    pub fn map_reads_block<F>(block: &StructuredStatement, map: &F) -> StructuredStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::map_block(
            block,
            map,
            Some(&|statement: &SemanticStatement| {
                SemanticExpressionMap::map_reads_without_written(statement, map)
            }),
        )
    }

    /// C# `Map(statement, map, semantic?)`。
    pub fn map<F, S>(
        statement: &StructuredStatement,
        map: &F,
        semantic: Option<&S>,
    ) -> StructuredStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
        S: Fn(&SemanticStatement) -> SemanticStatement,
    {
        match statement {
            StructuredStatement::Semantic {
                statement: plain,
                evidence,
            } => StructuredStatement::Semantic {
                statement: match semantic {
                    Some(semantic) => semantic(plain),
                    None => SemanticExpressionMap::map_statement(plain, map),
                },
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::map_block(statement, map, semantic),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: SemanticExpressionMap::map(condition.clone(), map),
                then: Box::new(Self::map(then, map, semantic)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::map(otherwise, map, semantic))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: SemanticExpressionMap::map(condition.clone(), map),
                body: Box::new(Self::map(body, map, semantic)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::map(body, map, semantic)),
                condition: SemanticExpressionMap::map(condition.clone(), map),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => StructuredStatement::For {
                initializer: Self::map_assign(initializer, map, semantic),
                extra_initializers: if extra_initializers.is_empty() {
                    extra_initializers.clone()
                } else {
                    Arc::from(
                        extra_initializers
                            .iter()
                            .map(|extra| Self::map_assign(extra, map, semantic))
                            .collect::<Vec<_>>(),
                    )
                },
                condition: SemanticExpressionMap::map(condition.clone(), map),
                iterator: Self::map_assign(iterator, map, semantic),
                extra_iterators: if extra_iterators.is_empty() {
                    extra_iterators.clone()
                } else {
                    Arc::from(
                        extra_iterators
                            .iter()
                            .map(|extra| Self::map_assign(extra, map, semantic))
                            .collect::<Vec<_>>(),
                    )
                },
                body: Box::new(Self::map(body, map, semantic)),
                evidence: evidence.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: SemanticExpressionMap::map(collection.clone(), map),
                body: Box::new(Self::map(body, map, semantic)),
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
                initializer: SemanticExpressionMap::map(initializer.clone(), map),
                body: Box::new(Self::map(body, map, semantic)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::GotoCase {
                case_value,
                evidence,
            } => StructuredStatement::GotoCase {
                case_value: case_value
                    .as_ref()
                    .map(|value| SemanticExpressionMap::map(value.clone(), map)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: SemanticExpressionMap::map(selector.clone(), map),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|arm| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = arm
                            else {
                                return arm.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: Arc::from(
                                    matches
                                        .iter()
                                        .map(|matched| {
                                            (*SemanticExpressionMap::map(
                                                Arc::new(matched.clone()),
                                                map,
                                            ))
                                            .clone()
                                        })
                                        .collect::<Vec<_>>(),
                                ),
                                body: Box::new(Self::map(body, map, semantic)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::map(default, map, semantic)),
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
                body: Box::new(Self::map(body, map, semantic)),
                handler: Box::new(Self::map(handler, map, semantic)),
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
                                body: Box::new(Self::map(&clause.body, map, semantic)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause
                                    .filter
                                    .as_ref()
                                    .map(|filter| SemanticExpressionMap::map(filter.clone(), map)),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|finally_block| Box::new(Self::map(finally_block, map, semantic))),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    /// C# `MapEvaluated(block, map)`：不进 lambda 的体。
    pub fn map_evaluated_block<F>(block: &StructuredStatement, map: &F) -> StructuredStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::map_evaluated(block, map)
    }

    fn map_evaluated<F>(statement: &StructuredStatement, map: &F) -> StructuredStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        fn nested<F>(block: &StructuredStatement, map: &F) -> StructuredStatement
        where
            F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
        {
            let StructuredStatement::Block {
                statements,
                evidence,
            } = block
            else {
                return StructuredExpressionMap::map_evaluated(block, map);
            };
            StructuredStatement::Block {
                statements: Arc::from(
                    statements
                        .iter()
                        .map(|item| StructuredExpressionMap::map_evaluated(item, map))
                        .collect::<Vec<_>>(),
                ),
                evidence: evidence.clone(),
            }
        }
        fn header<F>(assign: &SemanticStatement, map: &F) -> SemanticStatement
        where
            F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
        {
            let mapped = SemanticExpressionMap::map_statement_evaluated(assign, map);
            if matches!(mapped.kind, SemanticStatementKind::Assign { .. }) {
                mapped
            } else {
                assign.clone()
            }
        }

        match statement {
            StructuredStatement::Semantic {
                statement: plain,
                evidence,
            } => StructuredStatement::Semantic {
                statement: SemanticExpressionMap::map_statement_evaluated(plain, map),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => nested(statement, map),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: SemanticExpressionMap::map_evaluated(condition.clone(), map),
                then: Box::new(nested(then, map)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(nested(otherwise, map))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: SemanticExpressionMap::map_evaluated(condition.clone(), map),
                body: Box::new(nested(body, map)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(nested(body, map)),
                condition: SemanticExpressionMap::map_evaluated(condition.clone(), map),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                evidence,
            } => StructuredStatement::For {
                initializer: header(initializer, map),
                extra_initializers: if extra_initializers.is_empty() {
                    extra_initializers.clone()
                } else {
                    Arc::from(
                        extra_initializers
                            .iter()
                            .map(|extra| header(extra, map))
                            .collect::<Vec<_>>(),
                    )
                },
                condition: SemanticExpressionMap::map_evaluated(condition.clone(), map),
                iterator: header(iterator, map),
                extra_iterators: if extra_iterators.is_empty() {
                    extra_iterators.clone()
                } else {
                    Arc::from(
                        extra_iterators
                            .iter()
                            .map(|extra| header(extra, map))
                            .collect::<Vec<_>>(),
                    )
                },
                body: Box::new(nested(body, map)),
                evidence: evidence.clone(),
            },
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => StructuredStatement::ForEach {
                item: item.clone(),
                collection: SemanticExpressionMap::map_evaluated(collection.clone(), map),
                body: Box::new(nested(body, map)),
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
                initializer: SemanticExpressionMap::map_evaluated(initializer.clone(), map),
                body: Box::new(nested(body, map)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::GotoCase {
                case_value,
                evidence,
            } => StructuredStatement::GotoCase {
                case_value: case_value
                    .as_ref()
                    .map(|value| SemanticExpressionMap::map_evaluated(value.clone(), map)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: SemanticExpressionMap::map_evaluated(selector.clone(), map),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|arm| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = arm
                            else {
                                return arm.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: Arc::from(
                                    matches
                                        .iter()
                                        .map(|matched| {
                                            (*SemanticExpressionMap::map_evaluated(
                                                Arc::new(matched.clone()),
                                                map,
                                            ))
                                            .clone()
                                        })
                                        .collect::<Vec<_>>(),
                                ),
                                body: Box::new(nested(body, map)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(nested(default, map)),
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
                body: Box::new(nested(body, map)),
                handler: Box::new(nested(handler, map)),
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
                                body: Box::new(nested(&clause.body, map)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.as_ref().map(|filter| {
                                    SemanticExpressionMap::map_evaluated(filter.clone(), map)
                                }),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|finally_block| Box::new(nested(finally_block, map))),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    fn map_assign<F, S>(
        assign: &SemanticStatement,
        map: &F,
        semantic: Option<&S>,
    ) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
        S: Fn(&SemanticStatement) -> SemanticStatement,
    {
        let mapped = match semantic {
            Some(semantic) => semantic(assign),
            None => SemanticExpressionMap::map_statement(assign, map),
        };
        if matches!(mapped.kind, SemanticStatementKind::Assign { .. }) {
            mapped
        } else {
            assign.clone()
        }
    }
}
