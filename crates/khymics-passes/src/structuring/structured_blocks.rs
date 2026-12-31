//! Port of `Khymics.Decompiler/Structuring/StructuredBlocks.cs` (103 lines):
//! 直接含的子块枚举与裸块摊平。
//!
//! 归约器按区域包一层裸 `Block`。switch 和它后面的汇合标签常被隔开，
//! 相邻判断只看同一层。摊平这些包装不改变控制流，也不依赖 Unity /
//! metadata 版本。

use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_statement_factory::StructuredStatementFactory;

/// C# `StructuredBlocks`（internal static）。
pub struct StructuredBlocks;

impl StructuredBlocks {
    /// 一句直接含的子块（裸块本身、if 两臂、循环 / using 体、switch 各臂与
    /// default、try 体与处理块），按出现顺序。
    pub fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        match statement {
            StructuredStatement::Block { .. } => vec![statement.clone()],
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut children = vec![(**then).clone()];
                if let Some(otherwise) = otherwise {
                    children.push((**otherwise).clone());
                }
                children
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut children: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|case| {
                        let StructuredStatement::SwitchCase { body, .. } = case else {
                            unreachable!("Switch.cases 恒为 SwitchCase 变体")
                        };
                        (**body).clone()
                    })
                    .collect();
                children.push((**default).clone());
                children
            }
            StructuredStatement::Try { .. } => Self::try_blocks(statement),
            _ => Vec::new(),
        }
    }

    /// `children` 的按引用版：同样的顺序、同样的过滤，但不深拷贝子树。
    /// 递归遍历（has_goto / contains / label 扫描等）用它，避免按层克隆造成 O(n^2)。
    pub fn child_refs(statement: &StructuredStatement) -> Vec<&StructuredStatement> {
        match statement {
            StructuredStatement::Block { .. } => vec![statement],
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut children = vec![then.as_ref()];
                if let Some(otherwise) = otherwise {
                    children.push(otherwise.as_ref());
                }
                children
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
            StructuredStatement::Switch { cases, default, .. } => {
                let mut children: Vec<&StructuredStatement> = cases
                    .iter()
                    .filter_map(|case| {
                        let StructuredStatement::SwitchCase { body, .. } = case else {
                            return None;
                        };
                        Some(body.as_ref())
                    })
                    .collect();
                children.push(default.as_ref());
                children
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                is_finally,
                ..
            } => {
                let mut children = vec![body.as_ref()];
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        children.push(clause.body.as_ref());
                    }
                    if let Some(finally_block) = finally {
                        children.push(finally_block.as_ref());
                    } else if *is_finally {
                        children.push(handler.as_ref());
                    }
                    children
                } else {
                    children.push(handler.as_ref());
                    if let Some(finally_block) = finally
                        && !std::ptr::eq(finally_block.as_ref(), handler.as_ref())
                    {
                        children.push(finally_block.as_ref());
                    }
                    children
                }
            }
            _ => Vec::new(),
        }
    }

    fn try_blocks(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        let StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } = statement
        else {
            return Vec::new();
        };
        let mut blocks = vec![(**body).clone()];
        if !catches.is_empty() {
            for clause in catches.iter() {
                blocks.push((*clause.body).clone());
            }
            if let Some(finally_block) = statement_try_effective_finally(statement) {
                blocks.push(finally_block);
            }
            return blocks;
        }
        blocks.push((**handler).clone());
        if let Some(finally_block) = finally
            && !std::ptr::eq(finally_block.as_ref(), handler.as_ref())
        {
            blocks.push((**finally_block).clone());
        }
        blocks
    }

    /// C# `Flatten(block)`：只重写一次（深 if 链防二次方），摊平嵌套裸块。
    pub fn flatten(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            // 只重写一次：每层嵌套都重写两遍会让深 if 链的开销按 2^深度 增长。
            let rewritten = Self::rewrite(statement);
            if let StructuredStatement::Block {
                statements: nested, ..
            } = rewritten
            {
                output.extend(nested.iter().cloned());
                continue;
            }
            output.push(rewritten);
        }
        StructuredStatementFactory::block(output)
    }

    fn rewrite(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::flatten(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::flatten(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::flatten(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::flatten(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::flatten(body)),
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
                body: Box::new(Self::flatten(body)),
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
                body: Box::new(Self::flatten(body)),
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
                body: Box::new(Self::flatten(body)),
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
                cases: std::sync::Arc::from(
                    cases
                        .iter()
                        .map(|case| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = case
                            else {
                                return case.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::flatten(body)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::flatten(default)),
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
                body: Box::new(Self::flatten(body)),
                handler: Box::new(Self::flatten(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    std::sync::Arc::from(
                        catches
                            .iter()
                            .map(|clause: &CatchClause| CatchClause {
                                body: Box::new(Self::flatten(&clause.body)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|finally_block| Box::new(Self::flatten(finally_block))),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }
}

fn statement_try_effective_finally(statement: &StructuredStatement) -> Option<StructuredStatement> {
    statement
        .try_effective_finally()
        .map(|finally_block| *finally_block)
}
