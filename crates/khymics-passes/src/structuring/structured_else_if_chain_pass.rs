//! Port of `Khymics.Decompiler/Structuring/StructuredElseIfChainPass.cs` (146 lines):
//! else-if 链：<c>if (c) { if (d) … } else { Y }</c>——then 臂只有一个 if、else 臂不是单个 if 时，条件取反、两臂对调，
//! 让那个 if 落进 else，发射成 <c>else if</c>。自底向上做，一整条链就摊平了：
//! 源码 <c>if (a == null) m = "a"; else if (b == null) m = "b"; … else { … }</c> 编译后两条路哪条是 then 取决于 clang 的分支极性，
//! 归约器照 CFG 摆，常摆成正条件一路往 then 里嵌（UpgradeUI.EnsureReferences 嵌了 13 层）。
//! 对调只改写法不改语义（条件取反、两臂互换）；被挪进 else 的那个 if 少缩进一层，挪到 then 的那臂层数不变，
//! 所以嵌套深度只减不增。两臂都是单个 if（已经是链）、没有 else、else 只有不可见句的不动。
//! 「单个 if」与发射端写 else if 的口径一致：不可见句不算，只包一层的块剥开看。判据只看结构。
//!
//! NOTE(port): C# 用引用相等（`ReferenceEquals`）判「没变过」，Rust 侧以结构相等（`PartialEq`）
//! 等价判定（`StructuredRewrite` 家族同口径），结果一致。

use std::sync::Arc;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredElseIfChainPass : IControlFlowRewrite`。
pub struct StructuredElseIfChainPass;

impl IStructuredResugaringPass for StructuredElseIfChainPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::block(&body))
    }
}

impl IControlFlowRewrite for StructuredElseIfChainPass {}

impl StructuredElseIfChainPass {
    /// C# `Block`。
    fn block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            let next = Self::statement(statement);
            changed |= next != *statement;
            output.push(next);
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

    /// C# `Statement`（自底向上：先递归各臂，再对 if 做 `Chain`）。
    fn statement(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let rewritten_then = Self::block(then);
                let rewritten_otherwise = otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::block(otherwise)));
                Self::chain(StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(rewritten_then),
                    otherwise: rewritten_otherwise,
                    evidence: evidence.clone(),
                })
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::block(body)),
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
                body: Box::new(Self::block(body)),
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
                body: Box::new(Self::block(body)),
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
                body: Box::new(Self::block(body)),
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
                                body: Box::new(Self::block(body)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::block(default)),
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
                body: Box::new(Self::block(body)),
                handler: Box::new(Self::block(handler)),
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

    /// <summary>写出来缩进几层：else 臂的单个 if 写成 else if，不多一层。</summary>
    fn depth_block(block: &StructuredStatement) -> i32 {
        let StructuredStatement::Block { statements, .. } = block else {
            return Self::depth(block);
        };
        if statements.is_empty() {
            0
        } else {
            statements.iter().map(Self::depth).max().unwrap_or(0)
        }
    }

    /// C# `Depth(StructuredStatement)`。
    fn depth(statement: &StructuredStatement) -> i32 {
        match statement {
            StructuredStatement::Block { .. } => Self::depth_block(statement),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let via_then = 1 + Self::depth_block(then);
                let via_else = match otherwise {
                    None => 0,
                    Some(otherwise) => match Self::sole_if(otherwise) {
                        Some(chained) => Self::depth(&chained),
                        None => 1 + Self::depth_block(otherwise),
                    },
                };
                via_then.max(via_else)
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => 1 + Self::depth_block(body),
            StructuredStatement::Switch { cases, default, .. } => {
                let case_depth = cases
                    .iter()
                    .map(|case| match case {
                        StructuredStatement::SwitchCase { body, .. } => Self::depth_block(body),
                        _ => 0,
                    })
                    .max()
                    .unwrap_or(0);
                1 + case_depth.max(Self::depth_block(default))
            }
            StructuredStatement::Try { body, handler, .. } => {
                1 + Self::depth_block(body).max(Self::depth_block(handler))
            }
            _ => 0,
        }
    }

    /// <summary>else 臂是单个 if，而 then 臂不是或比它浅：这条 else-if 链就该留在 else。</summary>
    pub fn keeps_chain_in_else(
        then: &StructuredStatement,
        otherwise: &StructuredStatement,
    ) -> bool {
        Self::sole_if(otherwise).is_some()
            && (Self::sole_if(then).is_none()
                || Self::depth_block(otherwise) > Self::depth_block(then))
    }

    /// C# `Chain`。
    fn chain(conditional: StructuredStatement) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = &conditional
        else {
            return conditional;
        };
        let Some(otherwise) = otherwise else {
            return conditional;
        };
        if Self::sole_if(then).is_none() {
            return conditional;
        }
        if Self::sole_if(otherwise).is_some()
            && Self::depth_block(then) <= Self::depth_block(otherwise)
        {
            return conditional;
        }
        if let StructuredStatement::Block { statements, .. } = &**otherwise
            && statements.iter().all(StructuredContinuation::is_invisible)
        {
            return conditional;
        }

        StructuredStatement::If {
            condition: StructuredStatementFactory::negate(condition),
            then: otherwise.clone(),
            otherwise: Some(then.clone()),
            evidence: evidence.clone(),
        }
    }

    /// <summary>块里唯一一条可见语句是 if（只包一层的块剥开看）。</summary>
    fn sole_if(block: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::Block { statements, .. } = block else {
            return None;
        };
        let mut found: Option<StructuredStatement> = None;
        for statement in statements.iter() {
            if StructuredContinuation::is_invisible(statement) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            match statement {
                StructuredStatement::If { .. } => {
                    found = Some(statement.clone());
                }
                StructuredStatement::Block { .. } => match Self::sole_if(statement) {
                    Some(wrapped) => {
                        found = Some(wrapped);
                    }
                    None => return None,
                },
                _ => return None,
            }
        }
        found
    }
}
