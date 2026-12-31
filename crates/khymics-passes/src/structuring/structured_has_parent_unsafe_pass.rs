//! Port of `Khymics.Decompiler/Structuring/StructuredHasParentUnsafePass.cs` (126 lines):
//! 结构化把 <c>HasParentUnsafe</c> 合成 <c>depth && slot</c> /
//! <c>depth || !slot</c> 之后，再收成 <c>obj is T</c>。
//! 偏移来自画像，不是写死的 304/200。
//!
//! NOTE(port): C# `context.FieldLookup as IStaticFieldLookup` 在 Rust 无 trait 对象向下转型：
//! 与 `structured_receiver_cast_pass` 同口径，以 `with_lookups` 槽位持有 `IStaticFieldLookup`，
//! 默认 `None` 时恒不改写（C# 转型失败亦然）。折叠闭包：C# 用
//! `RuntimeHelperCallFolding.HasParentUnsafeFolder`（全方法定义表只算一次）；Rust 侧
//! 对应 `HasParentUnsafeFolder`（同样只算一次，逐式试折不重收定义表）。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};

use crate::semantics::runtime_helper_call_folding::HasParentUnsafeFolder;
use crate::semantics::semantic_resolvers::IStaticFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredHasParentUnsafePass : IStructuredResugaringPass`。
pub struct StructuredHasParentUnsafePass {
    statics: Option<Arc<dyn IStaticFieldLookup + Send + Sync>>,
}

impl Default for StructuredHasParentUnsafePass {
    fn default() -> Self {
        Self { statics: None }
    }
}

impl StructuredHasParentUnsafePass {
    pub fn new() -> Self {
        Self::default()
    }

    /// 槽位装配（见文件头 NOTE(port)）。
    pub fn with_lookups(
        mut self,
        statics: Option<Arc<dyn IStaticFieldLookup + Send + Sync>>,
    ) -> Self {
        self.statics = statics;
        self
    }
}

impl IStructuredResugaringPass for StructuredHasParentUnsafePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let statics_face = self.statics.clone().or_else(|| context.statics.clone());
        let layout = statics_face.as_deref();
        let Some(layout) = layout else {
            return body;
        };
        if layout.type_hierarchy_depth_displacement().is_none()
            || layout.type_hierarchy_displacement().is_none()
        {
            return body;
        }
        let semantic = &context.semantic;
        let folder = HasParentUnsafeFolder::new(semantic);
        let fold = |expression: &Arc<SemanticExpression>| folder.fold(expression, Some(layout));
        Box::new(Self::rewrite_block(&body, &fold))
    }
}

impl StructuredHasParentUnsafePass {
    /// C# `RewriteBlock`。
    fn rewrite_block<F>(block: &StructuredStatement, fold: &F) -> StructuredStatement
    where
        F: Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>,
    {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(|item| Self::rewrite_statement(item, fold)),
        )
    }

    /// C# `Rewrite(StructuredStatement, …)`。
    fn rewrite_statement<F>(statement: &StructuredStatement, fold: &F) -> StructuredStatement
    where
        F: Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>,
    {
        match statement {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::rewrite_semantic(statement, fold),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, fold),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Self::fold(condition, fold),
                then: Box::new(Self::rewrite_block(then, fold)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise, fold))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Self::fold(condition, fold),
                body: Box::new(Self::rewrite_block(body, fold)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, fold)),
                condition: Self::fold(condition, fold),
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
                // C# 是 `(SemanticStatement.Assign)RewriteSemantic(...)` 强转：非 Assign 时抛。
                // Rust 无对应强转（语句体类型本就是 SemanticStatement）：照原样保留重写结果。
                initializer: Self::rewrite_semantic(initializer, fold),
                condition: Self::fold(condition, fold),
                iterator: Self::rewrite_semantic(iterator, fold),
                body: Box::new(Self::rewrite_block(body, fold)),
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
                selector: Self::fold(selector, fold),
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
                                matches: Arc::from(
                                    matches
                                        .iter()
                                        .map(|matched| {
                                            (*Self::fold(&Arc::new(matched.clone()), fold)).clone()
                                        })
                                        .collect::<Vec<_>>(),
                                ),
                                body: Box::new(Self::rewrite_block(body, fold)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default, fold)),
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
                body: Box::new(Self::rewrite_block(body, fold)),
                handler: Box::new(Self::rewrite_block(handler, fold)),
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

    /// C# `RewriteSemantic`。
    fn rewrite_semantic<F>(statement: &SemanticStatement, fold: &F) -> SemanticStatement
    where
        F: Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>,
    {
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
                target: target.clone(),
                value: Self::fold(value, fold),
            },
            SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
                value: Self::fold(value, fold),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatementKind::Return {
                value: Some(Self::fold(value, fold)),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatementKind::Throw {
                value: Self::fold(value, fold),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatementKind::ConditionalBranch {
                condition: Self::fold(condition, fold),
                true_block: *true_block,
                false_block: *false_block,
            },
            _ => return statement.clone(),
        };
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    /// <summary>先认整条 AND/OR，再下钻。语义层 Rewrite 是自底向上，这里必须反过来。</summary>
    fn fold<F>(expression: &Arc<SemanticExpression>, fold: &F) -> Arc<SemanticExpression>
    where
        F: Fn(&Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>>,
    {
        if let Some(folded) = fold(expression) {
            return folded;
        }
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let mut rewritten = (**expression).clone();
                rewritten.kind = SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::fold(left, fold),
                    right: Self::fold(right, fold),
                };
                Arc::new(rewritten)
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let mut rewritten = (**expression).clone();
                rewritten.kind = SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::fold(operand, fold),
                };
                Arc::new(rewritten)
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
                let mut rewritten = (**expression).clone();
                rewritten.kind = SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(
                        arguments
                            .iter()
                            .map(|argument| {
                                (*Self::fold(&Arc::new(argument.clone()), fold)).clone()
                            })
                            .collect::<Vec<_>>(),
                    ),
                    access: access.clone(),
                    is_slot_address: *is_slot_address,
                    access_width: *access_width,
                    structure_return: structure_return.clone(),
                    calls_resolved_method: *calls_resolved_method,
                    float_registers: float_registers.clone(),
                    argument_registers: argument_registers.clone(),
                    usage_method: usage_method.clone(),
                    usage_field: usage_field.clone(),
                };
                Arc::new(rewritten)
            }
            _ => expression.clone(),
        }
    }
}
