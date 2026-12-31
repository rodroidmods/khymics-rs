//! Port of `Khymics.Decompiler/Structuring/StructuredGuardConstantPass.cs` (230 lines):
//! 守卫证明了等于常数的局部，在换类型的位置上写回那个常数。clang 的 GVN 会复用「已知等于常数」的寄存器：
//! TaskCenterManager.AnyTasksReady 的 `if (GetTaskItemState(t, i) == TaskState.ready) return true;`（ready 是 1）编成
//! `if (x0 == 1) return x0;`，反编译成 `return (taskState) != 0;`——返回的是 bool，源码写的是 `true`。
//!
//! `if (x == C)` 的 then 臂里（`if (x != C)` 的 else 臂里）、从臂首到第一句可能改写 x 的语句之前，x == C 处处成立，
//! 任何一次读换成 C 都不改值；只换「把 x 当别的类型用」的读——返回值转换（方法返回类型与 x 的类型写法不同）、到别的类型的转换——
//! 那正是复用寄存器的痕迹，同类型的读保留源码的写法。x 只认普通局部（字段可能被调用改写）；可能改写 x 的语句：赋值目标、
//! 取址 / ref / out、lambda 里提到 x。
//!
//! NOTE(port): C# `CSharpTypeRenderer.RenderName(TypeConstraint) -> String`（Emit 层）
//! 在 Rust 侧尚未落地；此处 exact-signature 本地桩 `csharp_type_render_name`
//! 暂用 `semantics::semantic_dump::type_name`（同 `pass_hits.rs` 的既有口径），
//! Emit 落地后换为 `CSharpTypeRenderer::render_name`。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredGuardConstantPass : IStructuredResugaringPass`。
pub struct StructuredGuardConstantPass;

impl Default for StructuredGuardConstantPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredGuardConstantPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredGuardConstantPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let rewriter = Rewriter {
            returns: context.semantic.return_type.clone(),
        };
        Box::new(rewriter.block(&body))
    }
}

/// C# 嵌套 `Rewriter(TypeConstraint returns)`。
struct Rewriter {
    returns: TypeConstraint,
}

impl Rewriter {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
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
                    .map(|statement| self.statement(statement))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    }

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let rebuilt = StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(self.block(then)),
                    otherwise: otherwise.as_ref().map(|other| Box::new(self.block(other))),
                    evidence: evidence.clone(),
                };
                self.guarded(rebuilt)
            }
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                        .map(|item| match item {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.block(body)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.block(default)),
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
                body: Box::new(self.block(body)),
                handler: Box::new(self.block(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            other => other.clone(),
        }
    }

    fn guarded(&self, conditional: StructuredStatement) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = &conditional
        else {
            return conditional;
        };
        let Some((local_id, value, holds)) = Self::equality(condition) else {
            return conditional;
        };

        if holds {
            StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.substitute(then, local_id, &value)),
                otherwise: otherwise.clone(),
                evidence: evidence.clone(),
            }
        } else if let Some(otherwise_block) = otherwise {
            StructuredStatement::If {
                condition: condition.clone(),
                then: then.clone(),
                otherwise: Some(Box::new(self.substitute(otherwise_block, local_id, &value))),
                evidence: evidence.clone(),
            }
        } else {
            conditional
        }
    }

    /// `x == C` / `C == x`（then 臂成立）、`x != C`（else 臂成立）；x 是普通局部、C 是整数常数。
    fn equality(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(i32, Arc<SemanticExpression>, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let holds = operator.as_ref() == "==";
        if let SemanticExpressionKind::Local { id, .. } = &left.kind
            && Self::is_integer_constant(right)
        {
            return Some((*id, right.clone(), holds));
        }
        if let SemanticExpressionKind::Local { id, .. } = &right.kind
            && Self::is_integer_constant(left)
        {
            return Some((*id, left.clone(), holds));
        }
        None
    }

    fn is_integer_constant(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => !matches!(
                value,
                ConstValue::F32(_)
                    | ConstValue::F64(_)
                    | ConstValue::Str(_)
                    | ConstValue::Null
                    | ConstValue::Bool(_)
            ),
            _ => false,
        }
    }

    /// 从臂首往下，直到第一句可能改写 x 的语句（它本身不动）。
    fn substitute(
        &self,
        block: &StructuredStatement,
        local_id: i32,
        value: &Arc<SemanticExpression>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = statements.iter().cloned().collect();
        for index in 0..statements.len() {
            if Self::may_write(&statements[index], local_id) {
                // `if (x == null) x = new T[x];`：右边还是写之前的 x。
                let assigns_self = matches!(
                    &statements[index],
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
                    } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                );
                if assigns_self {
                    let StructuredStatement::Semantic {
                        statement: semantic,
                        evidence: semantic_evidence,
                    } = &statements[index]
                    else {
                        unreachable!("checked Semantic above")
                    };
                    let SemanticStatementKind::Assign {
                        target,
                        value: assigned,
                    } = &semantic.kind
                    else {
                        unreachable!("checked Assign above")
                    };
                    let new_value = SemanticExpressionMap::map(assigned.clone(), &|expression| {
                        self.replace(expression, local_id, value)
                    });
                    statements[index] = StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: new_value,
                            },
                            evidence: semantic.evidence.clone(),
                        },
                        evidence: semantic_evidence.clone(),
                    };
                }

                break;
            }

            let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
            statements[index] = StructuredExpressionMap::map(
                &statements[index],
                &|expression| self.replace(expression, local_id, value),
                none,
            );
        }

        StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        }
    }

    fn replace(
        &self,
        expression: Arc<SemanticExpression>,
        local_id: i32,
        value: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        // 数组各维的长度不可能是引用：clang 复用已知为 0 的寄存器（`if (x == null) x = new T[x]`）。
        fn length_of(
            length: &Arc<SemanticExpression>,
            local_id: i32,
            value: &Arc<SemanticExpression>,
        ) -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Local { id, .. } = &length.kind
                && *id == local_id
                && !matches!(length.ty, TypeConstraint::Integer { .. })
            {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(SemanticConstants::try_int64(value).unwrap_or(0)),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: value.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: value.evidence.clone(),
                })
            } else {
                length.clone()
            }
        }

        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "abi.return_cast"
                && arguments.len() == 1
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                && !Self::same_type(&self.returns, &arguments[0].ty) =>
            {
                let mut replaced = (*expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                    &mut replaced.kind
                {
                    *arguments = Arc::from([(**value).clone()]);
                }
                Arc::new(replaced)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    && matches!(
                        operator.as_ref(),
                        "cast"
                            | "zero_extend"
                            | "sign_extend"
                            | "truncate"
                            | "int_convert"
                            | "uint_convert"
                    )
                    && !Self::same_type(&expression.ty, &operand.ty) =>
            {
                let mut replaced = (*expression).clone();
                if let SemanticExpressionKind::Unary { operand, .. } = &mut replaced.kind {
                    *operand = value.clone();
                }
                Arc::new(replaced)
            }
            SemanticExpressionKind::NewArray {
                length: array_length,
                extra_lengths,
                ..
            } if expression
                .lengths()
                .iter()
                .any(|item| !Arc::ptr_eq(&length_of(item, local_id, value), item)) =>
            {
                let mut replaced = (*expression).clone();
                if let SemanticExpressionKind::NewArray {
                    length,
                    extra_lengths: replaced_extra,
                    ..
                } = &mut replaced.kind
                {
                    *length = length_of(array_length, local_id, value);
                    if !extra_lengths.is_empty() {
                        *replaced_extra = Arc::from(
                            extra_lengths
                                .iter()
                                .map(|item| {
                                    (*length_of(&Arc::new(item.clone()), local_id, value)).clone()
                                })
                                .collect::<Vec<_>>(),
                        );
                    }
                }
                Arc::new(replaced)
            }
            _ => expression,
        }
    }

    /// NOTE(port): `CSharpTypeRenderer::render_name` 的 exact-signature 桩（见文件头）。
    fn same_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        crate::semantics::semantic_dump::type_name(left)
            == crate::semantics::semantic_dump::type_name(right)
    }

    fn may_write(statement: &StructuredStatement, id: i32) -> bool {
        StructuredExpressionWalk::all(statement)
            .iter()
            .any(|expression| match &expression.kind {
                SemanticExpressionKind::Unary {
                    operator,
                    operand,
                } => {
                    matches!(operator.as_ref(), "&" | "ref" | "out")
                        && matches!(&operand.kind, SemanticExpressionKind::Local { id: taken, .. } if *taken == id)
                }
                SemanticExpressionKind::Lambda { .. } => {
                    SemanticExpressionWalk::all(Some(expression))
                        .iter()
                        .any(|read| {
                            matches!(&read.kind, SemanticExpressionKind::Local { id: read_id, .. } if *read_id == id)
                        })
                }
                _ => false,
            })
            || Self::targets(statement).contains(&id)
            || StructuredLabels::contains_jump_or_label(statement)
    }

    /// 树里所有整句赋值、for 初值 / 步进的目标局部（字段写的接收者局部也算）。
    fn targets(statement: &StructuredStatement) -> HashSet<i32> {
        let mut targets = HashSet::new();
        Self::walk_targets(statement, &mut targets);
        targets
    }

    fn walk_targets(statement: &StructuredStatement, targets: &mut HashSet<i32>) {
        fn add(semantic: Option<&SemanticStatement>, targets: &mut HashSet<i32>) {
            let Some(SemanticStatementKind::Assign { target, .. }) = semantic.map(|s| &s.kind)
            else {
                return;
            };
            let mut current: &Arc<SemanticExpression> = target;
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &current.kind
            {
                current = receiver;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                targets.insert(*id);
            }
        }

        match statement {
            StructuredStatement::Semantic { statement, .. } => add(Some(statement), targets),
            StructuredStatement::Block { statements, .. } => {
                for item in statements.iter() {
                    Self::walk_targets(item, targets);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::walk_targets(then, targets);
                if let Some(otherwise) = otherwise {
                    Self::walk_targets(otherwise, targets);
                }
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::walk_targets(body, targets);
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                add(Some(initializer), targets);
                add(Some(iterator), targets);
                Self::walk_targets(body, targets);
            }
            StructuredStatement::ForEach { item, body, .. } => {
                if let Some(item) = item
                    && let SemanticExpressionKind::Local { id, .. } = &item.kind
                {
                    targets.insert(*id);
                }
                Self::walk_targets(body, targets);
            }
            StructuredStatement::Using { resource, body, .. } => {
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    targets.insert(*id);
                }
                Self::walk_targets(body, targets);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::walk_targets(body, targets);
                    }
                }
                Self::walk_targets(default, targets);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                ..
            } => {
                Self::walk_targets(body, targets);
                Self::walk_targets(handler, targets);
                if let Some(caught) = exception
                    && let SemanticExpressionKind::Local { id, .. } = &caught.kind
                {
                    targets.insert(*id);
                }
            }
            _ => {}
        }
    }
}
