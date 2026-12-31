//! Port of `Khymics.Decompiler/Structuring/StructuredConstructedNullTestPass.cs` (109 lines):
//! 刚构造出来的引用判空恒有结论：委托创建（lambda）与引用类型的 <c>new</c> 按 CLR 不变式不为 null。
//! C# 把无状态 lambda 记忆化在 <c>&lt;&gt;c.&lt;&gt;9__M_N</c> 里（读出来为空才新建并回写）；语义层把缓存读折成 lambda 之后，
//! 判空那一支（未命中时再建一次）有时没跟着折掉——sanandreas 的 OptionsWindow 一类一百六十多处：
//! <c>Func&lt;Input, string&gt; func = (i) =&gt; i.category; if (func == null) { func = (i) =&gt; i.category; } … Select(inputs, func)</c>，
//! 源码 <c>Select(inputs, i =&gt; i.category)</c>。
//! 判据：同一层里 <c>if (L == null)</c> / <c>if (L != null)</c>（L 是局部），它前面最近一句提到 L 的是 <c>L = E</c>，E 是 lambda 或引用类型的 new
//! （E 读不读 L 都一样，结果是新对象）；两句之间没有标签（别处跳进来时 L 不一定是 E）；丢掉的那一臂里没有标签——if 换成留下的那一臂（判空恒假留 else，判非空恒真留 then）。
//! 删完 L 常只剩一处定义，后面的内联把 lambda 代回使用点。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredConstructedNullTestPass : IStructuredResugaringPass`。
pub struct StructuredConstructedNullTestPass;

impl IStructuredResugaringPass for StructuredConstructedNullTestPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let changed = Cell::new(false);
        let rewritten = Self::block(&body, &changed);
        Box::new(if changed.get() {
            rewritten
        } else {
            (*body).clone()
        })
    }
}

impl StructuredConstructedNullTestPass {
    /// C# `Block`。
    fn block(block: &StructuredStatement, changed: &Cell<bool>) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let flag = Cell::new(changed.get());
        let mut output: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| {
                StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                    Self::block(child, &flag)
                })
            })
            .collect();
        changed.set(flag.get());

        let mut index = 0;
        while index < output.len() {
            let (operator_is_eq, local_id) = match &output[index] {
                StructuredStatement::If { condition, .. } => {
                    let SemanticExpressionKind::Binary { operator, .. } = &condition.kind else {
                        index += 1;
                        continue;
                    };
                    if !matches!(operator.as_ref(), "==" | "!=") {
                        index += 1;
                        continue;
                    }
                    let Some(local_id) = Self::tested(condition) else {
                        index += 1;
                        continue;
                    };
                    (operator.as_ref() == "==", local_id)
                }
                _ => {
                    index += 1;
                    continue;
                }
            };

            // 往前最近一句提到 L 的就得是这句构造：中间读它、按地址交出去（构造器的 out 实参不一定认得出）都不行。
            if index == 0 {
                index += 1;
                continue;
            }
            let Some(definition) = output[..index].iter().rposition(|statement| {
                StructuredExpressionWalk::all(statement).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                })
            }) else {
                index += 1;
                continue;
            };
            let defined = matches!(
                &output[definition],
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        &statement.kind,
                        SemanticStatementKind::Assign { target, value }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                                && Self::is_constructed(value)
                    )
            );
            if !defined || output[definition + 1..index].iter().any(Self::has_label) {
                index += 1;
                continue;
            }

            // L == null 恒假（留 else），L != null 恒真（留 then）。
            let (kept, dropped) = match &output[index] {
                StructuredStatement::If {
                    then, otherwise, ..
                } => {
                    if operator_is_eq {
                        (otherwise.clone(), Some(then.clone()))
                    } else {
                        (Some(then.clone()), otherwise.clone())
                    }
                }
                _ => unreachable!("checked above"),
            };
            if dropped
                .as_ref()
                .is_some_and(|dropped| Self::has_label(&dropped))
            {
                index += 1;
                continue;
            }

            output.remove(index);
            if let Some(kept) = kept {
                let StructuredStatement::Block {
                    statements: kept_statements,
                    ..
                } = &*kept
                else {
                    output.insert(index, (*kept).clone());
                    changed.set(true);
                    continue;
                };
                let kept_statements: Vec<StructuredStatement> =
                    kept_statements.iter().cloned().collect();
                for (offset, statement) in kept_statements.into_iter().enumerate() {
                    output.insert(index + offset, statement);
                }
            }
            // C# `index--` 后循环自增回同一位置复查；此处不推进 index 等价。
            changed.set(true);
        }

        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: evidence.clone(),
        }
    }

    /// <summary><c>L == null</c> / <c>null == L</c>（!= 同）里的局部 L；不是与 null 比较的局部时为 null。</summary>
    fn tested(test: &Arc<SemanticExpression>) -> Option<i32> {
        let SemanticExpressionKind::Binary { left, right, .. } = &test.kind else {
            return None;
        };
        if let SemanticExpressionKind::Local { id, .. } = &left.kind
            && Self::is_null(right)
        {
            return Some(*id);
        }
        if let SemanticExpressionKind::Local { id, .. } = &right.kind
            && Self::is_null(left)
        {
            return Some(*id);
        }
        None
    }

    /// C# `IsNull`。
    fn is_null(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    /// <summary>不会是 null 的构造：委托创建（lambda）、引用类型的 new（值类型的 new 可能是 <c>new int?()</c>，那是 null）。</summary>
    fn is_constructed(value: &SemanticExpression) -> bool {
        matches!(value.kind, SemanticExpressionKind::Lambda { .. })
            || matches!(&value.kind, SemanticExpressionKind::NewObject { .. })
                && matches!(value.ty, TypeConstraint::ManagedReference { .. })
    }

    /// C# `HasLabel`。
    fn has_label(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Label { .. } => true,
            StructuredStatement::Block { statements, .. } => statements.iter().any(Self::has_label),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_label(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::has_label(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => Self::has_label(body),
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return false;
                    };
                    Self::has_label(body)
                }) || Self::has_label(default)
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::has_label(body)
                    || Self::has_label(handler)
                    || catches.iter().any(|clause| Self::has_label(&clause.body))
                    || finally
                        .as_ref()
                        .is_some_and(|finally| Self::has_label(finally))
            }
            _ => false,
        }
    }
}
