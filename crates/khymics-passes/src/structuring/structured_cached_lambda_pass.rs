//! Port of `Khymics.Decompiler/Structuring/StructuredCachedLambdaPass.cs` (140 lines):
//! C# 编译器把不捕获循环变量的 lambda 缓存在显示类的 <c>&lt;&gt;9__N</c> 字段里：<c>if (dc.&lt;&gt;9__3 == null) dc.&lt;&gt;9__3 = new D(dc.&lt;b__3&gt;); use(dc.&lt;&gt;9__3)</c>。
//! 显示类拆成局部之后剩下 <c>if (cb == null) { cb = () =&gt; …; } use(cb)</c>，读写常在内层 lambda 里，外层没有它的声明（CS0103），源码写的是 <c>use(() =&gt; …)</c>。
//! 这个字段源码里碰不到，除了缓存那一句只有显示类构造时的清零：整个方法（连同各层 lambda 的体）里对它的写只有这两种时，读换成那个 lambda，判空的那句和清零都去掉。
//!
//! 各层 lambda 的 `StructuredBody`（`Lambda.StructuredBody`）由 `Scan` 显式递归、`StripAll`
//! 在 `StructuredExpressionMap` 回调里递归、`Replace` 由 core `SemanticExpressionMap::map_lambda`
//! 自动递归，与 C# 一致。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatementKind,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredCachedLambdaPass : IStructuredResugaringPass`。
pub struct StructuredCachedLambdaPass;

impl IStructuredResugaringPass for StructuredCachedLambdaPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::fold(&body))
    }
}

impl StructuredCachedLambdaPass {
    /// C# `public static Fold`。
    pub fn fold(body: &StructuredStatement) -> StructuredStatement {
        if !StructuredExpressionWalk::all(body)
            .iter()
            .any(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
        {
            return body.clone();
        }

        let mut cached: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        Self::scan(body, &mut cached, &mut rejected);
        for id in &rejected {
            cached.remove(id);
        }

        if cached.is_empty() {
            body.clone()
        } else {
            Self::apply(body, &cached)
        }
    }

    /// <summary>找出所有缓存判空的那句；别的写（既不是同一个 lambda 也不是清零）记进 <paramref name="rejected"/>。连同各层 lambda 的体。</summary>
    fn scan(
        body: &StructuredStatement,
        cached: &mut HashMap<i32, Arc<SemanticExpression>>,
        rejected: &mut HashSet<i32>,
    ) {
        let cell = RefCell::new(std::mem::take(cached));
        Self::collect(body, &cell);
        *cached = cell.into_inner();
        for assign in StructuredExpressionWalk::semantics(body) {
            if let SemanticStatementKind::Assign { target, value } = &assign.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !Self::is_cleared(value)
                && Self::lambda(value).is_none()
            {
                rejected.insert(*id);
            }
        }
        for lambda in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Lambda {
                structured_body: Some(inner),
                ..
            } = &lambda.kind
            {
                Self::scan(inner, cached, rejected);
            }
        }
    }

    /// <summary>先在各层体里去掉判空和清零，再把读换成 lambda（先换的话判空那句就认不出来了）。</summary>
    fn apply(
        body: &StructuredStatement,
        cached: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> StructuredStatement {
        Self::replace(&Self::strip_all(body, cached), cached)
    }

    /// C# `StripAll`：先 `Strip`，再把各层 lambda 的 `StructuredBody` 递归 `StripAll`。
    fn strip_all(
        body: &StructuredStatement,
        cached: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> StructuredStatement {
        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        StructuredExpressionMap::map_block(
            &Self::strip(body, cached),
            &|node: Arc<SemanticExpression>| {
                let SemanticExpressionKind::Lambda {
                    delegate_type,
                    parameters,
                    body,
                    graph,
                    structured_body: Some(inner),
                    type_parameters,
                } = &node.kind
                else {
                    return node;
                };
                let inner = Self::strip_all(inner, cached);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: delegate_type.clone(),
                        parameters: parameters.clone(),
                        body: body.clone(),
                        graph: graph.clone(),
                        structured_body: Some(Box::new(inner)),
                        type_parameters: type_parameters.clone(),
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                })
            },
            none,
        )
    }

    /// C# `Replace`：读换 lambda；嵌套 lambda 体由 `SemanticExpressionMap::map_lambda` 递归改写。
    fn replace(
        body: &StructuredStatement,
        cached: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> StructuredStatement {
        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        StructuredExpressionMap::map_block(
            body,
            &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some(lambda) = cached.get(id)
                {
                    return lambda.clone();
                }
                node
            },
            none,
        )
    }

    /// C# `Cache`。
    fn cache(statement: &StructuredStatement) -> Option<(i32, Arc<SemanticExpression>)> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = statement
        else {
            return None;
        };
        if otherwise.is_some() {
            return None;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if operator.as_ref() != "==" {
            return None;
        }
        let SemanticExpressionKind::Local { id, .. } = &left.kind else {
            return None;
        };
        if !Self::is_cleared(right) {
            return None;
        }
        let StructuredStatement::Block { statements, .. } = &**then else {
            return None;
        };
        if statements.len() != 1 {
            return None;
        }
        let StructuredStatement::Semantic { statement, .. } = &statements[0] else {
            return None;
        };
        let SemanticStatementKind::Assign {
            target,
            value: made,
        } = &statement.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id: assigned, .. } = &target.kind else {
            return None;
        };
        if assigned != id || Self::lambda(made).is_none() {
            return None;
        }
        Some((*id, made.clone()))
    }

    /// <summary>赋的值是 lambda，或包着 lambda 的委托构造。</summary>
    fn lambda(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &value.kind {
            SemanticExpressionKind::Lambda { .. } => Some(value.clone()),
            SemanticExpressionKind::NewObject { arguments, .. }
                if arguments.len() == 1
                    && matches!(arguments[0].kind, SemanticExpressionKind::Lambda { .. }) =>
            {
                Some(value.clone())
            }
            _ => None,
        }
    }

    /// C# `IsCleared`。
    fn is_cleared(value: &SemanticExpression) -> bool {
        matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Default" && arguments.is_empty()
        ) || matches!(
            &value.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(value) == Some(0)
    }

    /// C# `Collect`。
    fn collect(
        statement: &StructuredStatement,
        cached: &RefCell<HashMap<i32, Arc<SemanticExpression>>>,
    ) {
        if let Some((id, lambda)) = Self::cache(statement) {
            cached.borrow_mut().entry(id).or_insert(lambda);
            return;
        }

        if let StructuredStatement::Block { statements, .. } = statement {
            for item in statements.iter() {
                Self::collect(item, cached);
            }
            return;
        }

        StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
            Self::collect(child, cached);
            child.clone()
        });
    }

    /// C# `Strip`。
    fn strip(
        statement: &StructuredStatement,
        cached: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> StructuredStatement {
        if let StructuredStatement::Block {
            statements,
            evidence,
        } = statement
        {
            let kept: Vec<StructuredStatement> = statements
                .iter()
                .filter(|item| {
                    let is_cache = Self::cache(item)
                        .is_some_and(|(id, _)| cached.contains_key(&id));
                    let is_clear = matches!(
                        item,
                        StructuredStatement::Semantic { statement, .. }
                            if matches!(
                                &statement.kind,
                                SemanticStatementKind::Assign { target, value }
                                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if cached.contains_key(id))
                                        && Self::is_cleared(value)
                            )
                    );
                    !is_cache && !is_clear
                })
                .map(|item| Self::strip(item, cached))
                .collect();
            return StructuredStatement::Block {
                statements: Arc::from(kept),
                evidence: evidence.clone(),
            };
        }

        StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
            Self::strip(child, cached)
        })
    }
}
