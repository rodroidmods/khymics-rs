//! Port of `Khymics.Decompiler/Structuring/StructuredZeroedFieldStorePass.cs`
//! (269 lines): 刚清零的值类型局部上再写零的字段写删掉。
//!
//! `NodePathfindingData data = default; data.f = 0f; data.hasParent = false; return data;`
//! 写进去的就是那处存储现有的值，删掉不改任何一次读到的值。
//!
//! NOTE(port): C# `context.FieldLookup as ITrivialConstructorLookup` 在 Rust 无 downcast，
//! 落为 `with_lookups` 槽位（同 `structured_componentwise_vector_pass.rs` 惯例，
//! `constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>`，默认 `None`）。
//! C# 末尾 `ReferenceEquals` 逐句判变在 Rust 值语义下以结构等价判，终局树相同。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_resolvers::ITrivialConstructorLookup;
use crate::semantics::whole_value_zeroing::WholeValueZeroing;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredZeroedFieldStorePass : IStructuredResugaringPass`。
pub struct StructuredZeroedFieldStorePass {
    /// 见文件头 NOTE(port)：平凡构造器查找面槽位（默认 `None`）。
    constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
}

impl Default for StructuredZeroedFieldStorePass {
    fn default() -> Self {
        Self { constructors: None }
    }
}

impl StructuredZeroedFieldStorePass {
    pub fn new() -> Self {
        Self::default()
    }

    /// NOTE(port): 槽位接线面（C# 无对应构造——C# 经 `context.FieldLookup` 向下转型）。
    pub fn with_lookups(
        constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    ) -> Self {
        Self { constructors }
    }

    fn rewrite_core(
        &self,
        body: StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        let captured = Self::collect_captured_locals(&body);
        let constructors_face = self
            .constructors
            .clone()
            .or_else(|| context.trivial_constructors.clone());
        let constructors: Option<&dyn ITrivialConstructorLookup> = constructors_face
            .as_ref()
            .map(|lookup| lookup.as_ref() as &dyn ITrivialConstructorLookup);
        Self::rewrite_block(&body, &captured, constructors)
    }

    fn collect_captured_locals(body: &StructuredStatement) -> HashSet<i32> {
        fn visit(
            expression: &SemanticExpression,
            inside_lambda: bool,
            outer: &mut HashSet<i32>,
            inner: &mut HashSet<i32>,
        ) {
            if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
                for node in CoreWalk::all(Some(&Arc::new(expression.clone()))) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        inner.insert(*id);
                    }
                }
                return;
            }
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                if inside_lambda {
                    inner.insert(*id);
                } else {
                    outer.insert(*id);
                }
            }
            for child in CoreWalk::children(expression) {
                visit(&child, inside_lambda, outer, inner);
            }
        }

        let mut outer: HashSet<i32> = HashSet::new();
        let mut inner: HashSet<i32> = HashSet::new();
        for statement in StructuredExpressionWalk::semantics(body) {
            for root in StructuredExpressionWalk::direct_roots(&StructuredStatement::Semantic {
                statement: statement.clone(),
                evidence: statement.evidence.clone(),
            }) {
                visit(&root, false, &mut outer, &mut inner);
            }
        }
        outer.retain(|id| inner.contains(id));
        outer
    }

    fn rewrite_block(
        block: &StructuredStatement,
        captured: &HashSet<i32>,
        constructors: Option<&dyn ITrivialConstructorLookup>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence: block_evidence,
        } = block
        else {
            return block.clone();
        };
        let mapped: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| {
                StructuredRewrite::map_children(
                    statement,
                    JumpScope::root(None),
                    &|child, _scope| Self::rewrite_block(child, captured, constructors),
                )
            })
            .collect();

        let mut dropped: HashSet<usize> = HashSet::new();
        for index in 0..mapped.len() {
            let StructuredStatement::Semantic { statement, .. } = &mapped[index] else {
                continue;
            };
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if captured.contains(id) {
                continue;
            }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
            {
                Self::sweep(&mapped, index, *id, &mut dropped, constructors, Vec::new());
            } else if matches!(target.ty, TypeConstraint::ManagedValue { .. })
                && let SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    members,
                    collection_items,
                    ..
                } = &value.kind
                && members.is_empty()
                && collection_items.is_empty()
                && !arguments.is_empty()
                && let Some(assigned) = constructors.and_then(|lookup| {
                    lookup.trivial_constructor_fields(object_type, arguments.len() as i32)
                })
            {
                let written: Vec<Vec<String>> = assigned
                    .iter()
                    .map(|field| vec![field.name.to_string()])
                    .collect();
                Self::sweep(&mapped, index, *id, &mut dropped, constructors, written);
            }
        }

        if dropped.is_empty()
            && mapped
                .iter()
                .zip(statements.iter())
                .all(|(now, then)| now == then)
        {
            return block.clone();
        }
        let _ = block_evidence;
        StructuredStatementFactory::block(
            mapped
                .into_iter()
                .enumerate()
                .filter(|(index, _)| !dropped.contains(index))
                .map(|(_, statement)| statement),
        )
    }

    /// 从清零（或平凡构造）那句往下删零值写，直到 v 被别的方式提到或碰到标签。
    fn sweep(
        statements: &[StructuredStatement],
        start: usize,
        local: i32,
        dropped: &mut HashSet<usize>,
        constructors: Option<&dyn ITrivialConstructorLookup>,
        mut written: Vec<Vec<String>>,
    ) {
        for index in start + 1..statements.len() {
            let mut labels: Vec<Arc<str>> = Vec::new();
            StructuredLabels::collect_labels(&statements[index], &mut labels);
            if !labels.is_empty() {
                return;
            }

            if let Some((target, value)) = Self::try_field_write(&statements[index])
                && let Some(chain) = Self::chain(&target, local)
                && !CoreWalk::all(Some(&Arc::new(value.clone())))
                    .iter()
                    .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local))
            {
                if WholeValueZeroing::is_zero(&value, constructors)
                    && !written.iter().any(|other| Self::overlaps(other, &chain))
                {
                    dropped.insert(index);
                } else {
                    written.push(chain);
                }
                continue;
            }

            if StructuredExpressionWalk::count_locals(&statements[index]).contains_key(&local) {
                return;
            }
        }
    }

    /// 统一提取字段写（含已折回成内联平凡 setter/getter 后备字段的属性赋值）。
    fn try_field_write(
        statement: &StructuredStatement,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return None;
        };
        match &sem.kind {
            SemanticStatementKind::Assign { target, value } => {
                if let SemanticExpressionKind::Field {
                    is_static: false, ..
                } = &target.kind
                {
                    return Some(((**target).clone(), (**value).clone()));
                }
                if let SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(backing),
                    receiver: Some(receiver),
                    ..
                } = &target.kind
                {
                    let field = SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: backing.clone(),
                            receiver: Some(receiver.clone()),
                            is_static: false,
                        },
                        value.ty.clone(),
                        sem.evidence.clone(),
                    );
                    return Some((field, (**value).clone()));
                }
                None
            }
            SemanticStatementKind::Expression { value } => {
                if let SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Setter,
                    inlined_field: Some(backing),
                    receiver: Some(receiver),
                    arguments,
                    ..
                } = &value.kind
                    && arguments.len() == 1
                {
                    let field = SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: backing.clone(),
                            receiver: Some(receiver.clone()),
                            is_static: false,
                        },
                        arguments[0].ty.clone(),
                        value.evidence.clone(),
                    );
                    return Some((field, arguments[0].clone()));
                }
                None
            }
            _ => None,
        }
    }

    /// v 里内嵌字段的访问链：每一层接收者都是值类型、最底下是 v 本身。
    fn chain(target: &SemanticExpression, local: i32) -> Option<Vec<String>> {
        let mut chain: Vec<String> = Vec::new();
        let current: &SemanticExpression = target;
        loop {
            let (field_name, receiver_owned);
            let receiver: &SemanticExpression = match &current.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(rec),
                    is_static: false,
                } if matches!(rec.ty, TypeConstraint::ManagedValue { .. }) => {
                    field_name = key.name.clone();
                    receiver_owned = (**rec).clone();
                    &receiver_owned
                }
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(backed),
                    receiver: Some(rec),
                    ..
                } if matches!(rec.ty, TypeConstraint::ManagedValue { .. }) => {
                    field_name = backed.name.clone();
                    receiver_owned = (**rec).clone();
                    &receiver_owned
                }
                _ => return None,
            };
            chain.insert(0, field_name.to_string());
            if let SemanticExpressionKind::Local { id, .. } = &receiver.kind {
                return (*id == local).then_some(chain);
            }
            // 继续往里走：所有权在本迭代内，下一圈的 current 借用它不成立，
            // 故把链的剩余部分展开到一个 owned 游标上递归求解。
            return Self::chain_inner(receiver, local).map(|mut rest| {
                rest.extend(chain);
                rest
            });
        }
    }

    fn chain_inner(receiver: &SemanticExpression, local: i32) -> Option<Vec<String>> {
        // receiver 本身就是一条以 v 结尾的链时返回其字段名链，反之 None。
        // 以 owned 游标迭代，避免借用环。
        let mut chain: Vec<String> = Vec::new();
        let mut current_owned: SemanticExpression = receiver.clone();
        loop {
            let next_owned: SemanticExpression;
            match &current_owned.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(rec),
                    is_static: false,
                } if matches!(rec.ty, TypeConstraint::ManagedValue { .. }) => {
                    chain.insert(0, key.name.to_string());
                    next_owned = (**rec).clone();
                }
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(backed),
                    receiver: Some(rec),
                    ..
                } if matches!(rec.ty, TypeConstraint::ManagedValue { .. }) => {
                    chain.insert(0, backed.name.to_string());
                    next_owned = (**rec).clone();
                }
                _ => return None,
            }
            if let SemanticExpressionKind::Local { id, .. } = &next_owned.kind {
                return (*id == local).then_some(chain);
            }
            current_owned = next_owned;
        }
    }

    /// 一条链是另一条的前缀：写的是同一处存储，或一处包含另一处。
    fn overlaps(left: &[String], right: &[String]) -> bool {
        left.iter().zip(right.iter()).all(|(a, b)| a == b)
    }
}

impl IStructuredResugaringPass for StructuredZeroedFieldStorePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(self.rewrite_core(*body, context))
    }
}
