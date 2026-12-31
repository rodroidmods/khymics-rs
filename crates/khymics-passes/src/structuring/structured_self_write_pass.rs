//! Port of `Khymics.Decompiler/Structuring/StructuredSelfWritePass.cs` (329 lines):
//! 把一个值类型成员写回它自己：`R.m = new T(R.m.a, R.m.b, R.m.c)`。结构体的帧拷贝（`ldur q0, [x, #f]; ldur x8, [x, #f+16]`）按布局切开之后，
//! 后半段拼回来就是这样；源码没有这一句，留着还写到私有成员（`ray.m_Direction`，CS0122）。R 可以是上一句刚从 S 拷来的局部，
//! 分量读 `S.m.a` 也算：紧跟着拷贝，两边还是同一个值。分量按布局顺序逐个比，读经内联取值器（`R.direction.x`）和直接读字段一样。
//! 同样来历的还有整颗拷贝的尾段写回值类型局部（`t.value.a = t.value.a`，20 字节的 `Color?` 切成 q0 + w8）。
//!
//! NOTE(port): C# 删句后接着跑 `StructuredUnusedAssignPass`（删没人读的赋值）再跑
//! `ExpressionInliningPass`；该趟已落地，此处直调
//! `StructuredUnusedAssignPass::rewrite`（其 `statics` 恒 None 的 NOTE 见其文件头）。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::expression_inlining_pass::ExpressionInliningPass;
use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_unused_assign_pass::StructuredUnusedAssignPass;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredSelfWritePass : IStructuredResugaringPass`。
pub struct StructuredSelfWritePass;

impl Default for StructuredSelfWritePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredSelfWritePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredSelfWritePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let Some(lookup) = context.field_lookup.as_deref() else {
            return body;
        };

        let rewriter = Rewriter {
            lookup,
            declaring: context.semantic.method.declaring_type.clone(),
        };
        let rewritten = rewriter.block(&body);
        // 删掉写回自己的一句之后，它读的拷贝（`keyframe2 = keyframe`）没人读了、被拷的那颗值只剩一处用（`keys[0] = keyframe`）：
        // 清掉没人读的赋值、把只用一次的临时量代回去。只在这一趟确实删过语句时跑——无条件跑会把临时量代进已经成形的 for 条件。
        if rewritten == *body {
            body
        } else {
            let cleaned = *StructuredUnusedAssignPass::new().rewrite(Box::new(rewritten), context);
            ExpressionInliningPass::new().rewrite(Box::new(cleaned), context)
        }
    }
}

/// C# 嵌套 `Rewriter(IInstanceFieldLookup lookup, TypeKey declaring)`。
struct Rewriter<'a> {
    lookup: &'a dyn IInstanceFieldLookup,
    declaring: TypeKey,
}

impl Rewriter<'_> {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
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
            if self.is_self_write_statement(statement, &output) {
                changed = true;
                continue;
            }

            let rewritten = self.nested(statement);
            changed |= rewritten != *statement;
            output.push(rewritten);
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

    /// C# `Block` 里删句的总判据（两条析取支按原文优先级）：
    /// 1) `R.f = new T(…)` 且 IsSelf，或值类型局部路径写回自身（SamePath）；
    /// 2) SelfWrite 的读写同一存储（或换根后同一存储），且写侧是值类型局部路径、或上一句刚写过。
    fn is_self_write_statement(
        &self,
        statement: &StructuredStatement,
        output: &[StructuredStatement],
    ) -> bool {
        let first = Self::first_arm(statement, self, output);
        if first {
            return true;
        }

        let Some((written, read)) = Self::self_write(statement) else {
            return false;
        };
        (Self::same_storage(&written, &read)
            || Self::same_storage(
                &Self::rerooted(&written, output),
                &Self::rerooted(&read, output),
            ))
            && (Self::is_value_local_path(&written) || Self::just_written(output, &written))
    }

    fn first_arm(
        statement: &StructuredStatement,
        rewriter: &Rewriter<'_>,
        output: &[StructuredStatement],
    ) -> bool {
        let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };
        if !matches!(target.kind, SemanticExpressionKind::Field { .. }) {
            return false;
        }
        let created_arm = matches!(value.kind, SemanticExpressionKind::NewObject { .. })
            && rewriter.is_self(target, value, Self::copied(output, target));
        let path_arm = Self::is_value_local_path(target) && Self::same_path(target, value);
        created_arm || path_arm
    }

    fn nested(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let new_then = self.block(then);
                let new_otherwise = otherwise.as_ref().map(|else_block| self.block(else_block));
                if new_then == **then
                    && match (&new_otherwise, otherwise) {
                        (None, None) => true,
                        (Some(new_else), Some(old_else)) => new_else == &**old_else,
                        _ => false,
                    }
                {
                    statement.clone()
                } else {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(new_then),
                        otherwise: new_otherwise.map(Box::new),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let new_body = self.block(body);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let new_body = self.block(body);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::DoWhile {
                        body: Box::new(new_body),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => {
                let new_body = self.block(body);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    }
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let new_body = self.block(body);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let new_body = self.block(body);
                if new_body == **body {
                    statement.clone()
                } else {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let mut new_cases: Vec<StructuredStatement> = Vec::with_capacity(cases.len());
                let mut any_changed = false;
                for item in cases.iter() {
                    match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => {
                            let new_body = self.block(body);
                            any_changed |= new_body != **body;
                            new_cases.push(StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(new_body),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            });
                        }
                        other => new_cases.push(other.clone()),
                    }
                }
                let new_default = self.block(default);
                any_changed |= new_default != **default;
                if !any_changed {
                    statement.clone()
                } else {
                    StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: Arc::from(new_cases),
                        default: Box::new(new_default),
                        evidence: evidence.clone(),
                    }
                }
            }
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
            } => {
                let new_body = self.block(body);
                let new_handler = self.block(handler);
                if new_body == **body && new_handler == **handler {
                    statement.clone()
                } else {
                    StructuredStatement::Try {
                        body: Box::new(new_body),
                        handler: Box::new(new_handler),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    }
                }
            }
            other => other.clone(),
        }
    }

    /// 目标的根局部若是上一句刚拷来的（`L = S`），S 上同一条路径读到的也是这个值。
    fn copied(
        before: &[StructuredStatement],
        target: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        let last = before.last()?;
        let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind:
                        SemanticStatementKind::Assign {
                            target: copy_target,
                            value: source,
                        },
                    ..
                },
            ..
        } = last
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id: copy_id, .. } = &copy_target.kind else {
            return None;
        };
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &target.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
            return None;
        };
        if id == copy_id {
            Some(source.clone())
        } else {
            None
        }
    }

    fn is_self(
        &self,
        target: &SemanticExpression,
        created: &SemanticExpression,
        alias: Option<Arc<SemanticExpression>>,
    ) -> bool {
        let SemanticExpressionKind::Field {
            key: target_key,
            receiver: Some(target_receiver),
            ..
        } = &target.kind
        else {
            return false;
        };
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            ..
        } = &created.kind
        else {
            return false;
        };
        if !members.is_empty()
            || arguments.is_empty()
            || self
                .lookup
                .value_type_instance_fields(object_type, Some(&self.declaring))
                .is_none_or(|layout| layout.is_empty())
        {
            return false;
        }
        let mut ordered: Vec<_> = self
            .lookup
            .value_type_instance_fields(object_type, Some(&self.declaring))
            .expect("checked above")
            .iter()
            .cloned()
            .collect();
        ordered.sort_by_key(|field| field.offset);
        if ordered.len() != arguments.len() {
            return false;
        }

        for index in 0..ordered.len() {
            let component = Self::normal(&arguments[index]);
            let SemanticExpressionKind::Field {
                key: component_key,
                is_static: false,
                receiver: Some(holder),
            } = &component.kind
            else {
                return false;
            };
            if component_key.name != ordered[index].key.name {
                return false;
            }
            let member = Self::normal(holder);
            let SemanticExpressionKind::Field {
                key: member_key,
                is_static: false,
                receiver: Some(owner),
            } = &member.kind
            else {
                return false;
            };
            if member_key.name != target_key.name {
                return false;
            }
            let owner_matches = StructuralEquality::equal_expression(owner, target_receiver)
                || alias.as_ref().is_some_and(|alias_expr| {
                    StructuralEquality::equal_expression(owner, alias_expr)
                });
            if !owner_matches {
                return false;
            }
        }

        true
    }

    /// 写回自己的一句：`R.f = R.f`，或折回成内联 setter 的 `R.set_f(R.get_f())`。重叠的两段宽搬运（28 字节的 Keyframe 按
    /// `[0, 16)` 与 `[12, 28)` 两条 q 寄存器抄）整颗收回之后，第二段抄的那个字段就成了这样一句。
    fn self_write(
        statement: &StructuredStatement,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        match statement {
            StructuredStatement::Semantic {
                statement:
                    khymics_core::ir::SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } => {
                let written = Self::normal(target);
                if matches!(
                    written.kind,
                    SemanticExpressionKind::Field {
                        is_static: false,
                        ..
                    }
                ) {
                    Some((written, (**value).clone()))
                } else {
                    None
                }
            }
            StructuredStatement::Semantic {
                statement:
                    khymics_core::ir::SemanticStatement {
                        kind: SemanticStatementKind::Expression { value },
                        ..
                    },
                ..
            } => {
                let SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Setter,
                    inlined_field: Some(field),
                    receiver: Some(receiver),
                    arguments,
                    ..
                } = &value.kind
                else {
                    return None;
                };
                if arguments.len() != 1 {
                    return None;
                }
                let argument = &arguments[0];
                let written = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: field.clone(),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: argument.ty.clone(),
                    evidence: value.evidence.clone(),
                };
                Some((written, argument.clone()))
            }
            _ => None,
        }
    }

    /// 上一句刚写过这条路径所在的那颗存储（整颗写，或它上面的另一个字段）：这一句读写的位置都已经求过值，抛不了异常，写回自己什么也没改。
    fn just_written(before: &[StructuredStatement], written: &SemanticExpression) -> bool {
        let Some(last) = before.last() else {
            return false;
        };
        let written_normal = Self::normal(written);
        let SemanticExpressionKind::Field {
            receiver: Some(holder),
            ..
        } = &written_normal.kind
        else {
            return false;
        };
        let holder = holder.clone();
        let path: SemanticExpression = match Self::self_write(last) {
            Some((previous, _)) => previous,
            None => match last {
                StructuredStatement::Semantic {
                    statement:
                        khymics_core::ir::SemanticStatement {
                            kind: SemanticStatementKind::Assign { target: whole, .. },
                            ..
                        },
                    ..
                } => Self::normal(whole),
                _ => return false,
            },
        };

        let mut current = path;
        loop {
            if Self::same_storage(&current, &holder) || Self::same_storage(&current, written) {
                return true;
            }
            let next = Self::normal(&current);
            match &next.kind {
                SemanticExpressionKind::Field {
                    key: _,
                    is_static: false,
                    receiver: Some(inner),
                } => {
                    let inner = inner.clone();
                    current = Self::normal(&inner);
                }
                _ => return false,
            }
        }
    }

    /// 同一处存储：字段链按名字逐层比，数组元素比数组与下标（下标要纯），局部比编号；内联的取值器当它的后备字段。
    fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let a = Self::normal(left);
        let b = Self::normal(right);
        match (&a.kind, &b.kind) {
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    is_static: false,
                    receiver: Some(a_receiver),
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    is_static: false,
                    receiver: Some(b_receiver),
                },
            ) => a_key.name == b_key.name && Self::same_storage(a_receiver, b_receiver),
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    is_static: true,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    is_static: true,
                    ..
                },
            ) => {
                a_key.name == b_key.name
                    && TypeKey::same_definition(&a_key.declaring_type, &b_key.declaring_type)
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: a_array,
                    index: a_index,
                    second: a_second,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: b_array,
                    index: b_index,
                    second: b_second,
                    ..
                },
            ) => {
                Self::same_storage(a_array, b_array)
                    && matches!(
                        a_index.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Constant { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                    && StructuralEquality::equal_expression(a_index, b_index)
                    && match (a_second, b_second) {
                        (None, None) => true,
                        (Some(a_two), Some(b_two)) => {
                            StructuralEquality::equal_expression(a_two, b_two)
                        }
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    /// 同一条字段链，中间可以有内联的取值器（`t.GetValueOrDefault().a` 读的就是 `t.value.a`）。
    fn same_path(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let a = Self::normal(left);
        let b = Self::normal(right);
        match (&a.kind, &b.kind) {
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    is_static: false,
                    receiver: Some(a_receiver),
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    is_static: false,
                    receiver: Some(b_receiver),
                },
            ) => a_key.name == b_key.name && Self::same_path(a_receiver, b_receiver),
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            _ => false,
        }
    }

    /// 值类型局部上的字段链：读写都碰不到别的存储，也不会空引用。
    fn is_value_local_path(expression: &SemanticExpression) -> bool {
        let normalized = Self::normal(expression);
        match &normalized.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => Self::is_value_local_path(receiver),
            SemanticExpressionKind::Local { .. } => {
                matches!(normalized.ty, TypeConstraint::ManagedValue { .. })
            }
            _ => false,
        }
    }

    /// 字段路径的根换成本块里最近一次整颗拷贝进它的那处存储（拷贝之后到这里根与源都没被写过，中间也没有可能写堆的语句）：
    /// RayFire RFParticles.GetCurveSizeOverLifeTime 的 `keyframe2 = keyframe; keys[0] = keyframe; keys[0].outTangent = keyframe2.outTangent;`
    /// 两边都换回 `keyframe.outTangent`——重叠的两段搬运整颗收回之后，第二段抄的那个字段是写回自己，只是两边各隔了一次拷贝。
    fn rerooted(path: &SemanticExpression, before: &[StructuredStatement]) -> SemanticExpression {
        let mut fields: Vec<SemanticExpression> = Vec::new();
        let mut root = Self::normal(path);
        while let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(inner),
            ..
        } = &root.kind
        {
            let inner = inner.clone();
            fields.push(root.clone());
            root = Self::normal(&inner);
        }

        if fields.is_empty() {
            return path.clone();
        }

        for _depth in 0..4 {
            match Self::source(&root, before) {
                Some(source) => root = source,
                None => break,
            }
        }

        let mut rebuilt = root;
        for index in (0..fields.len()).rev() {
            let field_expr = &fields[index];
            let SemanticExpressionKind::Field { key, is_static, .. } = &field_expr.kind else {
                unreachable!("collected Field above")
            };
            rebuilt = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(Arc::new(rebuilt)),
                    is_static: *is_static,
                },
                ty: field_expr.ty.clone(),
                evidence: field_expr.evidence.clone(),
            };
        }

        rebuilt
    }

    /// 块里往回最近一次整颗写进 `root` 的值（局部 / 字段 / 数组元素这种存储、不含调用）；之后根或源被写过、或有调用 / 写堆就不算。
    fn source(
        root: &SemanticExpression,
        before: &[StructuredStatement],
    ) -> Option<SemanticExpression> {
        let mut written_locals: HashSet<i32> = HashSet::new();
        let mut heap_touched = false;
        for index in (0..before.len()).rev() {
            let StructuredStatement::Semantic { statement, .. } = &before[index] else {
                return None;
            };

            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && Self::same_storage(target, root)
            {
                let stored = Self::normal(value);
                let stored_is_storage = matches!(
                    stored.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                );
                let stored_has_call = SemanticExpressionWalk::all(Some(&Arc::new(stored.clone())))
                    .iter()
                    .any(|node| {
                        matches!(
                            node.kind,
                            SemanticExpressionKind::Call { .. }
                                | SemanticExpressionKind::RuntimeIntrinsic { .. }
                        )
                    });
                let invalidated = match &stored.kind {
                    SemanticExpressionKind::Local { id, .. } => written_locals.contains(id),
                    _ => heap_touched,
                };
                return if stored_is_storage
                    && !stored_has_call
                    && !invalidated
                    && !Self::rooted_at_written(&stored, &written_locals)
                {
                    Some(stored)
                } else {
                    None
                };
            }

            let has_effect = SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::RuntimeIntrinsic { .. }
                    )
                })
                || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if !matches!(target.kind, SemanticExpressionKind::Local { .. }))
                || !matches!(
                    statement.kind,
                    SemanticStatementKind::Assign { .. } | SemanticStatementKind::Expression { .. }
                );
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                written_locals.insert(*id);
            }

            // 根本身在这之后被写过（局部按编号；堆上的根遇到写堆 / 调用就说不清）。
            let root_invalidated = match &root.kind {
                SemanticExpressionKind::Local { id, .. } => written_locals.contains(id),
                _ => has_effect,
            };
            if root_invalidated {
                return None;
            }

            heap_touched |= has_effect;
        }

        None
    }

    /// 存储路径的根是之后被写过的局部。
    fn rooted_at_written(stored: &SemanticExpression, written_locals: &HashSet<i32>) -> bool {
        let mut current = Self::normal(stored);
        while let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(inner),
            ..
        } = &current.kind
        {
            let inner = inner.clone();
            current = Self::normal(&inner);
        }

        while let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } = &current.kind
        {
            let index_written = matches!(&index.kind, SemanticExpressionKind::Local { id, .. } if written_locals.contains(id));
            let second_written = second.as_ref().is_some_and(|second_expr| {
                matches!(&second_expr.kind, SemanticExpressionKind::Local { id, .. } if written_locals.contains(id))
            });
            if index_written || second_written {
                return true;
            }
            let array = array.clone();
            current = Self::normal(&array);
        }

        matches!(&current.kind, SemanticExpressionKind::Local { id, .. } if written_locals.contains(id))
    }

    /// 折回去的内联取值器（`R.direction`）就是读它的后备字段。
    fn normal(value: &SemanticExpression) -> SemanticExpression {
        if let SemanticExpressionKind::Call {
            inlined_accessor: InlinedAccessorKind::Getter,
            inlined_field: Some(field),
            receiver: Some(receiver),
            ..
        } = &value.kind
        {
            SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            }
        } else {
            value.clone()
        }
    }
}
