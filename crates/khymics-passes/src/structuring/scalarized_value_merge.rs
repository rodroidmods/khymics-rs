//! Port of `Khymics.Decompiler/Structuring/ScalarizedValueMerge.cs` (471 lines):
//! LLVM 的 SROA 把按值走的结构体拆成每个字段一颗标量：两路选一颗值（`v = c ? a : b`）、循环里换值，到机器码里是每个字段各一个 φ。
//! 结构化之后是一组局部，每次都整组地从同一颗该类型的值按字段赋：
//! `if (c) { f1 = a.f1; f2 = a.f2; … } else { f1 = b.f1; f2 = b.f2; … }  t.f1 = f1; t.f2 = f2; …`
//! （g3 PatrolRewardsManager：ObscuredDouble 的六个私有字段各一个局部，逐字段写回另一个 ObscuredDouble，CS0122）。
//!
//! 这组局部就是一颗该类型的值：每一串换成 `v = a;`，读 fk 的地方读 `v.fk`，后面的逐字段拷贝随之收成 `t = v`。
//! 判据只看数据流和 metadata 布局：一串是同一块里相邻的几句，盖住这个值类型的全部实例字段、读同一个纯来源；
//! 组里每个局部的每次写都落在这样的串里（按引用传、foreach / using / catch 绑定都不行），串数至少两串
//! （只有一串时是普通的逐字段读，「局部即字段」已经处理）。lambda 里提到组里的局部时不动。
//!
//! NOTE(port): C# `Func<TypeKey, ImmutableArray<ValueTypeField>?> fields` 在 Rust 落为泛型
//! `&dyn Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>` 的等价面
//! `fields: &F where F: Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>`（`ValueTypeField` 取
//! `semantics::semantic_resolvers` 的布局面）。C# `HashSet<StructuredStatement>` 的
//! `ReferenceEqualityComparer` 在 Rust 以 `*const StructuredStatement` 指针集镜像（同一棵借用树内比对）。
//! `DropRestoredFields` 里 `restores` 的删除同样逐字走 `Without`（Try 只认 Body / Handler）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::semantic_resolvers::ValueTypeField;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;

/// C# `ScalarizedValueMerge`（internal static）。
pub struct ScalarizedValueMerge;

/// C# `Invalid = 1 << 20`。
const INVALID: i32 = 1 << 20;

/// C# `Run`（private sealed record）。
#[derive(Clone)]
struct Run {
    source: Arc<SemanticExpression>,
    ty: TypeKey,
    members: Vec<(FieldKey, Arc<SemanticExpression>)>,
    length: usize,
}

impl Run {
    /// C# `Signature`。
    fn signature(&self) -> String {
        let mut ordered: Vec<&(FieldKey, Arc<SemanticExpression>)> = self.members.iter().collect();
        ordered.sort_by(|a, b| a.0.name.cmp(&b.0.name));
        let joined = ordered
            .iter()
            .map(|(field, local)| {
                let SemanticExpressionKind::Local { id, .. } = local.kind else {
                    unreachable!("Run members 恒为 Local")
                };
                format!("{}:{}", field.name, id)
            })
            .collect::<Vec<_>>()
            .join(";");
        format!("{}@{}", joined, self.ty)
    }
}

/// C# `PartialRun`（private sealed record）。
#[derive(Clone)]
struct PartialRun {
    whole: Arc<SemanticExpression>,
    #[allow(dead_code)] // C# PartialRun.Source 原样保留
    source: Arc<SemanticExpression>,
    members: Vec<(FieldKey, Arc<SemanticExpression>)>,
    length: usize,
}

impl PartialRun {
    /// C# `Signature`。
    fn signature(&self) -> String {
        let mut ordered: Vec<&(FieldKey, Arc<SemanticExpression>)> = self.members.iter().collect();
        ordered.sort_by(|a, b| a.0.name.cmp(&b.0.name));
        let joined = ordered
            .iter()
            .map(|(field, local)| {
                let SemanticExpressionKind::Local { id, .. } = local.kind else {
                    unreachable!("PartialRun members 恒为 Local")
                };
                format!("{}:{}", field.name, id)
            })
            .collect::<Vec<_>>()
            .join(";");
        let SemanticExpressionKind::Local { id, .. } = self.whole.kind else {
            unreachable!("PartialRun.Whole 恒为 Local")
        };
        format!("{}|{}", joined, id)
    }
}

impl ScalarizedValueMerge {
    /// C# `Merge(Block, Func<TypeKey, ImmutableArray<ValueTypeField>?>)`。
    pub fn merge<F>(body: &StructuredStatement, fields: &F) -> StructuredStatement
    where
        F: Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>,
    {
        let mut runs: Vec<Run> = Vec::new();
        Self::collect(body, fields, &mut runs);
        if runs.len() < 2 {
            return body.clone();
        }

        let captured = Self::captured_locals(body);
        let mut next_id = StructuredLocalNumbering::next_outer_id(
            StructuredExpressionWalk::all(body)
                .iter()
                .filter_map(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                }),
        );
        let mut accepted: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
        let mut members: HashMap<i32, (FieldKey, TypeConstraint, Arc<SemanticExpression>)> =
            HashMap::new();
        for (signature, group) in Self::group_runs(&runs) {
            let count = group.len();
            let first = &runs[group[0]];
            if count < 2
                || first.members.iter().any(|(_, local)| {
                    let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                        return true;
                    };
                    captured.contains(id)
                        || members.contains_key(id)
                        || Self::writes(body, *id) != count as i32
                })
            {
                continue;
            }

            let evidence = first.source.evidence.clone();
            let value = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: next_id,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: TypeConstraint::ManagedValue {
                    ty: first.ty.clone(),
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            });
            next_id += 1;
            accepted.insert(signature, value.clone());
            let layout = fields(&first.ty);
            for (field, local) in &first.members {
                let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                    unreachable!("Run members 恒为 Local")
                };
                let local_ty = match &local.kind {
                    SemanticExpressionKind::Local { .. } => local.ty.clone(),
                    _ => unreachable!(),
                };
                members.insert(
                    *id,
                    (
                        field.clone(),
                        Self::field_type(layout.as_deref(), field).unwrap_or(local_ty),
                        value.clone(),
                    ),
                );
            }
        }

        if accepted.is_empty() {
            return body.clone();
        }

        let merged = Self::replace(body, fields, &accepted);
        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        StructuredExpressionMap::map(
            &merged,
            &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some((field, ty, value)) = members.get(id)
                {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: field.clone(),
                            receiver: Some(value.clone()),
                            is_static: false,
                        },
                        ty: ty.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
                node
            },
            none,
        )
    }

    /// C# `DropRestoredFields(Block, Func<TypeKey, ImmutableArray<ValueTypeField>?>)`。
    /// 半拆：SROA 只把值类型的一部分字段拆成单独的 φ，其余整颗走（g3 DifficultyManager.SyncBombsAttack：ObscuredFloat 尾部的两个 bool）。
    /// 结构化之后是 `if (c) { f = a.f; w = a; } else { f = b.f; w = b; }  w.f = f;`：每一串是同一块里相邻的一句整颗读 `w = s`
    /// 加几句同一纯来源的字段读 `Lk = s.fk`，汇合之后逐字段写回 `w.fk = Lk`。
    ///
    /// w 只被这些串整颗写、被这些写回按字段写，Lk 只在这些串里写（声明占位不算）时，每串之后 `w.fk == Lk`，写回之间也保持：
    /// 写回重写的是 w 里已有的值，删掉。没人再读的 `Lk = s.fk` 随之删掉（字段私有时那是 CS0122）。lambda 里提到的不动。
    pub fn drop_restored_fields<F>(body: &StructuredStatement, fields: &F) -> StructuredStatement
    where
        F: Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>,
    {
        let mut runs: Vec<PartialRun> = Vec::new();
        Self::collect_partial(body, fields, &mut runs);
        if runs.is_empty() {
            return body.clone();
        }

        let captured = Self::captured_locals(body);
        let mut restores: HashSet<*const StructuredStatement> = HashSet::new();
        let mut dropped: HashSet<i32> = HashSet::new();
        for (signature, group) in Self::group_partial_runs(&runs) {
            let _ = signature;
            let count = group.len();
            let first = &runs[group[0]];
            let SemanticExpressionKind::Local { id: whole_id, .. } = &first.whole.kind else {
                unreachable!("PartialRun.Whole 恒为 Local")
            };
            if captured.contains(whole_id)
                || first.members.iter().any(|(_, local)| {
                    let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                        return true;
                    };
                    captured.contains(id)
                        || dropped.contains(id)
                        || Self::declared_writes(body, *id) != count as i32
                })
            {
                continue;
            }

            let found = Self::restores(body, first);
            if found.is_empty()
                || Self::declared_writes(body, *whole_id) != count as i32 + found.len() as i32
            {
                continue;
            }

            restores.extend(found);
            for (_, local) in &first.members {
                if let SemanticExpressionKind::Local { id, .. } = local.kind {
                    dropped.insert(id);
                }
            }
        }

        if restores.is_empty() {
            return body.clone();
        }

        let body = Self::without(body, &|statement| {
            restores.contains(&(statement as *const StructuredStatement))
        });
        let counts = StructuredExpressionWalk::count_locals(&body);
        let unread: HashSet<i32> = dropped
            .iter()
            .copied()
            .filter(|id| counts.get(id).copied().unwrap_or(0) == Self::writes(&body, *id))
            .collect();
        if unread.is_empty() {
            return body;
        }
        Self::without(&body, &|statement| {
            matches!(
                statement,
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, .. },
                        ..
                    },
                    ..
                } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if unread.contains(id))
            )
        })
    }

    /// lambda 里提到的局部集合（C# 两处 `captured` 同式）。
    fn captured_locals(body: &StructuredStatement) -> HashSet<i32> {
        let mut captured: HashSet<i32> = HashSet::new();
        for lambda in StructuredExpressionWalk::all(body) {
            if matches!(lambda.kind, SemanticExpressionKind::Lambda { .. }) {
                for local in SemanticExpressionWalk::all(Some(&lambda)) {
                    if let SemanticExpressionKind::Local { id, .. } = local.kind {
                        captured.insert(id);
                    }
                }
            }
        }
        captured
    }

    /// 按 `Signature` 分组（保首次出现顺序，对应 C# `GroupBy`）。
    fn group_runs(runs: &[Run]) -> Vec<(String, Vec<usize>)> {
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (index, run) in runs.iter().enumerate() {
            let signature = run.signature();
            match groups.iter_mut().find(|(key, _)| *key == signature) {
                Some((_, members)) => members.push(index),
                None => groups.push((signature, vec![index])),
            }
        }
        groups
    }

    fn group_partial_runs(runs: &[PartialRun]) -> Vec<(String, Vec<usize>)> {
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (index, run) in runs.iter().enumerate() {
            let signature = run.signature();
            match groups.iter_mut().find(|(key, _)| *key == signature) {
                Some((_, members)) => members.push(index),
                None => groups.push((signature, vec![index])),
            }
        }
        groups
    }

    fn collect_partial<F>(statement: &StructuredStatement, fields: &F, runs: &mut Vec<PartialRun>)
    where
        F: Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>,
    {
        if let StructuredStatement::Block { statements, .. } = statement {
            let mut index = 0usize;
            while index < statements.len() {
                if let Some(run) = Self::partial_run_at(statements, index, fields) {
                    index += run.length;
                    runs.push(run);
                    continue;
                }

                Self::collect_partial(&statements[index], fields, runs);
                index += 1;
            }

            return;
        }

        for child in Self::children_refs(statement) {
            Self::collect_partial(child, fields, runs);
        }
    }

    /// C# `PartialRunAt`：从 `start` 起相邻的一句 `w = s` 和至少一句 `Lk = s.fk`（次序不限）：同一个纯来源 s（有布局的值类型），字段、局部各不相同。
    fn partial_run_at<F>(
        statements: &[StructuredStatement],
        start: usize,
        fields: &F,
    ) -> Option<PartialRun>
    where
        F: Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>,
    {
        let source = match Self::whole_read(&statements[start]) {
            Some((_, whole)) => whole,
            None => Self::read(&statements[start]).map(|(_, read, _)| read)?,
        };
        let TypeConstraint::ManagedValue { ty, .. } = &source.ty else {
            return None;
        };
        let layout = fields(ty)?;
        if layout.len() <= 1 || !Self::is_pure(&source) {
            return None;
        }

        let mut target: Option<Arc<SemanticExpression>> = None;
        let mut members: Vec<(FieldKey, Arc<SemanticExpression>)> = Vec::new();
        let mut end = start;
        while end < statements.len() {
            if let Some((local, value)) = Self::whole_read(&statements[end])
                && target.is_none()
                && StructuralEquality::equal_expression(&value, &source)
            {
                target = Some(local);
            } else if let Some((member, from, key)) = Self::read(&statements[end])
                && StructuralEquality::equal_expression(&from, &source)
                && layout.iter().any(|item| FieldKey::same_definition(&item.key, &key))
                && members.iter().all(|(other_field, other_local)| {
                    !FieldKey::same_definition(other_field, &key)
                        && match &other_local.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                !matches!(&member.kind, SemanticExpressionKind::Local { id: mid, .. } if mid == id)
                            }
                            _ => true,
                        }
                })
            {
                members.push((key, member));
            } else {
                break;
            }
            end += 1;
        }

        let locals: HashSet<i32> = members
            .iter()
            .filter_map(|(_, local)| match &local.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let target = target?;
        let SemanticExpressionKind::Local { id: target_id, .. } = target.kind else {
            return None;
        };
        if members.is_empty()
            || locals.contains(&target_id)
            || SemanticExpressionWalk::all(Some(&source)).iter().any(|inner| {
                matches!(&inner.kind, SemanticExpressionKind::Local { id, .. } if *id == target_id || locals.contains(id))
            })
        {
            return None;
        }

        Some(PartialRun {
            whole: target,
            source,
            members,
            length: end - start,
        })
    }

    /// C# `WholeRead`：`w = s`：值类型局部整颗读一个同型的值。
    fn whole_read(
        statement: &StructuredStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        let SemanticExpressionKind::Local { .. } = target.kind else {
            return None;
        };
        let (
            TypeConstraint::ManagedValue { ty: held, .. },
            TypeConstraint::ManagedValue { ty: read, .. },
        ) = (&target.ty, &value.ty)
        else {
            return None;
        };
        if TypeKey::same_definition(held, read) {
            Some((target.clone(), value.clone()))
        } else {
            None
        }
    }

    /// C# `Restores`：写回 `w.fk = Lk`，字段与局部正是这一组里的一对。
    fn restores(
        statement: &StructuredStatement,
        run: &PartialRun,
    ) -> Vec<*const StructuredStatement> {
        if let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
            && let SemanticExpressionKind::Field {
                is_static: false,
                key,
                receiver: Some(receiver),
            } = &target.kind
            && let SemanticExpressionKind::Local { id: owner, .. } = receiver.kind
            && let SemanticExpressionKind::Local { id: value_id, .. } = value.kind
            && owner
                == match run.whole.kind {
                    SemanticExpressionKind::Local { id, .. } => id,
                    _ => unreachable!(),
                }
            && run.members.iter().any(|(field, local)| {
                matches!(&local.kind, SemanticExpressionKind::Local { id, .. } if *id == value_id)
                    && FieldKey::same_definition(field, key)
            })
        {
            return vec![statement as *const StructuredStatement];
        }

        let mut found: Vec<*const StructuredStatement> = Vec::new();
        for child in Self::children_refs(statement) {
            found.extend(Self::restores(child, run));
        }
        found
    }

    /// C# `DeclaredWrites`：局部被写了几句，声明占位（`Uninitialized` / `Default`）不算。
    fn declared_writes(statement: &StructuredStatement, id: i32) -> i32 {
        Self::writes(statement, id)
            - StructuredExpressionWalk::semantics(statement)
                .iter()
                .filter(|item| {
                    matches!(
                        &item.kind,
                        SemanticStatementKind::Assign { target, value }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id: t, .. } if *t == id)
                                && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "Uninitialized" | "Default") && arguments.is_empty())
                    )
                })
                .count() as i32
    }

    /// C# `Without(Block, drop)`。
    fn without(
        block: &StructuredStatement,
        drop: &dyn Fn(&StructuredStatement) -> bool,
    ) -> StructuredStatement {
        match Self::without_statement(block, drop) {
            StructuredStatement::Block {
                statements,
                evidence,
            } => StructuredStatement::Block {
                statements: Arc::from(
                    statements
                        .iter()
                        .filter(|statement| !drop(statement))
                        .cloned()
                        .collect::<Vec<_>>(),
                ),
                evidence,
            },
            other => other,
        }
    }

    /// C# `Without(Statement, drop)`（`Without(Block, …)` 先按 `drop` 滤一层再逐句递归）。
    fn without_statement(
        statement: &StructuredStatement,
        drop: &dyn Fn(&StructuredStatement) -> bool,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                let kept: Vec<StructuredStatement> = statements
                    .iter()
                    .filter(|item| !drop(item))
                    .map(|item| Self::without_statement(item, drop))
                    .collect();
                StructuredStatement::Block {
                    statements: Arc::from(kept),
                    evidence: statement.evidence().clone(),
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::without_statement(then, drop)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::without_statement(otherwise, drop))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::without_statement(body, drop)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::without_statement(body, drop)),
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
                body: Box::new(Self::without_statement(body, drop)),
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
                body: Box::new(Self::without_statement(body, drop)),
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
                body: Box::new(Self::without_statement(body, drop)),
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
                                body: Box::new(Self::without_statement(body, drop)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::without_statement(default, drop)),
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
                body: Box::new(Self::without_statement(body, drop)),
                handler: Box::new(Self::without_statement(handler, drop)),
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

    /// C# `FieldType`。
    fn field_type(layout: Option<&[ValueTypeField]>, field: &FieldKey) -> Option<TypeConstraint> {
        layout?
            .iter()
            .find(|item| FieldKey::same_definition(&item.key, field))
            .map(|item| item.ty.clone())
    }

    fn collect<F>(statement: &StructuredStatement, fields: &F, runs: &mut Vec<Run>)
    where
        F: Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>,
    {
        if let StructuredStatement::Block { statements, .. } = statement {
            let mut index = 0usize;
            while index < statements.len() {
                if let Some(run) = Self::run_at(statements, index, fields) {
                    index += run.length;
                    runs.push(run);
                    continue;
                }

                Self::collect(&statements[index], fields, runs);
                index += 1;
            }

            return;
        }

        for child in Self::children_refs(statement) {
            Self::collect(child, fields, runs);
        }
    }

    /// C# `Replace`。
    fn replace<F>(
        statement: &StructuredStatement,
        fields: &F,
        accepted: &HashMap<String, Arc<SemanticExpression>>,
    ) -> StructuredStatement
    where
        F: Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>,
    {
        match statement {
            StructuredStatement::Block {
                statements,
                evidence,
            } => {
                let mut items: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
                let mut index = 0usize;
                while index < statements.len() {
                    if let Some(run) = Self::run_at(statements, index, fields)
                        && let Some(value) = accepted.get(&run.signature())
                    {
                        items.push(StructuredStatement::Semantic {
                            statement: SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: value.clone(),
                                    value: run.source.clone(),
                                },
                                evidence: statements[index].evidence().clone(),
                            },
                            evidence: statements[index].evidence().clone(),
                        });
                        index += run.length;
                        continue;
                    }

                    items.push(Self::replace(&statements[index], fields, accepted));
                    index += 1;
                }

                StructuredStatement::Block {
                    statements: Arc::from(items),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::replace(then, fields, accepted)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::replace(otherwise, fields, accepted))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::replace(body, fields, accepted)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::replace(body, fields, accepted)),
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
                body: Box::new(Self::replace(body, fields, accepted)),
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
                body: Box::new(Self::replace(body, fields, accepted)),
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
                body: Box::new(Self::replace(body, fields, accepted)),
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
                                body: Box::new(Self::replace(body, fields, accepted)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::replace(default, fields, accepted)),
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
                body: Box::new(Self::replace(body, fields, accepted)),
                handler: Box::new(Self::replace(handler, fields, accepted)),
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

    /// C# `RunAt`：从 `start` 起相邻的几句 `Lk = S.fk`：同一个纯来源 S（值类型 T），字段各不相同、局部各不相同，正好盖住 T 的全部实例字段。
    fn run_at<F>(statements: &[StructuredStatement], start: usize, fields: &F) -> Option<Run>
    where
        F: Fn(&TypeKey) -> Option<Arc<[ValueTypeField]>>,
    {
        let (_, first_source, _) = Self::read(&statements[start])?;
        let TypeConstraint::ManagedValue { ty, .. } = &first_source.ty else {
            return None;
        };
        let layout = fields(ty)?;
        if layout.len() <= 1 || !Self::is_pure(&first_source) {
            return None;
        }

        let mut members: Vec<(FieldKey, Arc<SemanticExpression>)> = Vec::new();
        let mut end = start;
        while end < statements.len() && members.len() < layout.len() {
            let Some((local, source, field)) = Self::read(&statements[end]) else {
                break;
            };
            if !StructuralEquality::equal_expression(&source, &first_source)
                || !layout.iter().any(|item| FieldKey::same_definition(&item.key, &field))
                || !members.iter().all(|(member_field, member_local)| {
                    !FieldKey::same_definition(member_field, &field)
                        && match (&member_local.kind, &local.kind) {
                            (
                                SemanticExpressionKind::Local { id: existing, .. },
                                SemanticExpressionKind::Local { id: next, .. },
                            ) => existing != next,
                            _ => true,
                        }
                })
                || SemanticExpressionWalk::all(Some(&source)).iter().any(|inner| {
                    matches!(&inner.kind, SemanticExpressionKind::Local { id, .. } if matches!(&local.kind, SemanticExpressionKind::Local { id: lid, .. } if lid == id) || members.iter().any(|(_, m)| matches!(&m.kind, SemanticExpressionKind::Local { id: mid, .. } if mid == id)))
                })
            {
                break;
            }
            members.push((field, local));
            end += 1;
        }

        let ty = ty.clone();
        if members.len() == layout.len() {
            Some(Run {
                source: first_source,
                ty: ty.clone(),
                members,
                length: end - start,
            })
        } else {
            None
        }
    }

    /// C# `Read`：`L = S.f`：字段读，或折回成取值器的字段读（`valueOrDefault = Cpm.GetValueOrDefault()` 读的是 Nullable 的 value）。
    fn read(
        statement: &StructuredStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, FieldKey)> {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        match &value.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                key,
                receiver: Some(source),
            } => Some((target.clone(), source.clone(), key.clone())),
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(field),
                receiver: Some(source),
                arguments,
                ..
            } if arguments.is_empty() => Some((target.clone(), source.clone(), field.clone())),
            _ => None,
        }
    }

    /// C# `IsPure`：读它没有副作用、读几次都一样：局部、形参、字段链、下标纯的数组元素。
    fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_pure(receiver),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::is_pure(array)
                    && (matches!(index.kind, SemanticExpressionKind::Constant { .. })
                        || Self::is_pure(index))
                    && (match second {
                        None => true,
                        Some(second)
                            if matches!(second.kind, SemanticExpressionKind::Constant { .. }) =>
                        {
                            true
                        }
                        Some(second) => Self::is_pure(second),
                    })
            }
            _ => false,
        }
    }

    /// C# `Writes`：局部 `id` 被写了几句；在 foreach / using / catch 上绑定、或在条件里按引用传出，记成 `Invalid`。
    pub fn writes(statement: &StructuredStatement, id: i32) -> i32 {
        fn header(expression: &Arc<SemanticExpression>, id: i32) -> i32 {
            let wrapped = SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: expression.clone(),
                },
                evidence: expression.evidence.clone(),
            };
            if StructuredLocalWrites::writes_statement(&wrapped, id) {
                INVALID
            } else {
                0
            }
        }
        fn bound(expression: Option<&Arc<SemanticExpression>>, id: i32) -> i32 {
            match expression {
                Some(expr) if matches!(&expr.kind, SemanticExpressionKind::Local { id: bound_id, .. } if *bound_id == id) => {
                    INVALID
                }
                _ => 0,
            }
        }
        fn step(statement: &SemanticStatement, id: i32) -> i32 {
            if StructuredLocalWrites::writes_statement(statement, id) {
                1
            } else {
                0
            }
        }

        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => step(semantic, id),
            StructuredStatement::Block { statements, .. } => {
                statements.iter().map(|item| Self::writes(item, id)).sum()
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                header(condition, id)
                    + Self::writes(then, id)
                    + otherwise
                        .as_ref()
                        .map_or(0, |otherwise| Self::writes(otherwise, id))
            }
            StructuredStatement::While {
                condition, body, ..
            }
            | StructuredStatement::DoWhile {
                condition, body, ..
            } => header(condition, id) + Self::writes(body, id),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                step(initializer, id)
                    + header(condition, id)
                    + step(iterator, id)
                    + Self::writes(body, id)
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => bound(item.as_ref(), id) + header(collection, id) + Self::writes(body, id),
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => bound(Some(resource), id) + header(initializer, id) + Self::writes(body, id),
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                header(selector, id)
                    + cases
                        .iter()
                        .map(|case| match case {
                            StructuredStatement::SwitchCase { body, .. } => Self::writes(body, id),
                            _ => 0,
                        })
                        .sum::<i32>()
                    + Self::writes(default, id)
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                ..
            } => bound(exception.as_ref(), id) + Self::writes(body, id) + Self::writes(handler, id),
            _ => 0,
        }
    }

    /// C# `Children`（返回借用的子块引用面；下方 `children` 为拥有的等价面）。
    fn children_refs(statement: &StructuredStatement) -> Vec<&StructuredStatement> {
        match statement {
            StructuredStatement::Block { statements, .. } => statements.iter().collect(),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                let mut children = vec![then.as_ref()];
                if let Some(otherwise) = otherwise {
                    children.push(otherwise);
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
                    .filter_map(|case| match case {
                        StructuredStatement::SwitchCase { body, .. } => Some(body.as_ref()),
                        _ => None,
                    })
                    .collect();
                children.push(default);
                children
            }
            StructuredStatement::Try { body, handler, .. } => vec![body.as_ref(), handler.as_ref()],
            _ => Vec::new(),
        }
    }

    /// C# `Children`：直接子语句（拥有的等价面，逐字对应 C# 的 `IEnumerable<StructuredStatement>`）。
    pub fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        Self::children_refs(statement)
            .iter()
            .map(|child| (*child).clone())
            .collect()
    }
}
