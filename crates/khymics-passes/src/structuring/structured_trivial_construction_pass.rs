//! Port of `Khymics.Decompiler/Structuring/StructuredTrivialConstructionPass.cs`
//! (1103 lines): 内联掉的平凡构造器写回 new。
//!
//! C# 内层 `Rewriter` 类落为本文件私有的 `Rewriter` 结构体；C# 静态助手落为自由
//! 函数。查找面与兄弟文件同径用槽位：`ITrivialConstructorLookup` 与
//! `IInlinedAccessorPolicy` 由装配方经 `with_lookups` 传入，字段查找与构造器
//! 签名走 `StructuredResugaringContext`。
//!
//! NOTE(port): C# `context.ConstructorLookup` 在 FieldLookup 上还会回落到同一
//! 适配器的构造器面；Rust 的 `constructor_lookup()` 只有单独传入的槽位，本趟以
//! `context.constructors` 为准，装配时把两个面分开传入。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::inlined_accessors::IInlinedAccessorPolicy;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::runtime_structure_queries::RuntimeStructureQueries;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_dump::type_name;
use crate::semantics::semantic_resolvers::{
    IConstructorSignatureLookup, IInstanceFieldLookup, ITrivialConstructorLookup,
};

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

fn owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    (**expression).clone()
}

fn arc_of(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(expression.clone())
}

fn walk_expr(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
}

fn block_items(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        _ => vec![statement.clone()],
    }
}

fn assign_statement(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

/// C# `Write` 记录：一次成员写。
#[derive(Clone)]
struct MemberWrite {
    field: FieldKey,
    value: SemanticExpression,
    ty: TypeConstraint,
    setter: bool,
    index: usize,
}

/// C# `StructuredTrivialConstructionPass : IStructuredResugaringPass`。
pub struct StructuredTrivialConstructionPass {
    trivial_constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    inlined_access: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
}

impl Default for StructuredTrivialConstructionPass {
    fn default() -> Self {
        Self {
            trivial_constructors: None,
            inlined_access: None,
        }
    }
}

impl StructuredTrivialConstructionPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// 装配槽位：平凡构造器面与内联访问器策略面（管道构造适配器时分开传入）。
    pub fn with_lookups(
        mut self,
        trivial_constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
        inlined_access: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
    ) -> Self {
        self.trivial_constructors = trivial_constructors;
        self.inlined_access = inlined_access;
        self
    }
}

impl IStructuredResugaringPass for StructuredTrivialConstructionPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let (Some(constructors), Some(signatures), Some(fields)) = (
            self.trivial_constructors
                .clone()
                .or_else(|| context.trivial_constructors.clone()),
            context.constructors.clone(),
            context.field_lookup.clone(),
        ) else {
            return body;
        };
        let rewriter = Rewriter {
            constructors,
            signatures,
            fields,
            access: self
                .inlined_access
                .clone()
                .or_else(|| context.accessor_policy.clone()),
            context: context.semantic.method.declaring_type.clone(),
        };
        Box::new(rewriter.block(&body, true))
    }
}

/// C# 内层 `Rewriter` 类（primary constructor 参数落为字段）。
struct Rewriter {
    constructors: Arc<dyn ITrivialConstructorLookup + Send + Sync>,
    signatures: Arc<dyn IConstructorSignatureLookup>,
    fields: Arc<dyn IInstanceFieldLookup>,
    access: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
    context: TypeKey,
}

impl Rewriter {
    /// C# `Block(block, interleave)`。
    fn block(&self, block: &StructuredStatement, interleave: bool) -> StructuredStatement {
        let StructuredStatement::Block { evidence, .. } = block else {
            return self.statement_level(block, interleave);
        };

        let mut statements: Vec<StructuredStatement> = block_items(block)
            .iter()
            .map(|statement| self.statement_level(statement, interleave))
            .collect();

        // 第一轮先收嵌套值类型存储位置，再收外层，使含 readonly 值类型字段的
        // 复合结构体也能完整收成构造调用（避免 CS1648）。
        let zeroed_locals = collect_zeroed_locals(&statements);
        self.collapse_locations(&mut statements, &zeroed_locals);

        let mut index = 0;
        while index < statements.len() {
            // 清零之后接一串字段写：没写到的字段是零。
            if let Some((local_expr, local_id, type_key, zero_evidence)) =
                zeroed_assign_at(&statements[index])
            {
                // 第一句提到 v 的语句（标签 / goto 按提到算）。
                let mut first = index + 1;
                while first < statements.len() && !mentions(&statements[first], local_id) {
                    first += 1;
                }

                let run = self.collect_run(&statements, first, local_id, true, interleave);
                let created = if run.is_empty() || is_projection(&run, &type_key) {
                    None
                } else {
                    self.construct(&type_key, &run, &zero_evidence)
                        .or_else(|| self.initializer(&type_key, &run, &zero_evidence))
                };
                if let Some(created) = created {
                    let assign = assign_statement(local_expr, Arc::new(created), &zero_evidence);
                    replace(&mut statements, &run, assign, &zero_evidence);
                    statements.remove(index);
                    continue;
                }
                index += 1;
                continue;
            }

            // 一串字段写把全部实例字段各写一次：之前的值整个被盖掉，不必先清零。
            if let Some((receiver_expr, receiver_id, owner, store_evidence)) =
                field_store_at(&statements[index])
            {
                let run = self.collect_run(&statements, index, receiver_id, false, interleave);
                let created = if run.is_empty()
                    || is_projection(&run, &owner)
                    || !self.covers(&owner, &run)
                {
                    None
                } else {
                    self.construct(&owner, &run, &store_evidence)
                        .or_else(|| self.initializer(&owner, &run, &store_evidence))
                };
                if let Some(created) = created {
                    let assign =
                        assign_statement(receiver_expr, Arc::new(created), &store_evidence);
                    replace(&mut statements, &run, assign, &store_evidence);
                }
                index += 1;
                continue;
            }

            index += 1;
        }

        let zeroed = collect_zeroed_locals(&statements);
        self.collapse_locations(&mut statements, &zeroed);
        self.upgrade_initializers_to_constructors(&mut statements);
        StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        }
    }

    /// C# `UpgradeInitializersToConstructors`。
    fn upgrade_initializers_to_constructors(&self, statements: &mut Vec<StructuredStatement>) {
        for index in 0..statements.len() {
            let StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } = &statements[index]
            else {
                continue;
            };
            let semantic = semantic.clone();
            let evidence = evidence.clone();
            let rewritten = SemanticExpressionMap::map_statement(&semantic, &|expr| {
                let SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    parameter_types,
                    members,
                    collection_items,
                } = &expr.kind
                else {
                    return expr;
                };
                let TypeConstraint::ManagedValue { ty: value_type, .. } = &expr.ty else {
                    return expr;
                };
                if members.is_empty()
                    || !collection_items.is_empty()
                    || members.len() != arguments.len()
                    || members.len() < 2
                {
                    return expr;
                }
                let Some(layout) = self.fields.value_type_instance_fields(value_type, None) else {
                    return expr;
                };
                if layout.len() < 2 {
                    return expr;
                }
                let TypeConstraint::Float {
                    width: float_width, ..
                } = layout[0].ty
                else {
                    return expr;
                };
                if !layout.iter().all(|field| {
                    matches!(&field.ty, TypeConstraint::Float { width, .. } if *width == float_width)
                }) {
                    return expr;
                }
                let _ = object_type;

                let mut run: Vec<MemberWrite> = Vec::with_capacity(members.len());
                let mut seen: HashSet<String> = HashSet::new();
                for i in 0..members.len() {
                    if !seen.insert(members[i].name.to_string()) || !is_pure(&arguments[i]) {
                        return expr;
                    }
                    let member_type = if !parameter_types.is_empty() && i < parameter_types.len() {
                        parameter_types[i].clone()
                    } else {
                        arguments[i].ty.clone()
                    };
                    run.push(MemberWrite {
                        field: members[i].clone(),
                        value: arguments[i].clone(),
                        ty: member_type,
                        setter: false,
                        index: i,
                    });
                }

                match self.construct(value_type, &run, &expr.evidence) {
                    Some(created) => Arc::new(created),
                    None => expr,
                }
            });
            if !StructuralEquality::equal_statement(&rewritten, &semantic) {
                statements[index] = StructuredStatement::Semantic {
                    statement: rewritten,
                    evidence,
                };
            }
        }
    }

    /// C# `CollapseLocations`。
    fn collapse_locations(
        &self,
        statements: &mut Vec<StructuredStatement>,
        zeroed_locals: &HashMap<i32, usize>,
    ) {
        // 块内单赋值纯位宽转换别名：使 arr[index].x/.y 与 arr[x24].z/.w 识别为同一位置。
        let index_aliases = collect_pure_index_aliases(statements);
        let mut index = 0;
        while index < statements.len() {
            if let Some((location, evidence)) = location_target_of(&statements[index])
                && !matches!(location.kind, SemanticExpressionKind::Local { .. })
                && let TypeConstraint::ManagedValue {
                    ty: placed_type, ..
                } = &location.ty
                && is_stable_location(&location)
            {
                let placed_type = placed_type.clone();
                let from_zeroed_local = root_local(&location).and_then(|root_id| {
                    zeroed_locals.get(&root_id).copied().and_then(|zero_idx| {
                        (zero_idx < index
                            && !has_jump_between(statements, zero_idx + 1, index)
                            && !self.has_location_modification_between(
                                statements,
                                zero_idx + 1,
                                index,
                                &location,
                                root_id,
                            ))
                        .then_some(())
                    })
                });

                let run = location_run(
                    statements,
                    index,
                    &location,
                    &placed_type,
                    from_zeroed_local.is_some(),
                    Some(&index_aliases),
                );
                let created = if run.is_empty()
                    || is_projection(&run, &placed_type)
                    || (from_zeroed_local.is_none() && !self.covers(&placed_type, &run))
                {
                    None
                } else {
                    self.construct(&placed_type, &run, &evidence)
                        .or_else(|| self.initializer(&placed_type, &run, &evidence))
                };
                if let Some(created) = created {
                    let assign = assign_statement(arc_of(&location), Arc::new(created), &evidence);
                    replace(statements, &run, assign, &evidence);
                }
            }
            index += 1;
        }
    }

    /// C# `HasLocationModificationBetween`。
    fn has_location_modification_between(
        &self,
        statements: &[StructuredStatement],
        start: usize,
        end: usize,
        location: &SemanticExpression,
        root_id: i32,
    ) -> bool {
        let location_path = try_field_path(location, root_id);
        for statement in &statements[start..end] {
            if !mentions(statement, root_id) {
                continue;
            }

            let Some(location_path) = &location_path else {
                return true;
            };

            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
                && let SemanticStatementKind::Assign { target, value } = &semantic.kind
            {
                if may_mutate_local(value, root_id) {
                    return true;
                }

                if root_local(target) != Some(root_id) {
                    if may_mutate_local(target, root_id) {
                        return true;
                    }
                    continue;
                }

                let target_path = try_field_path(target, root_id);
                if target_path.is_none_or(|path| !self.are_disjoint_paths(&path, location_path)) {
                    return true;
                }
                continue;
            }

            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
                && let SemanticStatementKind::Expression { value } = &semantic.kind
                && let SemanticExpressionKind::Call {
                    receiver: Some(call_receiver),
                    method: Some(method),
                    arguments,
                    ..
                } = &value.kind
                && arguments.len() == 1
                && property(&method.name).is_some()
            {
                let setter_val = &arguments[0];
                if may_mutate_local(setter_val, root_id) {
                    return true;
                }

                if root_local(call_receiver) == Some(root_id) {
                    let rec_path = try_field_path(call_receiver, root_id);
                    if rec_path.is_none_or(|path| !self.are_disjoint_paths(&path, location_path)) {
                        return true;
                    }
                    continue;
                }

                if !may_mutate_local(call_receiver, root_id) {
                    continue;
                }
            }

            return true;
        }

        false
    }

    /// C# `AreDisjointPaths`。
    fn are_disjoint_paths(&self, left: &[FieldKey], right: &[FieldKey]) -> bool {
        let limit = left.len().min(right.len());
        for k in 0..limit {
            if left[k].name != right[k].name {
                // 显式布局联合体（同偏移的不同字段）视为可能重叠。
                if let Some(layout) = self
                    .fields
                    .value_type_instance_fields(&left[k].declaring_type, None)
                {
                    let l_off = layout
                        .iter()
                        .find(|item| item.key.name == left[k].name)
                        .map(|item| item.offset);
                    let r_off = layout
                        .iter()
                        .find(|item| item.key.name == right[k].name)
                        .map(|item| item.offset);
                    if l_off.is_some() && l_off == r_off {
                        return false;
                    }
                }
                return true;
            }
        }
        false
    }

    /// C# `Run`。
    fn collect_run(
        &self,
        statements: &[StructuredStatement],
        start: usize,
        id: i32,
        setters: bool,
        interleave: bool,
    ) -> Vec<MemberWrite> {
        let mut run: Vec<MemberWrite> = Vec::new();
        for cursor in start..statements.len() {
            if let Some(write) = store(&statements[cursor], id, setters)
                && run.iter().all(|item| item.field.name != write.field.name)
            {
                run.push(MemberWrite {
                    index: cursor,
                    ..write
                });
                continue;
            }

            if !interleave
                || run.is_empty()
                || !independent(&statements[cursor], id)
                || !run
                    .iter()
                    .all(|item| self.movable(&item.value, &statements[cursor]))
            {
                break;
            }
        }
        run
    }

    /// C# `Movable`。
    fn movable(&self, value: &SemanticExpression, between: &StructuredStatement) -> bool {
        if !is_pure(value) {
            return false;
        }

        let written = written(between);
        !walk_expr(value)
            .iter()
            .any(|expression| name_of(expression).is_some_and(|name| written.contains(&name)))
            && (!reads_heap(value) || !self.writes_heap(between))
    }

    /// C# `WritesHeap`。
    fn writes_heap(&self, statement: &StructuredStatement) -> bool {
        if let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        {
            if matches!(semantic.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                return true;
            }
            if let SemanticStatementKind::Assign { target, .. } = &semantic.kind
                && !local_target(target)
            {
                return true;
            }
        }

        StructuredExpressionWalk::all(statement)
            .iter()
            .any(|expression| match &expression.kind {
                SemanticExpressionKind::Call {
                    inlined_accessor, ..
                } => *inlined_accessor != InlinedAccessorKind::Getter,
                SemanticExpressionKind::NewObject { .. } => !self.pure_construction(expression),
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() != "Default",
                SemanticExpressionKind::Await { .. } => true,
                _ => false,
            })
    }

    /// C# `PureConstruction`。
    fn pure_construction(&self, creation: &SemanticExpression) -> bool {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            ..
        } = &creation.kind
        else {
            return false;
        };
        if !matches!(creation.ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        if members.is_empty() {
            arguments.is_empty()
                || self
                    .constructors
                    .trivial_constructor_fields(object_type, arguments.len() as i32)
                    .is_some()
        } else {
            match self.fields.value_type_instance_fields(object_type, None) {
                Some(layout) => members
                    .iter()
                    .all(|member| layout.iter().any(|field| field.key.name == member.name)),
                None => false,
            }
        }
    }

    /// C# `Covers`。
    fn covers(&self, type_key: &TypeKey, run: &[MemberWrite]) -> bool {
        match self.fields.value_type_instance_fields(type_key, None) {
            Some(layout) => {
                layout.len() == run.len()
                    && layout
                        .iter()
                        .all(|field| run.iter().any(|item| item.field.name == field.key.name))
            }
            None => false,
        }
    }

    /// C# `Initializer`。
    fn initializer(
        &self,
        type_key: &TypeKey,
        run: &[MemberWrite],
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        if let Some(access) = &self.access
            && run.iter().any(|item| {
                !item.setter
                    && !access.can_access_field_directly(
                        &item.field,
                        &self.context,
                        Some(&TypeConstraint::ManagedValue {
                            ty: type_key.clone(),
                            evidence: evidence.clone(),
                        }),
                    )
            })
        {
            return None;
        }

        // 成员得真是这个类型的：字段在它的实例字段里、setter 声明在它身上。
        let layout = self.fields.value_type_instance_fields(type_key, None)?;
        if !run.iter().all(|item| {
            if item.setter {
                TypeKey::same_definition(&item.field.declaring_type, type_key)
            } else {
                layout.iter().any(|field| field.key.name == item.field.name)
            }
        }) {
            return None;
        }

        // setter 里可能不止赋值（换算、校验），零值的属性写不能省。
        let kept: Vec<MemberWrite> = run
            .iter()
            .filter(|item| item.setter || !is_zero(&item.value))
            .cloned()
            .collect();
        Some(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: type_key.clone(),
                arguments: Arc::from(
                    kept.iter()
                        .map(|item| item.value.clone())
                        .collect::<Vec<_>>(),
                ),
                parameter_types: Arc::from(
                    kept.iter().map(|item| item.ty.clone()).collect::<Vec<_>>(),
                ),
                members: Arc::from(
                    kept.iter()
                        .map(|item| item.field.clone())
                        .collect::<Vec<_>>(),
                ),
                collection_items: Arc::from(Vec::new()),
            },
            ty: TypeConstraint::ManagedValue {
                ty: type_key.clone(),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    /// C# `Construct`。
    fn construct(
        &self,
        type_key: &TypeKey,
        run: &[MemberWrite],
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let layout = self.fields.value_type_instance_fields(type_key, None)?;

        // 写的字段正好是某个构造的形参（不用补零）就用它；要补零的，每个字段都有形参的构造优先。
        // 没有全元数的平凡构造才退到最少的那个。写 0 的字段可以不是构造的形参（排在最后）。
        let non_zero = run.iter().filter(|item| !is_zero(&item.value)).count() as i32;
        let mut arities: Vec<i32> = Vec::new();
        if layout.len() >= run.len() {
            arities.extend(run.len() as i32..=layout.len() as i32);
        }
        arities.sort_by_key(|arity| {
            let rank = if *arity == run.len() as i32 {
                0
            } else if *arity == layout.len() as i32 {
                1
            } else {
                2
            };
            (rank, *arity)
        });
        let second_start = non_zero.max(1);
        arities.extend(second_start..run.len() as i32);

        for arity in arities {
            let Some(assigned) = self
                .constructors
                .trivial_constructor_fields(type_key, arity)
            else {
                continue;
            };
            let Some(parameters) = self.signatures.constructor_parameter_types(type_key, arity)
            else {
                continue;
            };
            if parameters.len() as i32 != arity {
                continue;
            }
            if !run.iter().all(|item| {
                assigned.iter().any(|field| field.name == item.field.name)
                    || arity < run.len() as i32 && is_zero(&item.value)
            }) {
                continue;
            }

            let mut arguments: Vec<SemanticExpression> = Vec::with_capacity(arity as usize);
            let mut closed: Vec<TypeConstraint> = Vec::with_capacity(arity as usize);
            let mut valid = true;
            for position in 0..arity as usize {
                let name = &assigned[position].name;
                let Some(declared) = layout.iter().find(|field| field.key.name == *name) else {
                    valid = false;
                    break;
                };
                if type_name(&declared.ty) != type_name(&parameters[position])
                    && !instance_of_parameter(&declared.ty, &parameters[position])
                {
                    valid = false;
                    break;
                }

                closed.push(declared.ty.clone());

                if let Some(written) = run.iter().find(|item| item.field.name == *name) {
                    arguments.push(written.value.clone());
                } else if let Some(empty) = zero(&parameters[position], evidence) {
                    arguments.push(empty);
                } else {
                    valid = false;
                    break;
                }
            }

            if !valid {
                continue;
            }

            // 构造调用按形参顺序求值：字段写的先后对不上时，只有都没有副作用的值才能挪。
            let order: Vec<usize> = run
                .iter()
                .filter_map(|item| {
                    assigned
                        .iter()
                        .position(|field| field.name == item.field.name)
                })
                .collect();
            if !order.windows(2).all(|pair| pair[0] <= pair[1])
                && !run.iter().all(|item| is_pure(&item.value))
            {
                continue;
            }

            return Some(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: type_key.clone(),
                    arguments: Arc::from(arguments),
                    parameter_types: Arc::from(closed),
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: TypeConstraint::ManagedValue {
                    ty: type_key.clone(),
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            });
        }

        None
    }

    /// C# `Statement`。
    fn statement_level(
        &self,
        statement: &StructuredStatement,
        interleave: bool,
    ) -> StructuredStatement {
        // C# 第一臂：语义语句里出现带结构化体的 lambda 时，用表达式映射把每个
        // lambda 的结构化体递归重写（`Block(lambdaBody, interleave: true)`）。
        if let StructuredStatement::Semantic {
            statement: semantic,
            evidence,
        } = statement
            && SemanticExpressionWalk::all_statement(semantic)
                .iter()
                .any(|expression| {
                    matches!(
                        &expression.kind,
                        SemanticExpressionKind::Lambda {
                            structured_body: Some(_),
                            ..
                        }
                    )
                })
        {
            let rewritten = SemanticExpressionMap::map_statement(
                semantic,
                &|expression: Arc<SemanticExpression>| {
                    let SemanticExpressionKind::Lambda {
                        structured_body: Some(lambda_body),
                        ..
                    } = &expression.kind
                    else {
                        return expression;
                    };
                    let updated = self.block(lambda_body.as_ref(), true);
                    let mut updated_expr = owned(&expression);
                    if let SemanticExpressionKind::Lambda {
                        structured_body: slot,
                        ..
                    } = &mut updated_expr.kind
                    {
                        *slot = Some(Box::new(updated));
                    }
                    Arc::new(updated_expr)
                },
            );
            return StructuredStatement::Semantic {
                statement: rewritten,
                evidence: evidence.clone(),
            };
        }
        match statement {
            StructuredStatement::Block { .. } => self.block(statement, interleave),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.block(then, interleave)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise, interleave))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body, interleave)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body, interleave)),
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
                body: Box::new(self.block(body, interleave)),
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
                body: Box::new(self.block(body, interleave)),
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
                body: Box::new(self.block(body, false)),
                evidence: evidence.clone(),
                is_lock: *is_lock,
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let new_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(self.block(body, interleave)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => self.statement_level(other, interleave),
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(new_cases),
                    default: Box::new(self.block(default, interleave)),
                    evidence: evidence.clone(),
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
            } => StructuredStatement::Try {
                body: Box::new(self.block(body, false)),
                handler: Box::new(self.block(handler, interleave)),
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
}

/// `v = default(...)`（v 为值类型局部）语句的提取：(局部表达式, 编号, 类型键, 语句证据)。
fn zeroed_assign_at(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, i32, TypeKey, EvidenceSet)> {
    let StructuredStatement::Semantic {
        statement: semantic,
        evidence,
    } = statement
    else {
        return None;
    };
    let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
        return None;
    };
    let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind else {
        return None;
    };
    if name.as_ref() != "Default" {
        return None;
    }
    let TypeConstraint::ManagedValue { ty: type_key, .. } = &target.ty else {
        return None;
    };
    match &target.kind {
        SemanticExpressionKind::Local { id, .. } => {
            Some((target.clone(), *id, type_key.clone(), evidence.clone()))
        }
        _ => None,
    }
}

/// `v.f = …` 字段写（接收者为值类型局部）的提取：
/// (接收者表达式, 编号, 归属类型键, 语句证据)。
fn field_store_at(
    statement: &StructuredStatement,
) -> Option<(Arc<SemanticExpression>, i32, TypeKey, EvidenceSet)> {
    let StructuredStatement::Semantic {
        statement: semantic,
        evidence,
    } = statement
    else {
        return None;
    };
    let SemanticStatementKind::Assign { target, .. } = &semantic.kind else {
        return None;
    };
    let SemanticExpressionKind::Field {
        is_static: false,
        receiver: Some(receiver),
        ..
    } = &target.kind
    else {
        return None;
    };
    let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
        return None;
    };
    let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
        return None;
    };
    Some((receiver.clone(), *id, owner.clone(), evidence.clone()))
}

/// C# `CollectZeroedLocals`。
fn collect_zeroed_locals(statements: &[StructuredStatement]) -> HashMap<i32, usize> {
    let mut zeroed: HashMap<i32, usize> = HashMap::new();
    for (i, statement) in statements.iter().enumerate() {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        else {
            continue;
        };
        let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
            continue;
        };
        if !matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
            continue;
        }
        if matches!(
            &value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"
        ) && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            zeroed.insert(*id, i);
        }
    }
    zeroed
}

/// C# `CollectPureIndexAliases`。
fn collect_pure_index_aliases(
    statements: &[StructuredStatement],
) -> HashMap<i32, SemanticExpression> {
    let mut write_counts: HashMap<i32, i32> = HashMap::new();
    let mut candidate_defs: HashMap<i32, SemanticExpression> = HashMap::new();
    for statement in statements {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        else {
            continue;
        };
        let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
            continue;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            continue;
        };
        *write_counts.entry(*id).or_insert(0) += 1;
        let unwrapped = unwrap_widening(value);
        if matches!(
            unwrapped.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            candidate_defs.insert(*id, unwrapped);
        }
    }

    let mut aliases: HashMap<i32, SemanticExpression> = HashMap::new();
    for (id, target) in candidate_defs {
        if write_counts.get(&id).copied().unwrap_or(0) != 1 {
            continue;
        }
        if let SemanticExpressionKind::Local { id: src_id, .. } = &target.kind
            && write_counts.get(src_id).copied().unwrap_or(0) > 0
        {
            continue;
        }
        aliases.insert(id, target);
    }
    aliases
}

/// C# `UnwrapWidening`。
fn unwrap_widening(expression: &SemanticExpression) -> SemanticExpression {
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && matches!(
            operator.as_ref(),
            "sign_extend" | "zero_extend" | "int_convert" | "uint_convert" | "copy"
        )
    {
        return unwrap_widening(operand);
    }
    expression.clone()
}

/// C# `SameLocation`。
fn same_location(
    left: &SemanticExpression,
    right: &SemanticExpression,
    index_aliases: Option<&HashMap<i32, SemanticExpression>>,
) -> bool {
    if StructuralEquality::equal_expression(left, right) {
        return true;
    }

    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::ArrayElement {
                array: aa,
                index: ia,
                second: sa,
                ..
            },
            SemanticExpressionKind::ArrayElement {
                array: ab,
                index: ib,
                second: sb,
                ..
            },
        ) => {
            same_location(aa, ab, index_aliases)
                && same_index(ia, ib, index_aliases)
                && match (sa, sb) {
                    (None, None) => true,
                    (Some(sa), Some(sb)) => same_index(sa, sb, index_aliases),
                    _ => false,
                }
        }
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => {
            sa == sb
                && ka.name == kb.name
                && TypeKey::same_definition(&ka.declaring_type, &kb.declaring_type)
                && match (ra, rb) {
                    (None, None) => true,
                    (Some(ra), Some(rb)) => same_location(ra, rb, index_aliases),
                    _ => false,
                }
        }
        _ => false,
    }
}

/// C# `SameIndex`（SameLocation 的内层静态）。
fn same_index(
    left: &SemanticExpression,
    right: &SemanticExpression,
    index_aliases: Option<&HashMap<i32, SemanticExpression>>,
) -> bool {
    StructuralEquality::equal_expression(
        &canonical_index(left, index_aliases),
        &canonical_index(right, index_aliases),
    )
}

/// C# `CanonicalIndex`（SameLocation 的内层静态）。
fn canonical_index(
    expression: &SemanticExpression,
    index_aliases: Option<&HashMap<i32, SemanticExpression>>,
) -> SemanticExpression {
    let current = unwrap_widening(expression);
    if let Some(aliases) = index_aliases
        && let SemanticExpressionKind::Local { id, .. } = &current.kind
        && let Some(resolved) = aliases.get(id)
    {
        return unwrap_widening(resolved);
    }
    current
}

/// C# `LocationTargetOf`：返回 (存储位置, 语句证据)。
fn location_target_of(
    statement: &StructuredStatement,
) -> Option<(SemanticExpression, EvidenceSet)> {
    let StructuredStatement::Semantic {
        statement: semantic,
        evidence,
    } = statement
    else {
        return None;
    };
    match &semantic.kind {
        SemanticStatementKind::Assign { target, .. } => match &target.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => Some((owned(receiver), evidence.clone())),
            _ => None,
        },
        SemanticStatementKind::Expression { value } => match &value.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                method: Some(method),
                arguments,
                ..
            } if arguments.len() == 1 && property(&method.name).is_some() => {
                Some((owned(receiver), evidence.clone()))
            }
            _ => None,
        },
        _ => None,
    }
}

/// C# `RootLocal`。
fn root_local(expression: &SemanticExpression) -> Option<i32> {
    let mut current = expression.clone();
    loop {
        let inner = match &current.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => receiver.clone(),
            _ => break,
        };
        current = owned(&inner);
    }
    match &current.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// C# `HasJumpBetween`。
fn has_jump_between(statements: &[StructuredStatement], start: usize, end: usize) -> bool {
    (start..end).any(|i| contains_jump(&statements[i]))
}

/// C# `TryFieldPath`：根局部往上的字段键链（根在前）；根不是该局部返回 None。
fn try_field_path(expression: &SemanticExpression, root_id: i32) -> Option<Vec<FieldKey>> {
    let mut reversed: Vec<FieldKey> = Vec::new();
    let mut current = expression.clone();
    loop {
        let (key, inner) = match &current.kind {
            SemanticExpressionKind::Field {
                key,
                is_static: false,
                receiver: Some(receiver),
                ..
            } => (key.clone(), receiver.clone()),
            _ => break,
        };
        reversed.push(key);
        current = owned(&inner);
    }
    match &current.kind {
        SemanticExpressionKind::Local { id, .. } if *id == root_id => {
            reversed.reverse();
            Some(reversed)
        }
        _ => None,
    }
}

/// C# `MayMutateLocal`。
fn may_mutate_local(expression: &SemanticExpression, root_id: i32) -> bool {
    for node in walk_expr(expression) {
        match &node.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "&" | "ref" | "out") && reads(operand, root_id) =>
            {
                return true;
            }
            SemanticExpressionKind::Call {
                receiver,
                inlined_accessor,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(rec) = receiver
                    && *inlined_accessor != InlinedAccessorKind::Getter
                    && root_local(rec) == Some(root_id)
                {
                    return true;
                }
                for idx in 0..arguments.len() {
                    if reads(&arguments[idx], root_id)
                        && (parameter_types.is_empty()
                            || idx >= parameter_types.len()
                            || matches!(
                                &parameter_types[idx],
                                TypeConstraint::ManagedByRef {
                                    direction,
                                    ..
                                } if *direction != khymics_core::ir::ByRefDirection::In
                            )
                            || matches!(parameter_types[idx], TypeConstraint::Unknown { .. }))
                    {
                        return true;
                    }
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() != "Default" && arguments.iter().any(|arg| reads(arg, root_id)) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// C# `IsStableLocation`。
fn is_stable_location(location: &SemanticExpression) -> bool {
    match &location.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field {
            is_static: true, ..
        } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_stable_location(receiver),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            is_stable_location(array)
                && is_pure(index)
                && second.as_ref().is_none_or(|second| is_pure(second))
        }
        _ => false,
    }
}

/// C# `LocationRun`。
fn location_run(
    statements: &[StructuredStatement],
    start: usize,
    location: &SemanticExpression,
    type_key: &TypeKey,
    allow_setters: bool,
    index_aliases: Option<&HashMap<i32, SemanticExpression>>,
) -> Vec<MemberWrite> {
    let mut run: Vec<MemberWrite> = Vec::new();
    for cursor in start..statements.len() {
        let mut item: Option<MemberWrite> = None;
        if let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = &statements[cursor]
            && let SemanticStatementKind::Assign { target, value } = &semantic.kind
            && let SemanticExpressionKind::Field {
                key,
                is_static: false,
                receiver: Some(receiver),
                ..
            } = &target.kind
            && same_location(receiver, location, index_aliases)
        {
            item = Some(MemberWrite {
                field: key.clone(),
                value: owned(value),
                ty: target.ty.clone(),
                setter: false,
                index: cursor,
            });
        } else if allow_setters
            && let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = &statements[cursor]
            && let SemanticStatementKind::Expression { value } = &semantic.kind
            && let SemanticExpressionKind::Call {
                receiver: Some(call_receiver),
                method: Some(method),
                arguments,
                parameter_types,
                ..
            } = &value.kind
            && arguments.len() == 1
            && same_location(call_receiver, location, index_aliases)
            && let Some(property_name) = property(&method.name)
        {
            let setter_val = &arguments[0];
            item = Some(MemberWrite {
                field: FieldKey::new(method.declaring_type.clone(), Arc::from(property_name)),
                value: setter_val.clone(),
                ty: if parameter_types.len() == 1 {
                    parameter_types[0].clone()
                } else {
                    setter_val.ty.clone()
                },
                setter: true,
                index: cursor,
            });
        }

        let Some(write) = item else {
            break;
        };
        if run.iter().any(|existing| existing.field.name == write.field.name)
            || !is_pure(&write.value)
            || reads_whole(&write.value, location)
            || walk_expr(&write.value).iter().any(|node| {
                matches!(
                    &node.kind,
                    SemanticExpressionKind::Field { receiver: Some(receiver), key, .. }
                        if matches!(&receiver.ty, TypeConstraint::ManagedValue { ty: owner, .. } if TypeKey::same_definition(owner, type_key))
                            && run.iter().any(|existing| existing.field.name == key.name)
                )
            })
        {
            break;
        }

        run.push(write);
    }
    run
}

/// C# `ReadsWhole`：值里出现 location 本身、又不只是作为字段读的接收者：整颗读了它。
fn reads_whole(value: &SemanticExpression, location: &SemanticExpression) -> bool {
    let nodes = walk_expr(value);
    let whole = nodes
        .iter()
        .filter(|node| StructuralEquality::equal_expression(node, location))
        .count();
    let as_receiver = nodes
        .iter()
        .filter(|node| {
            matches!(
                &node.kind,
                SemanticExpressionKind::Field { receiver: Some(receiver), .. }
                    if StructuralEquality::equal_expression(receiver, location)
            )
        })
        .count();
    whole > as_receiver
}

/// C# `Replace`：构造写在最后一个成员写的位置，其余成员写删掉。
fn replace(
    statements: &mut Vec<StructuredStatement>,
    run: &[MemberWrite],
    assign: SemanticStatement,
    evidence: &EvidenceSet,
) {
    let Some(last) = run.last() else {
        return;
    };
    statements[last.index] = StructuredStatement::Semantic {
        statement: assign,
        evidence: evidence.clone(),
    };
    let mut rest: Vec<usize> = run[..run.len() - 1].iter().map(|item| item.index).collect();
    rest.sort_unstable_by(|a, b| b.cmp(a));
    for index in rest {
        statements.remove(index);
    }
}

/// C# `Independent`。
fn independent(statement: &StructuredStatement, id: i32) -> bool {
    matches!(
        statement,
        StructuredStatement::Semantic { statement: semantic, .. }
            if matches!(
                semantic.kind,
                SemanticStatementKind::Assign { .. } | SemanticStatementKind::Expression { .. }
            )
    ) && !mentions(statement, id)
}

/// C# `Name`：局部 / 形参的名字，别的表达式为 null。
fn name_of(expression: &SemanticExpression) -> Option<String> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(format!("L{id}")),
        SemanticExpressionKind::Parameter { index, .. } => Some(format!("P{index}")),
        _ => None,
    }
}

/// C# `Written`：一句里可能被写的局部 / 形参。
fn written(statement: &StructuredStatement) -> HashSet<String> {
    let mut written: HashSet<String> = HashSet::new();
    if let StructuredStatement::Semantic {
        statement: semantic,
        ..
    } = statement
        && let SemanticStatementKind::Assign { target, .. } = &semantic.kind
    {
        let mut target = target.clone();
        loop {
            let inner = match &target.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => receiver.clone(),
                _ => break,
            };
            target = inner;
        }
        if let Some(root) = name_of(&target) {
            written.insert(root);
        }
    }

    for expression in StructuredExpressionWalk::all(statement) {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "&" | "ref" | "out") =>
            {
                if let Some(taken) = name_of(operand) {
                    written.insert(taken);
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                inlined_accessor,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(self_receiver) = receiver
                    && *inlined_accessor != InlinedAccessorKind::Getter
                    && let Some(receiver_name) = name_of(self_receiver)
                {
                    written.insert(receiver_name);
                }
                for index in 0..arguments.len() {
                    if let Some(passed) = name_of(&arguments[index])
                        && (parameter_types.is_empty()
                            || index >= parameter_types.len()
                            || matches!(
                                &parameter_types[index],
                                TypeConstraint::ManagedByRef {
                                    direction,
                                    ..
                                } if *direction != khymics_core::ir::ByRefDirection::In
                            )
                            || matches!(parameter_types[index], TypeConstraint::Unknown { .. }))
                    {
                        written.insert(passed);
                    }
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    if let Some(passed) = name_of(argument) {
                        written.insert(passed);
                    }
                }
            }
            _ => {}
        }
    }

    written
}

/// C# `ReadsHeap`（本趟语义：值读堆或可能抛）。
fn reads_heap(value: &SemanticExpression) -> bool {
    walk_expr(value)
        .iter()
        .any(|expression| match &expression.kind {
            SemanticExpressionKind::Unary { operator, .. } => {
                operator.as_ref() == "cast"
                    && !matches!(
                        expression.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. }
                            | TypeConstraint::Enum { .. }
                    )
            }
            SemanticExpressionKind::Binary { operator, .. } => {
                matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv")
                    && !matches!(expression.ty, TypeConstraint::Float { .. })
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(
                receiver.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) =>
            {
                !matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
            }
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. } => {
                true
            }
            _ => false,
        })
}

/// C# `LocalTarget`。
fn local_target(target: &SemanticExpression) -> bool {
    match &target.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } => matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) && local_target(receiver),
        _ => false,
    }
}

/// C# `Store`。
fn store(statement: &StructuredStatement, id: i32, setters: bool) -> Option<MemberWrite> {
    let StructuredStatement::Semantic {
        statement: semantic,
        ..
    } = statement
    else {
        return None;
    };
    match &semantic.kind {
        SemanticStatementKind::Assign { target, value } => {
            // v.f = x
            if let SemanticExpressionKind::Field {
                key,
                is_static: false,
                receiver: Some(receiver),
                ..
            } = &target.kind
                && let SemanticExpressionKind::Local { id: rid, .. } = &receiver.kind
                && *rid == id
                && !reads(value, id)
            {
                return Some(MemberWrite {
                    field: key.clone(),
                    value: owned(value),
                    ty: target.ty.clone(),
                    setter: false,
                    index: 0,
                });
            }
            // 经内联 getter 的后端字段写
            if let SemanticExpressionKind::Call {
                inlined_accessor,
                inlined_field: Some(backing_field),
                receiver: Some(receiver),
                ..
            } = &target.kind
                && *inlined_accessor == InlinedAccessorKind::Getter
                && let SemanticExpressionKind::Local { id: rid, .. } = &receiver.kind
                && *rid == id
                && !reads(value, id)
            {
                return Some(MemberWrite {
                    field: backing_field.clone(),
                    value: owned(value),
                    ty: target.ty.clone(),
                    setter: false,
                    index: 0,
                });
            }
            None
        }
        SemanticStatementKind::Expression { value } => {
            if !setters {
                return None;
            }
            let SemanticExpressionKind::Call {
                receiver: Some(receiver),
                method: Some(method),
                arguments,
                parameter_types,
                ..
            } = &value.kind
            else {
                return None;
            };
            let SemanticExpressionKind::Local { id: rid, .. } = &receiver.kind else {
                return None;
            };
            if *rid != id || arguments.len() != 1 {
                return None;
            }
            let property_name = property(&method.name)?;
            let setter_val = &arguments[0];
            if reads(setter_val, id) {
                return None;
            }
            Some(MemberWrite {
                field: FieldKey::new(method.declaring_type.clone(), Arc::from(property_name)),
                value: setter_val.clone(),
                ty: if parameter_types.len() == 1 {
                    parameter_types[0].clone()
                } else {
                    setter_val.ty.clone()
                },
                setter: true,
                index: 0,
            })
        }
        _ => None,
    }
}

/// C# `Property`：属性 setter 的方法名 `set_P` 里的 P（显式接口实现不算）。
fn property(name: &str) -> Option<String> {
    // name 是 Arc<str>（方法名的 UTF-16 长度口径与 Rust 字节长在 ASCII 前缀上等价）。
    if name.len() > 4 && name.starts_with("set_") && !name.contains('.') {
        Some(name[4..].to_string())
    } else {
        None
    }
}

/// C# `IsProjection`。
fn is_projection(run: &[MemberWrite], type_key: &TypeKey) -> bool {
    run.iter().all(|item| {
        !item.setter
            && matches!(
                &item.value.kind,
                SemanticExpressionKind::Field { key: source, .. }
                    if source.name == item.field.name && &source.declaring_type == type_key
            )
    })
}

/// C# `IsZero`。
fn is_zero(value: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
        && matches!(
            operator.as_ref(),
            "cast" | "zero_extend" | "sign_extend" | "truncate" | "int_convert" | "uint_convert"
        )
    {
        return is_zero(operand);
    }
    if matches!(
        &value.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"
    ) {
        return true;
    }
    let SemanticExpressionKind::Constant {
        value: constant, ..
    } = &value.kind
    else {
        return false;
    };
    match constant {
        ConstValue::Null | ConstValue::Bool(false) => true,
        ConstValue::F32(single) => *single == 0.0 && !single.is_sign_negative(),
        ConstValue::F64(wide) => *wide == 0.0 && !wide.is_sign_negative(),
        ConstValue::Str(_) => false,
        _ => SemanticConstants::try_int64(value).is_some_and(|bits| bits == 0),
    }
}

/// C# `InstanceOfParameter`。
fn instance_of_parameter(field: &TypeConstraint, parameter: &TypeConstraint) -> bool {
    match (field, parameter) {
        (
            TypeConstraint::ManagedReference {
                ty: Some(closed), ..
            },
            TypeConstraint::ManagedReference { ty: Some(open), .. },
        ) => instance_of(closed, open, 0),
        (
            TypeConstraint::ManagedValue { ty: closed, .. },
            TypeConstraint::ManagedValue { ty: open, .. },
        ) => instance_of(closed, open, 0),
        (_, TypeConstraint::ManagedReference { ty: Some(bare), .. }) => {
            RuntimeStructureQueries::is_unbound_type_parameter(bare)
                && !matches!(field, TypeConstraint::Unknown { .. })
        }
        (_, TypeConstraint::ManagedValue { ty: bare, .. }) => {
            RuntimeStructureQueries::is_unbound_type_parameter(bare)
                && !matches!(field, TypeConstraint::Unknown { .. })
        }
        _ => false,
    }
}

/// C# `InstanceOf`。
fn instance_of(closed: &TypeKey, open: &TypeKey, depth: i32) -> bool {
    depth < 8
        && (RuntimeStructureQueries::is_unbound_type_parameter(open)
            || (TypeKey::same_definition(closed, open)
                && closed.generic_arguments.len() == open.generic_arguments.len()
                && closed
                    .generic_arguments
                    .iter()
                    .zip(open.generic_arguments.iter())
                    .all(|(first, second)| instance_of(first, second, depth + 1))))
}

/// C# `Zero`。
fn zero(ty: &TypeConstraint, evidence: &EvidenceSet) -> Option<SemanticExpression> {
    let value = match ty {
        TypeConstraint::Integer { width: 1, .. } => ConstValue::Bool(false),
        TypeConstraint::Integer { width: 64, .. } => ConstValue::I64(0),
        TypeConstraint::Integer { .. } => ConstValue::I32(0),
        TypeConstraint::Float { width: 32, .. } => ConstValue::F32(0.0),
        TypeConstraint::Float { .. } => ConstValue::F64(0.0),
        _ => return None,
    };
    Some(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value,
            written_to_register: false,
        },
        ty: ty.clone(),
        evidence: evidence.clone(),
    })
}

/// C# `IsPure`（本趟私有版）。
fn is_pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field { receiver, .. } => {
            receiver.as_ref().is_none_or(|receiver| is_pure(receiver))
        }
        SemanticExpressionKind::Unary { operand, .. } => is_pure(operand),
        SemanticExpressionKind::Binary { left, right, .. } => is_pure(left) && is_pure(right),
        SemanticExpressionKind::Call { arguments, .. } => {
            KnownPureCalls::is_pure(expression) && arguments.iter().all(is_pure)
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            KnownPureCalls::is_pure(expression) && arguments.iter().all(is_pure)
        }
        _ => false,
    }
}

/// C# `Mentions`。
fn mentions(statement: &StructuredStatement, id: i32) -> bool {
    StructuredExpressionWalk::all(statement).iter().any(|expression| {
        matches!(&expression.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
    }) || contains_jump(statement)
}

/// C# `Reads`。
fn reads(expression: &SemanticExpression, id: i32) -> bool {
    walk_expr(expression).iter().any(|node| {
        matches!(&node.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
    })
}

/// C# `ContainsJump`。
fn contains_jump(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Label { .. } | StructuredStatement::Goto { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(contains_jump),
        StructuredStatement::If {
            then, otherwise, ..
        } => contains_jump(then) || otherwise.as_ref().is_some_and(|other| contains_jump(other)),
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => contains_jump(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => contains_jump(body),
                other => contains_jump(other),
            }) || contains_jump(default)
        }
        StructuredStatement::Try { body, handler, .. } => {
            contains_jump(body) || contains_jump(handler)
        }
        _ => false,
    }
}

// 保证 arc_of 在同文件其他助手里不致成为死代码面（与兄弟文件的 walk 助手同径）。
#[allow(dead_code)]
fn _arc_marker(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    arc_of(expression)
}
