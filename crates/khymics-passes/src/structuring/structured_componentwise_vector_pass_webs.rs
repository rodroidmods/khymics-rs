//! Port of `Khymics.Decompiler/Structuring/StructuredComponentwiseVectorPass.Webs.cs`
//! (1101 lines)——`StructuredComponentwiseVectorPass` 的 partial Webs 半边，三块成员
//! 都声明在本文件：`SplitVectorTemporary`（SLP 只把向量前两条 lane 并成一次运算时
//! 把 `t.x` 按运算展开）、`WebRegrouping`（分量局部有几处定义时也拼回一颗向量）、
//! `ComponentMath`（分量拼回整颗值之后平方和 / 归一化折叠）。主文件
//! `structured_componentwise_vector_pass` 调用之；`SplitVectorTemporary::project`
//! 亦由主文件 `IsComponent` / `Lifter::component_of_operator` 调用（`pub(crate)`）。
//!
//! NOTE(port): C# `Dictionary<Block, …>(ReferenceEqualityComparer.Instance)` 的块身份
//! 在 Rust 以块的节点地址（`stmt as *const StructuredStatement as usize`）+ 块副本承担
//! （与 `if_join_resugar_pass_holes` 同口径）；`Replace` 的块递归只按 C# 原式下 Body/Handler
//! 两臂（Try 的 catches/finally 不下钻，与 C# 一致）。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap as CoreExprMap, SemanticExpressionRewrite,
    SemanticExpressionWalk as CoreWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use crate::semantics::float_clamp_folding::FloatClampFolding;
use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::operator_declarations::IMethodDeclarationLookup;
use crate::semantics::semantic_substitution::SemanticSubstitution;
use crate::semantics::vector3_dot_folding::Vector3DotFolding;
use crate::semantics::vector3_magnitude_folding::Vector3MagnitudeFolding;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_componentwise_vector_pass::{
    Census, Lifter, StructuredComponentwiseVectorPass,
};
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;

/// owned 值（`&Arc<SemanticExpression>` → `SemanticExpression`）。
fn owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    (**expression).clone()
}

fn field_expr(
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        },
        ty,
        evidence,
    ))
}

fn binary_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence,
    ))
}

/// C# `new SemanticExpression.Call(method, displayName, receiver, arguments, dispatch, type, evidence, parameterTypes?)`。
fn call_expr(
    method: MethodKey,
    display_name: &str,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
    parameter_types: Vec<TypeConstraint>,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Call {
            method: Some(method),
            display_name: Arc::from(display_name),
            receiver,
            arguments: Arc::from(arguments),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(parameter_types),
            structure_return: None,
            inlined_accessor: InlinedAccessorKind::None,
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven: false,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        ty,
        evidence,
    ))
}

fn new_object_expr(
    object_type: TypeKey,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::NewObject {
            object_type,
            arguments: Arc::from(arguments),
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
            members: Arc::from(Vec::<FieldKey>::new()),
            collection_items: Arc::from(Vec::new()),
        },
        ty,
        evidence,
    ))
}

fn semantic_stmt(statement: SemanticStatement, evidence: EvidenceSet) -> StructuredStatement {
    StructuredStatement::Semantic {
        statement,
        evidence,
    }
}

fn assign_semantic(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        Some(*id)
    } else {
        None
    }
}

fn is_local_id(expression: &SemanticExpression, id: i32) -> bool {
    local_id_of(expression) == Some(id)
}

fn float_width(ty: &TypeConstraint) -> Option<i32> {
    if let TypeConstraint::Float { width, .. } = ty {
        Some(*width)
    } else {
        None
    }
}

fn block_statements(statement: &StructuredStatement) -> Option<&[StructuredStatement]> {
    if let StructuredStatement::Block { statements, .. } = statement {
        Some(statements)
    } else {
        None
    }
}

fn stmt_addr(statement: &StructuredStatement) -> usize {
    statement as *const StructuredStatement as usize
}

fn block_with(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match block {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => block.clone(),
    }
}

fn same_root(node: &SemanticExpression, root: &SemanticExpression) -> bool {
    match (&node.kind, &root.kind) {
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

/// C# `private sealed class SplitVectorTemporary(Lifter lifter, StructuredStatement.Block body, Census census)`。
pub(crate) struct SplitVectorTemporary<'a> {
    lifter: &'a Lifter<'a>,
    body: &'a StructuredStatement,
    census: &'a Census,
    mentions: IndexMap<i32, i32>,
}

impl<'a> SplitVectorTemporary<'a> {
    pub(crate) fn new(
        lifter: &'a Lifter<'a>,
        body: &'a StructuredStatement,
        census: &'a Census,
    ) -> Self {
        Self {
            lifter,
            body,
            census,
            mentions: StructuredExpressionWalk::count_locals(body),
        }
    }

    pub(crate) fn rewrite(&self) -> Option<StructuredStatement> {
        self.in_block(self.body)
    }

    fn in_block(&self, block: &StructuredStatement) -> Option<StructuredStatement> {
        let statements = block_statements(block)?;
        for index in 0..statements.len() {
            if index + 1 < statements.len()
                && let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target,
                                    value: computed,
                                },
                            ..
                        },
                    ..
                } = &statements[index]
                && matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(computed.kind, SemanticExpressionKind::Call { .. })
                && self
                    .census
                    .writes
                    .get(&local_id_of(target).unwrap())
                    .copied()
                    .unwrap_or(0)
                    == 1
                && Self::is_vector_operator(computed)
                && let StructuredStatement::Semantic {
                    statement: next,
                    evidence: next_evidence,
                } = &statements[index + 1]
                && let Some(rewritten) = self.expanded(next, target, computed)
            {
                let mut output: Vec<StructuredStatement> = Vec::new();
                output.extend(statements[..index].iter().cloned());
                output.push(semantic_stmt(rewritten, next_evidence.clone()));
                output.extend(statements[(index + 2)..].iter().cloned());
                return Some(StructuredStatementFactory::block(output));
            }
            if let Some(nested) = self.nested(&statements[index]) {
                let mut list = statements.to_vec();
                list[index] = nested;
                return Some(block_with(block, list));
            }
        }
        None
    }

    fn nested(&self, statement: &StructuredStatement) -> Option<StructuredStatement> {
        match statement {
            StructuredStatement::Block { .. } => self.in_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                if let Some(then_done) = self.in_block(then) {
                    return Some(StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(then_done),
                        otherwise: otherwise.clone(),
                        evidence: evidence.clone(),
                    });
                }
                if let Some(otherwise_block) = otherwise
                    && let Some(done) = self.in_block(otherwise_block)
                {
                    return Some(StructuredStatement::If {
                        condition: condition.clone(),
                        then: then.clone(),
                        otherwise: Some(Box::new(done)),
                        evidence: evidence.clone(),
                    });
                }
                None
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => self
                .in_block(body)
                .map(|done| StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(done),
                    evidence: evidence.clone(),
                }),
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => self
                .in_block(body)
                .map(|done| StructuredStatement::DoWhile {
                    body: Box::new(done),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
                }),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => self
                .in_block(body)
                .map(|done| StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(done),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }),
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => self
                .in_block(body)
                .map(|done| StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(done),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }),
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => self
                .in_block(body)
                .map(|done| StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(done),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                }),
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
                if let Some(done) = self.in_block(body) {
                    return Some(StructuredStatement::Try {
                        body: Box::new(done),
                        handler: handler.clone(),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    });
                }
                self.in_block(handler)
                    .map(|done| StructuredStatement::Try {
                        body: body.clone(),
                        handler: Box::new(done),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    })
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                for (at, case) in cases.iter().enumerate() {
                    if let StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } = case
                        && let Some(done) = self.in_block(body)
                    {
                        let mut arms: Vec<StructuredStatement> = cases.to_vec();
                        arms[at] = StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(done),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        };
                        return Some(StructuredStatement::Switch {
                            selector: selector.clone(),
                            cases: Arc::from(arms),
                            default: default.clone(),
                            evidence: evidence.clone(),
                        });
                    }
                }
                self.in_block(default)
                    .map(|done| StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: cases.clone(),
                        default: Box::new(done),
                        evidence: evidence.clone(),
                    })
            }
            _ => None,
        }
    }

    fn is_vector_operator(call: &SemanticExpression) -> bool {
        matches!(&call.kind, SemanticExpressionKind::Call { receiver: None, method: Some(method), .. }
            if matches!(method.name.as_ref(), "op_Addition" | "op_Subtraction" | "op_Multiply" | "op_Division")
                && method.declaring_type.namespace.as_ref() == "UnityEngine"
                && matches!(method.declaring_type.name.as_ref(), "Vector2" | "Vector3" | "Vector4"))
            && KnownPureCalls::is_pure(call)
    }

    /// 整句只有这颗构造读 t、读的都是分量，展开之后整颗收得成运算时，给出换好的语句。
    fn expanded(
        &self,
        statement: &SemanticStatement,
        temporary: &Arc<SemanticExpression>,
        computed: &Arc<SemanticExpression>,
    ) -> Option<SemanticStatement> {
        let temporary_id = local_id_of(temporary)?;
        let mut reads = 0i32;
        for root in CoreWalk::roots(statement) {
            reads += CoreWalk::all(Some(&root))
                .iter()
                .filter(|node| is_local_id(node, temporary_id))
                .count() as i32;
        }
        if reads == 0 || reads + 1 != self.mentions.get(&temporary_id).copied().unwrap_or(0) {
            return None;
        }
        let failed = Cell::new(false);
        let replaced = Cell::new(0i32);
        let result = SemanticExpressionRewrite::statement(
            statement,
            &|expression: Arc<SemanticExpression>| {
                let failed = &failed;
                let replaced = &replaced;
                let SemanticExpressionKind::NewObject {
                    arguments, members, ..
                } = &expression.kind
                else {
                    return expression;
                };
                if !members.is_empty() {
                    return expression;
                }
                let reads_temporary = CoreWalk::all(Some(&expression))
                    .iter()
                    .any(|node| is_local_id(node, temporary_id));
                if !reads_temporary {
                    return expression;
                }
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|argument| {
                        let rewritten = SemanticExpressionRewrite::expression(
                            Arc::new(argument.clone()),
                            &|inner: Arc<SemanticExpression>| {
                                let is_component = matches!(&inner.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), .. } if is_local_id(receiver, temporary_id));
                                if is_component {
                                    // 写不成分量上的运算就不展开：这一处还读 t，t 的定义不能删。
                                    if let Some(projected) = Self::project(computed, &inner) {
                                        replaced.set(replaced.get() + 1);
                                        return projected;
                                    }
                                    failed.set(true);
                                }
                                inner
                            },
                            false,
                        );
                        (*rewritten).clone()
                    })
                    .collect();
                let expanded_kind = match expression.kind.clone() {
                    SemanticExpressionKind::NewObject {
                        object_type,
                        parameter_types,
                        members,
                        collection_items,
                        ..
                    } => SemanticExpressionKind::NewObject {
                        object_type,
                        arguments: Arc::from(new_arguments),
                        parameter_types,
                        members,
                        collection_items,
                    },
                    other => other,
                };
                let expanded = Arc::new(SemanticExpression::new(
                    expanded_kind,
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ));
                match self.lifter.try_lift(&expanded) {
                    Some(lifted) => lifted,
                    None => {
                        failed.set(true);
                        expression
                    }
                }
            },
            false,
        );
        // NOTE(port): C# `!ReferenceEquals(result, statement)` —— 引用改写面未换出新语句即原样；
        // Rust 以结构不等价承担同一判据（映射面克隆会使结果恒为新值，见文件头口径）。
        if !failed.get() && replaced.get() == reads && result != *statement {
            Some(result)
        } else {
            None
        }
    }

    /// 向量运算结果的一个分量写成分量上的运算。
    pub(crate) fn project(
        vector: &Arc<SemanticExpression>,
        component: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        match &vector.kind {
            SemanticExpressionKind::Call {
                method: Some(method),
                arguments,
                ..
            } if matches!(method.name.as_ref(), "op_Addition" | "op_Subtraction")
                && arguments.len() == 2 =>
            {
                let left = Self::project(&Arc::new(arguments[0].clone()), component)?;
                let right = Self::project(&Arc::new(arguments[1].clone()), component)?;
                Some(binary_expr(
                    if method.name.as_ref() == "op_Addition" {
                        "+f"
                    } else {
                        "-f"
                    },
                    left,
                    right,
                    component.ty.clone(),
                    component.evidence.clone(),
                ))
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                arguments,
                ..
            } if matches!(method.name.as_ref(), "op_Multiply" | "op_Division")
                && arguments.len() == 2
                && matches!(arguments[1].ty, TypeConstraint::Float { .. }) =>
            {
                let left = Self::project(&Arc::new(arguments[0].clone()), component)?;
                Some(binary_expr(
                    if method.name.as_ref() == "op_Multiply" {
                        "*f"
                    } else {
                        "/f"
                    },
                    left,
                    Arc::new(arguments[1].clone()),
                    component.ty.clone(),
                    component.evidence.clone(),
                ))
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                arguments,
                ..
            } if method.name.as_ref() == "op_Multiply"
                && arguments.len() == 2
                && matches!(arguments[0].ty, TypeConstraint::Float { .. }) =>
            {
                let right = Self::project(&Arc::new(arguments[1].clone()), component)?;
                Some(binary_expr(
                    "*f",
                    Arc::new(arguments[0].clone()),
                    right,
                    component.ty.clone(),
                    component.evidence.clone(),
                ))
            }
            // 标量运算的操作数是整颗值（s0 上的 `fmul`，首 lane 寄存器按约定代表整颗 HFA）。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") => {
                let scalar_left = if matches!(left.ty, TypeConstraint::ManagedValue { .. }) {
                    Self::project(left, component)
                } else {
                    Some(left.clone())
                };
                let scalar_right = if matches!(right.ty, TypeConstraint::ManagedValue { .. }) {
                    Self::project(right, component)
                } else {
                    Some(right.clone())
                };
                match (scalar_left, scalar_right) {
                    (Some(left), Some(right)) => Some(binary_expr(
                        operator,
                        left,
                        right,
                        component.ty.clone(),
                        vector.evidence.clone(),
                    )),
                    _ => None,
                }
            }
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. } => match &component.kind {
                SemanticExpressionKind::Field { key, is_static, .. } => Some(field_expr(
                    key.clone(),
                    Some(vector.clone()),
                    *is_static,
                    component.ty.clone(),
                    component.evidence.clone(),
                )),
                _ => None,
            },
            SemanticExpressionKind::Call { .. } if InlinedAccessorPurity::is_pure_load(vector) => {
                match &component.kind {
                    SemanticExpressionKind::Field { key, is_static, .. } => Some(field_expr(
                        key.clone(),
                        Some(vector.clone()),
                        *is_static,
                        component.ty.clone(),
                        component.evidence.clone(),
                    )),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

#[derive(Clone)]
struct WebDefinition<'a> {
    block_addr: usize,
    block: &'a StructuredStatement,
    index: usize,
    local: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
}

struct WebTuple<'a> {
    ty: TypeKey,
    vector_type: TypeConstraint,
    names: Vec<Arc<str>>,
    keys: Vec<FieldKey>,
    scalar: TypeConstraint,
    members: Vec<Option<WebDefinition<'a>>>,
}

struct WebSite {
    indices: HashSet<usize>,
    first: usize,
    value: Arc<SemanticExpression>,
    evidence: EvidenceSet,
}

/// C# `private sealed class WebRegrouping(Lifter lifter, StructuredStatement.Block body, Census census, StructuredLocalNumbering numbering)`。
pub(crate) struct WebRegrouping<'a> {
    lifter: &'a Lifter<'a>,
    body: &'a StructuredStatement,
    census: &'a Census,
    numbering: &'a RefCell<StructuredLocalNumbering>,
    definitions: RefCell<HashMap<i32, Vec<WebDefinition<'a>>>>,
    blocks: RefCell<Vec<&'a StructuredStatement>>,
    in_lambdas: HashSet<i32>,
}

impl<'a> WebRegrouping<'a> {
    pub(crate) fn new(
        lifter: &'a Lifter<'a>,
        body: &'a StructuredStatement,
        census: &'a Census,
        numbering: &'a RefCell<StructuredLocalNumbering>,
    ) -> Self {
        let mut in_lambdas: HashSet<i32> = HashSet::new();
        StructuredExpressionWalk::for_each(body, &mut |node| {
            if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                CoreWalk::for_each_ref(node, &mut |captured| {
                    if let Some(id) = local_id_of(captured) {
                        in_lambdas.insert(id);
                    }
                });
            }
        });
        Self {
            lifter,
            body,
            census,
            numbering,
            definitions: RefCell::new(HashMap::new()),
            blocks: RefCell::new(Vec::new()),
            in_lambdas,
        }
    }

    pub(crate) fn rewrite(&self) -> Option<StructuredStatement> {
        self.collect(self.body);
        if !self
            .definitions
            .borrow()
            .values()
            .any(|list| list.len() > 1)
        {
            return None;
        }
        let blocks = std::mem::take(&mut *self.blocks.borrow_mut());
        for block in blocks {
            if let Some(rewritten) = self.by_operation(block).or_else(|| self.by_template(block)) {
                return Some(rewritten);
            }
        }
        self.by_construction()
    }

    fn collect(&self, statement: &'a StructuredStatement) {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                self.blocks.borrow_mut().push(statement);
                for (index, item) in statements.iter().enumerate() {
                    if let StructuredStatement::Semantic {
                        statement:
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign { target, value },
                                ..
                            },
                        ..
                    } = item
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(target.ty, TypeConstraint::Float { .. })
                    {
                        let id = local_id_of(target).unwrap();
                        self.definitions
                            .borrow_mut()
                            .entry(id)
                            .or_default()
                            .push(WebDefinition {
                                block_addr: stmt_addr(statement),
                                block: statement,
                                index,
                                local: target.clone(),
                                value: value.clone(),
                            });
                    } else {
                        self.collect(item);
                    }
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                self.collect(then);
                if let Some(otherwise) = otherwise {
                    self.collect(otherwise);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => self.collect(body),
            StructuredStatement::Switch { cases, default, .. } => {
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = case {
                        self.collect(body);
                    }
                }
                self.collect(default);
            }
            StructuredStatement::Try { body, handler, .. } => {
                self.collect(body);
                self.collect(handler);
            }
            _ => {}
        }
    }

    /// 全部的写都是块里的普通赋值（计数对得上 `Census.Writes`），不在 lambda 里出现。
    fn eligible(&self, id: i32) -> bool {
        !self.in_lambdas.contains(&id)
            && self.definitions.borrow().get(&id).is_some_and(|list| {
                self.census.writes.get(&id).copied().unwrap_or(0) == list.len() as i32
            })
    }

    fn candidate(&self, block: &'a StructuredStatement, index: usize) -> Option<WebDefinition<'a>> {
        let statements = block_statements(block)?;
        let item = &statements[index];
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = item
        else {
            return None;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. })
            || !matches!(target.ty, TypeConstraint::Float { .. })
        {
            return None;
        }
        let id = local_id_of(target).unwrap();
        if !self.eligible(id) {
            return None;
        }
        Some(WebDefinition {
            block_addr: stmt_addr(block),
            block,
            index,
            local: target.clone(),
            value: value.clone(),
        })
    }

    fn by_operation(&self, block: &'a StructuredStatement) -> Option<StructuredStatement> {
        let mut open: HashMap<String, WebTuple<'a>> = HashMap::new();
        let count = block_statements(block)?.len();
        for index in 0..count {
            let Some(definition) = self.candidate(block, index) else {
                continue;
            };
            let Some(slot_info) = self.lifter.slot(&definition.value) else {
                continue;
            };
            let Some(shape) = self.lifter.shape(&slot_info.ty) else {
                continue;
            };
            if float_width(&shape.scalar) != float_width(&definition.local.ty) {
                continue;
            }
            let tuple = open
                .entry(slot_info.skeleton.clone())
                .or_insert_with(|| WebTuple {
                    ty: slot_info.ty.clone(),
                    vector_type: slot_info.vector_type.clone(),
                    names: shape.names.clone(),
                    keys: shape.keys.clone(),
                    scalar: shape.scalar.clone(),
                    members: (0..shape.names.len()).map(|_| None).collect(),
                });
            tuple.members[slot_info.slot] = Some(definition.clone());
            if !tuple.members.iter().all(|member| member.is_some()) {
                continue;
            }
            let parts: Vec<Arc<SemanticExpression>> = tuple
                .members
                .iter()
                .map(|member| member.as_ref().unwrap().value.clone())
                .collect();
            let tuple = open.remove(&slot_info.skeleton).unwrap();
            let statements = block_statements(block).unwrap();
            let evidence = statements[index].evidence().clone();
            if let Some(lifted) = self.lifter.vector(
                &parts,
                &tuple.ty,
                &tuple.names,
                &tuple.scalar,
                &tuple.vector_type,
                &evidence,
            ) && !matches!(lifted.kind, SemanticExpressionKind::NewObject { .. })
            {
                let seed = WebTuple {
                    ty: tuple.ty.clone(),
                    vector_type: tuple.vector_type.clone(),
                    names: tuple.names.clone(),
                    keys: tuple.keys.clone(),
                    scalar: tuple.scalar.clone(),
                    members: tuple.members.clone(),
                };
                if let Some(rewritten) = self.regroup(seed, Some(lifted)) {
                    return Some(rewritten);
                }
            }
        }
        None
    }

    fn by_template(&self, block: &'a StructuredStatement) -> Option<StructuredStatement> {
        struct OpenAlloc<'b> {
            template: Arc<crate::structuring::structuring_options::ValueFunctionTemplate>,
            tuple: WebTuple<'b>,
            bindings: HashMap<(i32, String), Arc<SemanticExpression>>,
        }
        fn same_template(
            a: &crate::structuring::structuring_options::ValueFunctionTemplate,
            b: &crate::structuring::structuring_options::ValueFunctionTemplate,
        ) -> bool {
            // NOTE(port): C# `open[at].Template == template`（引用相等）的等价面：同方法键。
            TypeKey::same_definition(&a.method.declaring_type, &b.method.declaring_type)
                && a.method.name == b.method.name
                && a.method.token == b.method.token
        }
        let mut open: Vec<OpenAlloc<'a>> = Vec::new();
        let count = block_statements(block)?.len();
        for index in 0..count {
            let Some(definition) = self.candidate(block, index) else {
                continue;
            };
            let templates = self.lifter.vector_templates(&definition.value);
            for template in &templates {
                let TypeConstraint::ManagedValue { ty: type_key, .. } = &template.returns else {
                    continue;
                };
                let Some(shape) = self.lifter.shape(type_key) else {
                    continue;
                };
                if float_width(&shape.scalar) != float_width(&definition.local.ty) {
                    continue;
                }
                let vector_type = template.returns.clone();
                let mut joined = false;
                for slot in 0..shape.names.len() {
                    if joined {
                        break;
                    }
                    let mut at = 0usize;
                    while at <= open.len() && !joined {
                        let viable = if at < open.len() {
                            same_template(&open[at].template, template)
                                && open[at].tuple.members[slot].is_none()
                        } else {
                            true
                        };
                        if !viable {
                            at += 1;
                            continue;
                        }
                        let bindings = if at < open.len() {
                            open[at].bindings.clone()
                        } else {
                            HashMap::new()
                        };
                        let Some(extended) =
                            self.lifter
                                .extend(template, slot, &definition.value, &bindings)
                        else {
                            at += 1;
                            continue;
                        };
                        if at < open.len() {
                            open[at].tuple.members[slot] = Some(definition.clone());
                            open[at].bindings = extended.clone();
                        } else {
                            let mut tuple = WebTuple {
                                ty: type_key.clone(),
                                vector_type: vector_type.clone(),
                                names: shape.names.clone(),
                                keys: shape.keys.clone(),
                                scalar: shape.scalar.clone(),
                                members: (0..shape.names.len()).map(|_| None).collect(),
                            };
                            tuple.members[slot] = Some(definition.clone());
                            open.push(OpenAlloc {
                                template: template.clone(),
                                tuple,
                                bindings: extended.clone(),
                            });
                            at = open.len() - 1;
                        }
                        joined = true;
                        if open[at].tuple.members.iter().all(|m| m.is_some()) {
                            let finished = open.remove(at);
                            let statements = block_statements(block).unwrap();
                            let evidence = statements[index].evidence().clone();
                            if let Some(arguments) =
                                self.lifter.bind(template, &finished.bindings, &evidence)
                            {
                                let invoked =
                                    Lifter::invoke(template, &arguments, &vector_type, &evidence);
                                if let Some(rewritten) = self.regroup(finished.tuple, Some(invoked))
                                {
                                    return Some(rewritten);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// 没有哪个窗口是认得出的运算：读它们的构造本身就是这几个局部属于同一颗 T 的证据。
    fn by_construction(&self) -> Option<StructuredStatement> {
        let mut found: Option<StructuredStatement> = None;
        StructuredExpressionWalk::for_each(self.body, &mut |created| {
            if found.is_some() {
                return;
            }
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } = &created.kind
            else {
                return;
            };
            if !members.is_empty() {
                return;
            }
            let Some(shape) = self.lifter.shape(object_type) else {
                return;
            };
            if shape.names.len() != arguments.len() {
                return;
            }
            let eligible_args = arguments.iter().all(|argument| {
                if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                    float_width(&argument.ty) == float_width(&shape.scalar) && self.eligible(*id)
                } else {
                    false
                }
            });
            if !eligible_args {
                return;
            }
            let mut seed = WebTuple {
                ty: object_type.clone(),
                vector_type: created.ty.clone(),
                names: shape.names.clone(),
                keys: shape.keys.clone(),
                scalar: shape.scalar.clone(),
                members: (0..shape.names.len()).map(|_| None).collect(),
            };
            {
                let definitions = self.definitions.borrow();
                for slot in 0..shape.names.len() {
                    let id = local_id_of(&arguments[slot]).unwrap();
                    let first = &definitions[&id][0];
                    seed.members[slot] = Some(first.clone());
                }
            }
            if let Some(rewritten) = self.regroup(seed, None) {
                found = Some(rewritten);
            }
        });
        found
    }
}

impl<'a> WebRegrouping<'a> {
    fn regroup(
        &self,
        seed: WebTuple<'a>,
        lifted: Option<Arc<SemanticExpression>>,
    ) -> Option<StructuredStatement> {
        let members: Vec<WebDefinition<'a>> = seed
            .members
            .iter()
            .map(|m| m.as_ref().map(|d| d.clone()))
            .collect::<Option<Vec<_>>>()?;
        let ids: Vec<i32> = members
            .iter()
            .map(|m| local_id_of(&m.local).unwrap())
            .collect();
        {
            let distinct: HashSet<i32> = ids.iter().copied().collect();
            if distinct.len() != ids.len() {
                return None;
            }
        }
        if ids.iter().all(|id| {
            self.definitions
                .borrow()
                .get(id)
                .is_some_and(|list| list.len() == 1)
        }) {
            return None;
        }
        // 按块分组（引用相等 → 地址相等），块序按首次出现。
        let mut groups: Vec<(usize, &'a StructuredStatement, Vec<WebDefinition<'a>>)> = Vec::new();
        {
            let definitions = self.definitions.borrow();
            for id in &ids {
                for definition in definitions.get(id)? {
                    match groups
                        .iter_mut()
                        .find(|(addr, _, _)| *addr == definition.block_addr)
                    {
                        Some((_, _, list)) => list.push(definition.clone()),
                        None => groups.push((
                            definition.block_addr,
                            definition.block,
                            vec![definition.clone()],
                        )),
                    }
                }
            }
        }
        let mut sites: HashMap<usize, Vec<WebSite>> = HashMap::new();
        for (addr, block, definitions) in &groups {
            let mut ordered: Vec<&WebDefinition<'a>> = definitions.iter().collect();
            ordered.sort_by_key(|d| d.index);
            if ordered.len() % ids.len() != 0 {
                return None;
            }
            let mut list: Vec<WebSite> = Vec::new();
            for window in ordered.chunks(ids.len()) {
                let window_ids: HashSet<i32> = window
                    .iter()
                    .map(|d| local_id_of(&d.local).unwrap())
                    .collect();
                if window_ids.len() != ids.len() {
                    return None;
                }
                let is_seed = *addr == members[0].block_addr
                    && window.iter().any(|d| d.index == members[0].index);
                let value = self.value(
                    window,
                    &ids,
                    &seed,
                    if is_seed { lifted.clone() } else { None },
                )?;
                if !Self::window_holds(block, window, &value, &ids) {
                    return None;
                }
                let statements = block_statements(block)?;
                list.push(WebSite {
                    indices: window.iter().map(|d| d.index).collect(),
                    first: window[0].index,
                    value,
                    evidence: statements[window[0].index].evidence().clone(),
                });
            }
            sites.insert(*addr, list);
        }

        let new_id = self.numbering.borrow_mut().allocate(ids[0])?;
        let evidence = members[0].local.evidence.clone();
        let vector = Arc::new(SemanticExpression::local(
            new_id,
            None,
            seed.vector_type.clone(),
            evidence.clone(),
        ));
        let mut reads: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (slot, member) in members.iter().enumerate() {
            reads.insert(
                ids[slot],
                field_expr(
                    seed.keys[slot].clone(),
                    Some(vector.clone()),
                    false,
                    member.local.ty.clone(),
                    evidence.clone(),
                ),
            );
        }
        let regrouped = Self::replace(self.body, &sites, &vector);
        Some(StructuredExpressionMap::map(
            &regrouped,
            &|expression: Arc<SemanticExpression>| {
                if let Some(id) = local_id_of(&expression)
                    && let Some(read) = reads.get(&id)
                {
                    read.clone()
                } else {
                    expression
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        ))
    }

    /// 这个窗口的整颗值：种子窗口是认出来的运算；别的窗口先认运算，认不出而各分量都没有副作用时写成构造。
    fn value(
        &self,
        window: &[&WebDefinition<'_>],
        ids: &[i32],
        seed: &WebTuple<'_>,
        lifted: Option<Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(lifted) = lifted {
            return Some(lifted);
        }
        let parts: Vec<Arc<SemanticExpression>> = ids
            .iter()
            .map(|id| {
                window
                    .iter()
                    .find(|d| local_id_of(&d.local) == Some(*id))
                    .unwrap()
                    .value
                    .clone()
            })
            .collect();
        let evidence = parts[0].evidence.clone();
        let all_intrinsic = |name: &str| {
            parts.iter().all(|part| matches!(&part.kind, SemanticExpressionKind::RuntimeIntrinsic { name: n, arguments, .. } if n.as_ref() == name && arguments.is_empty()))
        };
        // 作用域提升给的占位：整颗也是占位（Uninitialized / Default）。
        if all_intrinsic("Uninitialized") || all_intrinsic("Default") {
            return Some(Arc::new(SemanticExpression::new(
                parts[0].kind.clone(),
                seed.vector_type.clone(),
                evidence,
            )));
        }
        if let Some(value) = self.lifter.vector(
            &parts,
            &seed.ty,
            &seed.names,
            &seed.scalar,
            &seed.vector_type,
            &evidence,
        ) && !matches!(value.kind, SemanticExpressionKind::NewObject { .. })
        {
            return Some(value);
        }
        if parts.iter().all(|part| Lifter::is_side_effect_free(part)) {
            return Some(new_object_expr(
                seed.ty.clone(),
                parts.iter().map(|p| owned(p)).collect(),
                seed.vector_type.clone(),
                evidence,
            ));
        }
        // 连续无插队语句的窗口里，至多 1 个分量含无接收者直接调用，其余分量只读栈上纯值。
        if window[window.len() - 1].index - window[0].index + 1 == window.len() {
            let mut non_pure = 0;
            let mut all_safe = true;
            for part in &parts {
                if Lifter::is_side_effect_free(part) {
                    if !Self::is_stack_pure(part) {
                        all_safe = false;
                        break;
                    }
                } else if !CoreWalk::any(Some(part), &mut |node| !Self::is_plain_node(node)) {
                    non_pure += 1;
                } else {
                    all_safe = false;
                    break;
                }
            }
            if all_safe && non_pure <= 1 {
                return Some(new_object_expr(
                    seed.ty.clone(),
                    parts.iter().map(|p| owned(p)).collect(),
                    seed.vector_type.clone(),
                    evidence,
                ));
            }
        }
        None
    }

    fn is_stack_pure(expression: &SemanticExpression) -> bool {
        let mut pure = true;
        CoreWalk::for_each_ref(expression, &mut |node| {
            if !(matches!(
                node.kind,
                SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Binary { .. }
                    | SemanticExpressionKind::Unary { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if (matches!(name.as_ref(), "Uninitialized" | "Default") && arguments.is_empty()) || (matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3))
                || matches!(&node.kind, SemanticExpressionKind::Field { .. } if StructuredLocalWrites::stack_root(node).is_some()))
            {
                pure = false;
            }
        });
        pure
    }

    fn window_holds(
        block: &StructuredStatement,
        window: &[&WebDefinition<'_>],
        value: &Arc<SemanticExpression>,
        ids: &[i32],
    ) -> bool {
        // 后面的分量读到了同一窗口里先写的分量：整颗赋值里它读的是旧值。
        let mut written: HashSet<i32> = HashSet::new();
        for definition in window.iter() {
            let reads_written = CoreWalk::any(Some(&definition.value), &mut |node| {
                local_id_of(node).is_some_and(|id| written.contains(&id))
            });
            if reads_written {
                return false;
            }
            written.insert(local_id_of(&definition.local).unwrap());
        }
        let mut plain = true;
        let mut roots: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut heap = false;
        CoreWalk::for_each(Some(value), &mut |node| {
            if !Self::is_plain_node(node) {
                plain = false;
            }
            if matches!(
                node.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                roots.push(Arc::new(node.clone()));
            }
            if matches!(
                node.kind,
                SemanticExpressionKind::ArrayElement { .. } | SemanticExpressionKind::Call { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::Field { .. } if StructuredLocalWrites::stack_root(node).is_none())
            {
                heap = true;
            }
        });
        if !plain {
            return false;
        }
        let mut reads_cache: Option<Vec<Arc<SemanticExpression>>> = None;
        let indices: HashSet<usize> = window.iter().map(|d| d.index).collect();
        let statements = match block_statements(block) {
            Some(statements) => statements,
            None => return false,
        };
        for index in (window[0].index + 1)..window[window.len() - 1].index {
            if indices.contains(&index) {
                continue;
            }
            let statement = &statements[index];
            let is_local_assign = matches!(statement, StructuredStatement::Semantic { statement: SemanticStatement { kind: SemanticStatementKind::Assign { target, .. }, .. }, .. } if matches!(target.kind, SemanticExpressionKind::Local { .. }));
            let mut mentions_id = false;
            let mut mentions_root = false;
            StructuredExpressionWalk::for_each(statement, &mut |node| {
                if local_id_of(node).is_some_and(|id| ids.contains(&id)) {
                    mentions_id = true;
                }
                if roots.iter().any(|root| same_root(node, root)) {
                    mentions_root = true;
                }
            });
            let blocked = StructuredLabels::contains_jump_or_label(statement)
                || mentions_id
                || (heap
                    && !is_local_assign
                    && {
                        let reads = reads_cache.get_or_insert_with(|| {
                            let mut reads: Vec<Arc<SemanticExpression>> = Vec::new();
                            CoreWalk::for_each(Some(value), &mut |node| {
                                reads.push(Arc::new(node.clone()));
                            });
                            reads
                        });
                        !Lifter::writes_only_other_fields(statement, reads)
                    })
                || (mentions_root
                    && (match statement {
                        StructuredStatement::Semantic {
                            statement: semantic,
                            ..
                        } => roots.iter().any(|root| {
                            StructuredLocalWrites::writes_statement_same(
                                semantic,
                                &|node: &SemanticExpression| same_root(node, root),
                            ) || StructuredLocalWrites::hands_out(semantic, root)
                        }),
                        _ => true,
                    }));
            if blocked {
                return false;
            }
        }
        true
    }

    /// 只有读与算术（含值类型的运算符与纯值函数）：挪到最早那句求值看不出差别。
    fn is_plain_node(node: &SemanticExpression) -> bool {
        matches!(
            node.kind,
            SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. }
                | SemanticExpressionKind::NewObject { .. }
        ) || matches!(&node.kind, SemanticExpressionKind::Call { receiver: None, dispatch: CallDispatch::Direct, .. })
            || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if (matches!(name.as_ref(), "Uninitialized" | "Default") && arguments.is_empty()) || (matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3))
            || matches!(&node.kind, SemanticExpressionKind::Call { .. } if Lifter::is_side_effect_free(node))
    }

    fn replace(
        block: &StructuredStatement,
        sites: &HashMap<usize, Vec<WebSite>>,
        vector: &Arc<SemanticExpression>,
    ) -> StructuredStatement {
        fn inner(
            statement: &StructuredStatement,
            sites: &HashMap<usize, Vec<WebSite>>,
            vector: &Arc<SemanticExpression>,
        ) -> StructuredStatement {
            match statement {
                StructuredStatement::Block { .. } => {
                    WebRegrouping::<'_>::replace(statement, sites, vector)
                }
                StructuredStatement::If {
                    condition,
                    then,
                    otherwise,
                    evidence,
                } => StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(WebRegrouping::<'_>::replace(then, sites, vector)),
                    otherwise: otherwise
                        .as_ref()
                        .map(|other| Box::new(WebRegrouping::<'_>::replace(other, sites, vector))),
                    evidence: evidence.clone(),
                },
                StructuredStatement::While {
                    condition,
                    body,
                    evidence,
                } => StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(WebRegrouping::<'_>::replace(body, sites, vector)),
                    evidence: evidence.clone(),
                },
                StructuredStatement::DoWhile {
                    body,
                    condition,
                    evidence,
                } => StructuredStatement::DoWhile {
                    body: Box::new(WebRegrouping::<'_>::replace(body, sites, vector)),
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
                    body: Box::new(WebRegrouping::<'_>::replace(body, sites, vector)),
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
                    body: Box::new(WebRegrouping::<'_>::replace(body, sites, vector)),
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
                    body: Box::new(WebRegrouping::<'_>::replace(body, sites, vector)),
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
                                    body: Box::new(WebRegrouping::<'_>::replace(
                                        body, sites, vector,
                                    )),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                },
                                other => other.clone(),
                            })
                            .collect::<Vec<_>>(),
                    ),
                    default: Box::new(WebRegrouping::<'_>::replace(default, sites, vector)),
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
                    body: Box::new(WebRegrouping::<'_>::replace(body, sites, vector)),
                    handler: Box::new(WebRegrouping::<'_>::replace(handler, sites, vector)),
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

        let Some(statements) = block_statements(block) else {
            return block.clone();
        };
        let here = sites.get(&stmt_addr(block));
        let mut output: Vec<StructuredStatement> = Vec::new();
        for (index, item) in statements.iter().enumerate() {
            let site = here.and_then(|list| list.iter().find(|site| site.indices.contains(&index)));
            match site {
                None => output.push(inner(item, sites, vector)),
                Some(site) if site.first == index => output.push(semantic_stmt(
                    assign_semantic(vector.clone(), site.value.clone(), &site.evidence),
                    site.evidence.clone(),
                )),
                Some(_) => {}
            }
        }
        block_with(block, output)
    }
}

/// C# `private static class ComponentMath`。
pub(crate) struct ComponentMath;

impl ComponentMath {
    pub(crate) fn fold(
        body: StructuredStatement,
        owner: &SemanticMethod,
        aliases: &HashMap<i32, Arc<SemanticExpression>>,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> StructuredStatement {
        let (values, writes) = Self::scan(&body);
        let folded = StructuredExpressionMap::map(
            &body,
            &|expression: Arc<SemanticExpression>| {
                Self::squares(expression, owner, aliases, &values, &writes, methods)
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        Self::normalized(folded, &values, &writes)
    }

    fn squares(
        expression: Arc<SemanticExpression>,
        owner: &SemanticMethod,
        aliases: &HashMap<i32, Arc<SemanticExpression>>,
        values: &HashMap<i32, Arc<SemanticExpression>>,
        writes: &HashMap<i32, i32>,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Arc<SemanticExpression> {
        // 自底向上先收了里面的平方和：Sqrt(v.sqrMagnitude) 就是 v.magnitude。
        if let SemanticExpressionKind::Call {
            method: Some(method),
            arguments,
            ..
        } = &expression.kind
            && method.name.as_ref() == "Sqrt"
            && arguments.len() == 1
            && let SemanticExpressionKind::Call {
                method: Some(squared),
                receiver: Some(receiver),
                arguments: inner_args,
                ..
            } = &arguments[0].kind
            && squared.name.as_ref() == "get_sqrMagnitude"
            && inner_args.is_empty()
            && StructuredComponentwiseVectorPass::declares_getter(
                methods,
                &squared.declaring_type,
                "get_magnitude",
            )
        {
            return call_expr(
                MethodKey::new(squared.declaring_type.clone(), "get_magnitude"),
                "get_magnitude",
                Some(receiver.clone()),
                Vec::new(),
                expression.ty.clone(),
                expression.evidence.clone(),
                Vec::new(),
            );
        }

        // 平方和收成 sqrMagnitude 之后，再和 kEpsilon² 比就是 Vector2/3/4 的 operator==。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "<" | "<=" | ">" | ">=")
            && (matches!(&left.kind, SemanticExpressionKind::Call { method: Some(m), .. } if m.name.as_ref() == "get_sqrMagnitude")
                || matches!(&right.kind, SemanticExpressionKind::Call { method: Some(m), .. } if m.name.as_ref() == "get_sqrMagnitude"))
            && let Some(equality) = Self::through(&expression, owner, &|method: SemanticMethod| {
                Vector3MagnitudeFolding::apply(method, None).method
            })
            && matches!(&equality.kind, SemanticExpressionKind::Binary { operator: eq_op, .. } if matches!(eq_op.as_ref(), "==" | "!="))
        {
            return equality;
        }

        // 目标局部的类型可能还是寄存器上的（首 lane 代表整颗值）：看臂里除出来的那颗。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && SemanticSubstitution::is_select(name)
            && arguments.len() == 3
        {
            let selected = if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) {
                Some(expression.ty.clone())
            } else if matches!(arguments[1].ty, TypeConstraint::ManagedValue { .. }) {
                Some(arguments[1].ty.clone())
            } else if matches!(arguments[2].ty, TypeConstraint::ManagedValue { .. }) {
                Some(arguments[2].ty.clone())
            } else {
                None
            };
            if let Some(TypeConstraint::ManagedValue {
                ty: vector_type, ..
            }) = &selected
                && let Some(normalized) = Self::try_normalized_value(
                    &arguments[0],
                    &arguments[1],
                    &arguments[2],
                    vector_type,
                    values,
                    writes,
                    &selected.clone().unwrap(),
                    &expression.evidence,
                    None,
                )
            {
                return normalized;
            }
        }

        // 夹取的一层被 clang 并成 fminnm 时，只有代进同一个式子之后才看得出两层是一回事。
        if let SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } = &expression.kind
            && matches!(expression.ty, TypeConstraint::Float { .. })
            && SemanticSubstitution::is_select(name)
            && arguments.len() == 3
            && arguments[1..].iter().any(|arm| matches!(&arm.kind, SemanticExpressionKind::Call { display_name, .. } if matches!(display_name.as_ref(), "Min" | "Max")))
            && let Some(clamped) = Self::through(&expression, owner, &|method: SemanticMethod| FloatClampFolding::apply(method, false).method)
        {
            return clamped;
        }

        let is_sum_or_sqrt = matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "+f")
            || matches!(&expression.kind, SemanticExpressionKind::Call { method: Some(m), .. } if m.name.as_ref() == "Sqrt");
        if !is_sum_or_sqrt {
            return expression;
        }

        // 平方和里读的 dy 是 `float dy = t.y - s.y;`：比对时代进去；认不出来时原样留着局部。
        let expanded = CoreExprMap::map(expression.clone(), &|node: Arc<SemanticExpression>| {
            if let Some(id) = local_id_of(&node)
                && let Some(aliased) = aliases.get(&id)
            {
                aliased.clone()
            } else {
                node
            }
        });
        // 那几趟按字段名认，写回的是 Unity 向量的方法：别的类型上同名字段的和不算。
        let unity_fields = CoreWalk::all(Some(&expanded))
            .iter()
            .filter(|node| matches!(&node.kind, SemanticExpressionKind::Field { key, .. } if matches!(key.name.as_ref(), "x" | "y" | "z" | "w") && key.declaring_type.namespace.as_ref() == "UnityEngine" && matches!(key.declaring_type.name.as_ref(), "Vector2" | "Vector3" | "Vector4")))
            .count();
        if unity_fields < 2 {
            return expression;
        }
        fn fold_value(
            value: &Arc<SemanticExpression>,
            owner: &SemanticMethod,
        ) -> Arc<SemanticExpression> {
            ComponentMath::through(value, owner, &|method: SemanticMethod| {
                Vector3DotFolding::apply(Vector3MagnitudeFolding::apply(method, None).method, None)
                    .method
            })
            .unwrap_or_else(|| value.clone())
        }
        let result = fold_value(&expanded, owner);
        // 没认出来就原样留着局部：代进去的那份式子长得多。
        if Arc::ptr_eq(&result, &expanded)
            || StructuralEquality::equal_expression(&result, &expanded)
        {
            return expression;
        }

        // 认出来的只是代进来的某一份式子自己里面的平方和：那份式子在它自己的定义处照样会收，这里还原成局部。
        let mut expansions: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = Vec::new();
        {
            let mut seen_ids: Vec<i32> = Vec::new();
            for node in CoreWalk::all(Some(&expression)) {
                if let Some(id) = local_id_of(&node)
                    && aliases.contains_key(&id)
                    && !seen_ids.contains(&id)
                {
                    seen_ids.push(id);
                    let local = node.clone();
                    let value = aliases[&id].clone();
                    expansions.push((value.clone(), local.clone()));
                    expansions.push((fold_value(&value, owner), local));
                }
            }
        }
        // 这次新认出的点积 / 模长直接拿来作实参的那一份是被模式吃掉的，照旧代在里面。
        fn is_folded(node: &SemanticExpression) -> bool {
            matches!(&node.kind, SemanticExpressionKind::Call { method: Some(m), .. } if matches!(m.name.as_ref(), "Dot" | "Distance" | "get_magnitude" | "get_sqrMagnitude"))
        }
        let existing: Vec<Arc<SemanticExpression>> = CoreWalk::all(Some(&expanded))
            .into_iter()
            .filter(|node| is_folded(node))
            .collect();
        let mut consumed: Vec<Arc<SemanticExpression>> = Vec::new();
        for node in CoreWalk::all(Some(&result)) {
            if is_folded(&node)
                && !existing
                    .iter()
                    .any(|old| StructuralEquality::equal_expression(old, &node))
            {
                if let SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } = &node.kind
                {
                    if let Some(receiver) = receiver {
                        consumed.push(receiver.clone());
                    }
                    for argument in arguments.iter() {
                        consumed.push(Arc::new(argument.clone()));
                    }
                }
            }
        }
        let collapsed = CoreExprMap::map(result, &|node: Arc<SemanticExpression>| {
            if !matches!(node.kind, SemanticExpressionKind::Local { .. })
                && !consumed
                    .iter()
                    .any(|argument| StructuralEquality::equal_expression(argument, &node))
                && let Some((_, local)) = expansions
                    .iter()
                    .find(|(value, _)| StructuralEquality::equal_expression(value, &node))
            {
                local.clone()
            } else {
                node
            }
        });
        if StructuralEquality::equal_expression(&collapsed, &expression) {
            expression
        } else {
            collapsed
        }
    }

    /// 语义层按语句认的折叠用在一个式子上：包成只有这一句的方法体。
    fn through(
        expression: &Arc<SemanticExpression>,
        owner: &SemanticMethod,
        fold: &dyn Fn(SemanticMethod) -> SemanticMethod,
    ) -> Option<Arc<SemanticExpression>> {
        let mut method = SemanticMethod::new(
            owner.method.clone(),
            owner.is_static,
            owner.return_type.clone(),
            owner.parameters.clone(),
        );
        method.entry_block_id = 0;
        method.add_block(SemanticBlock::new(
            0,
            vec![SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: expression.clone(),
                },
                evidence: expression.evidence.clone(),
            }],
        ));
        let folded = fold(method);
        let first = folded.blocks.first()?;
        let statement = first.statements.first()?;
        if let SemanticStatementKind::Expression { value } = &statement.kind {
            Some(value.clone())
        } else {
            Some(expression.clone())
        }
    }

    fn scan(
        body: &StructuredStatement,
    ) -> (HashMap<i32, Arc<SemanticExpression>>, HashMap<i32, i32>) {
        let mut values: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut writes: HashMap<i32, i32> = HashMap::new();
        fn visit(
            statement: &StructuredStatement,
            values: &mut HashMap<i32, Arc<SemanticExpression>>,
            writes: &mut HashMap<i32, i32>,
        ) {
            match statement {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                    let id = local_id_of(target).unwrap();
                    *writes.entry(id).or_insert(0) += 1;
                    values.insert(id, value.clone());
                }
                StructuredStatement::Block { statements, .. } => {
                    for item in statements.iter() {
                        visit(item, values, writes);
                    }
                }
                StructuredStatement::If {
                    then, otherwise, ..
                } => {
                    visit(then, values, writes);
                    if let Some(otherwise) = otherwise {
                        visit(otherwise, values, writes);
                    }
                }
                StructuredStatement::While { body, .. }
                | StructuredStatement::DoWhile { body, .. }
                | StructuredStatement::ForEach { body, .. }
                | StructuredStatement::Using { body, .. } => visit(body, values, writes),
                StructuredStatement::For {
                    initializer, body, ..
                } => {
                    if let SemanticStatementKind::Assign { target, .. } = &initializer.kind
                        && let Some(counter_id) = local_id_of(target)
                    {
                        *writes.entry(counter_id).or_insert(0) += 2;
                    }
                    visit(body, values, writes);
                }
                StructuredStatement::Switch { cases, default, .. } => {
                    for case in cases.iter() {
                        if let StructuredStatement::SwitchCase { body, .. } = case {
                            visit(body, values, writes);
                        }
                    }
                    visit(default, values, writes);
                }
                StructuredStatement::Try { body, handler, .. } => {
                    visit(body, values, writes);
                    visit(handler, values, writes);
                }
                _ => {}
            }
        }
        visit(body, &mut values, &mut writes);
        (values, writes)
    }
}

impl ComponentMath {
    fn normalized(
        body: StructuredStatement,
        values: &HashMap<i32, Arc<SemanticExpression>>,
        writes: &HashMap<i32, i32>,
    ) -> StructuredStatement {
        let changed = Cell::new(false);
        fn visit_block(
            block: &StructuredStatement,
            values: &HashMap<i32, Arc<SemanticExpression>>,
            writes: &HashMap<i32, i32>,
            changed: &Cell<bool>,
        ) -> StructuredStatement {
            let Some(statements) = block_statements(block) else {
                return block.clone();
            };
            let mut output: Vec<StructuredStatement> = Vec::new();
            let mut field_values: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
            for statement in statements.iter() {
                let mut mapped_semantic: Option<StructuredStatement> = None;
                if !field_values.is_empty()
                    && let StructuredStatement::Semantic {
                        statement: semantic,
                        evidence,
                    } = statement
                {
                    let mapped = CoreExprMap::map_statement(semantic, &|expression: Arc<
                        SemanticExpression,
                    >| {
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &expression.kind
                            && SemanticSubstitution::is_select(name)
                            && arguments.len() == 3
                        {
                            let selected =
                                if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) {
                                    Some(expression.ty.clone())
                                } else if matches!(
                                    arguments[1].ty,
                                    TypeConstraint::ManagedValue { .. }
                                ) {
                                    Some(arguments[1].ty.clone())
                                } else if matches!(
                                    arguments[2].ty,
                                    TypeConstraint::ManagedValue { .. }
                                ) {
                                    Some(arguments[2].ty.clone())
                                } else {
                                    None
                                };
                            if let Some(TypeConstraint::ManagedValue {
                                ty: vector_type, ..
                            }) = &selected
                                && let Some(normalized) = ComponentMath::try_normalized_value(
                                    &arguments[0],
                                    &arguments[1],
                                    &arguments[2],
                                    vector_type,
                                    values,
                                    writes,
                                    &selected.clone().unwrap(),
                                    &expression.evidence,
                                    Some(&field_values),
                                )
                            {
                                return normalized;
                            }
                        }
                        expression
                    });
                    if mapped != *semantic {
                        mapped_semantic = Some(semantic_stmt(mapped, evidence.clone()));
                        changed.set(true);
                    }
                }
                let current: &StructuredStatement =
                    mapped_semantic.as_ref().unwrap_or(statement);

                let next: StructuredStatement = match current {
                    StructuredStatement::If {
                        condition,
                        then,
                        otherwise,
                        evidence,
                    } => {
                        if let Some(diamond) = ComponentMath::try_diamond(
                            current,
                            values,
                            writes,
                            Some(&field_values),
                        ) {
                            diamond
                        } else {
                            StructuredStatement::If {
                                condition: condition.clone(),
                                then: Box::new(visit_block(then, values, writes, changed)),
                                otherwise: otherwise
                                    .as_ref()
                                    .map(|other| Box::new(visit_block(other, values, writes, changed))),
                                evidence: evidence.clone(),
                            }
                        }
                    }
                    StructuredStatement::Block { .. } => {
                        visit_block(current, values, writes, changed)
                    }
                    StructuredStatement::While {
                        condition,
                        body,
                        evidence,
                    } => StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(visit_block(body, values, writes, changed)),
                        evidence: evidence.clone(),
                    },
                    StructuredStatement::DoWhile {
                        body,
                        condition,
                        evidence,
                    } => StructuredStatement::DoWhile {
                        body: Box::new(visit_block(body, values, writes, changed)),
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
                        body: Box::new(visit_block(body, values, writes, changed)),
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
                        body: Box::new(visit_block(body, values, writes, changed)),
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
                        body: Box::new(visit_block(body, values, writes, changed)),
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
                                        body: Box::new(visit_block(body, values, writes, changed)),
                                        evidence: evidence.clone(),
                                        includes_default: *includes_default,
                                    },
                                    other => other.clone(),
                                })
                                .collect::<Vec<_>>(),
                        ),
                        default: Box::new(visit_block(default, values, writes, changed)),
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
                        body: Box::new(visit_block(body, values, writes, changed)),
                        handler: Box::new(visit_block(handler, values, writes, changed)),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    },
                    _ => current.clone(),
                };
                if matches!(current, StructuredStatement::If { .. })
                    && matches!(next, StructuredStatement::Semantic { .. })
                {
                    changed.set(true);
                }

                // 顺着直行块跟踪 `this.f = E`，遇到控制流或带副作用的调用就清空。
                if let StructuredStatement::Semantic {
                    statement: emitted, ..
                } = &next
                {
                    let has_effect = CoreWalk::any_statement(emitted, &mut |node| {
                        matches!(node.kind, SemanticExpressionKind::Call { .. })
                            && !KnownPureCalls::is_pure(node)
                            && !KnownPureCalls::is_pure_value_getter(node)
                    });
                    if has_effect {
                        field_values.clear();
                    } else if let SemanticStatementKind::Assign { target, value } = &emitted.kind
                        && let SemanticExpressionKind::Field {
                            is_static: false,
                            receiver: Some(owner),
                            key,
                        } = &target.kind
                        && let Some(alias_key) = ComponentMath::field_alias_key(owner, &key.name)
                    {
                        field_values.insert(alias_key, value.clone());
                    }
                } else {
                    field_values.clear();
                }
                output.push(next);
            }
            block_with(block, output)
        }

        let result = visit_block(&body, values, writes, &changed);
        if changed.get() { result } else { body }
    }

    fn field_alias_key(receiver: &SemanticExpression, field_name: &str) -> Option<String> {
        match &receiver.kind {
            SemanticExpressionKind::Parameter { index, .. } => {
                Some(format!("p:{}.{}", index, field_name))
            }
            SemanticExpressionKind::Local { id, .. } => Some(format!("l:{}.{}", id, field_name)),
            _ => None,
        }
    }

    fn try_diamond(
        statement: &StructuredStatement,
        values: &HashMap<i32, Arc<SemanticExpression>>,
        writes: &HashMap<i32, i32>,
        field_values: Option<&HashMap<String, Arc<SemanticExpression>>>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } = statement
        else {
            return None;
        };
        let single_assign = |block: &StructuredStatement| -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
            let statements = block_statements(block)?;
            if statements.len() != 1 {
                return None;
            }
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } = &statements[0]
            else {
                return None;
            };
            Some((target.clone(), value.clone()))
        };
        let (then_target, when_true) = single_assign(then)?;
        let (target, when_false) = single_assign(otherwise.as_ref()?)?;
        if !StructuralEquality::equal_expression(&then_target, &target) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty, .. } = &target.ty else {
            return None;
        };
        let call = Self::try_normalized_value(
            condition,
            &when_true,
            &when_false,
            ty,
            values,
            writes,
            &target.ty,
            evidence,
            field_values,
        )?;
        Some(semantic_stmt(
            assign_semantic(target, call, evidence),
            evidence.clone(),
        ))
    }

    /// Unity 的 `Normalize` 就是 `m > 1e-5 ? v / m : zero`。
    fn try_normalized_value(
        condition: &SemanticExpression,
        when_true: &SemanticExpression,
        when_false: &SemanticExpression,
        ty: &TypeKey,
        values: &HashMap<i32, Arc<SemanticExpression>>,
        writes: &HashMap<i32, i32>,
        result_type: &TypeConstraint,
        evidence: &EvidenceSet,
        field_values: Option<&HashMap<String, Arc<SemanticExpression>>>,
    ) -> Option<Arc<SemanticExpression>> {
        if !(ty.namespace.as_ref() == "UnityEngine"
            && matches!(ty.name.as_ref(), "Vector2" | "Vector3" | "Vector4"))
        {
            return None;
        }
        let (length, above_when_true) = Self::try_threshold(condition)?;
        let (divided, zero): (&SemanticExpression, &SemanticExpression) = if above_when_true {
            (when_true, when_false)
        } else {
            (when_false, when_true)
        };
        let (vector, divisor): (Option<SemanticExpression>, Option<SemanticExpression>) =
            match &divided.kind {
                SemanticExpressionKind::Call {
                    method: Some(m),
                    arguments,
                    ..
                } if m.name.as_ref() == "op_Division" && arguments.len() == 2 => {
                    (Some(arguments[0].clone()), Some(arguments[1].clone()))
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "/f"
                    && matches!(left.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    (Some(left.as_ref().clone()), Some(right.as_ref().clone()))
                }
                _ => (None, None),
            };
        let vector = vector?;
        let divisor = divisor.unwrap();
        if !Self::is_zero_vector(zero) || !StructuralEquality::equal_expression(&divisor, &length) {
            return None;
        }

        fn deref(
            expression: &SemanticExpression,
            values: &HashMap<i32, Arc<SemanticExpression>>,
            writes: &HashMap<i32, i32>,
            field_values: Option<&HashMap<String, Arc<SemanticExpression>>>,
        ) -> (SemanticExpression, bool) {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && writes.get(id).copied().unwrap_or(0) == 1
                && let Some(value) = values.get(id)
            {
                return ((**value).clone(), true);
            }
            if let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(owner),
                key,
            } = &expression.kind
                && let Some(field_values) = field_values
                && let Some(alias_key) = ComponentMath::field_alias_key(owner, &key.name)
                && let Some(field_value) = field_values.get(&alias_key)
            {
                return ((**field_value).clone(), true);
            }
            (expression.clone(), false)
        }

        let mut normalized_receiver = vector.clone();
        let mut is_length = false;
        let (derefed_length, _) = deref(&length, values, writes, field_values);
        match &derefed_length.kind {
            SemanticExpressionKind::Call {
                method: Some(m),
                receiver: Some(receiver),
                arguments,
                ..
            } if m.name.as_ref() == "get_magnitude" && arguments.is_empty() => {
                if StructuralEquality::equal_expression(receiver, &vector) {
                    is_length = true;
                } else {
                    let (derefed_vector, changed) = deref(&vector, values, writes, field_values);
                    if changed && StructuralEquality::equal_expression(receiver, &derefed_vector) {
                        is_length = true;
                        if matches!(vector.kind, SemanticExpressionKind::Field { .. }) {
                            normalized_receiver = derefed_vector;
                        }
                    }
                }
            }
            SemanticExpressionKind::Call {
                method: Some(m),
                arguments,
                ..
            } if m.name.as_ref() == "Distance" && arguments.len() == 2 => {
                let (derefed_vector, _) = deref(&vector, values, writes, field_values);
                if let SemanticExpressionKind::Call {
                    method: Some(sub),
                    arguments: sub_args,
                    ..
                } = &derefed_vector.kind
                    && sub.name.as_ref() == "op_Subtraction"
                    && sub_args.len() == 2
                {
                    let (left, _) = deref(&sub_args[0], values, writes, field_values);
                    let (right, _) = deref(&sub_args[1], values, writes, field_values);
                    let (from, _) = deref(&arguments[0], values, writes, field_values);
                    let (to, _) = deref(&arguments[1], values, writes, field_values);
                    is_length = StructuralEquality::equal_expression(&left, &from)
                        && StructuralEquality::equal_expression(&right, &to);
                }
            }
            _ => {}
        }

        if is_length {
            Some(call_expr(
                MethodKey::new(ty.clone(), "get_normalized"),
                "get_normalized",
                Some(Arc::new(normalized_receiver)),
                Vec::new(),
                result_type.clone(),
                evidence.clone(),
                Vec::new(),
            ))
        } else {
            None
        }
    }

    fn try_threshold(condition: &SemanticExpression) -> Option<(Arc<SemanticExpression>, bool)> {
        let mut current: &SemanticExpression = condition;
        let mut above_when_true = true;
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if operator.as_ref() != "!" {
                break;
            }
            above_when_true = !above_when_true;
            current = operand;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), ">" | "<=" | "<" | ">=")
            || !Self::is_normalize_epsilon(right)
        {
            return None;
        }
        above_when_true ^= matches!(operator.as_ref(), "<=" | "<");
        Some((left.clone(), above_when_true))
    }

    fn is_normalize_epsilon(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => (single - 1e-5f32).abs() < 1e-9f32,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(wide),
                ..
            } => (wide - 1e-5f64).abs() < 1e-9f64,
            _ => false,
        }
    }

    fn is_zero_vector(expression: &SemanticExpression) -> bool {
        (matches!(&expression.kind, SemanticExpressionKind::NewObject { members, arguments, .. } if members.is_empty()
            && arguments.iter().all(|argument| matches!(&argument.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::F32(0.0) | ConstValue::F64(0.0)))))
            || matches!(&expression.kind, SemanticExpressionKind::Field { is_static: true, key, .. } if matches!(key.name.as_ref(), "zero" | "zeroVector")))
    }
}
