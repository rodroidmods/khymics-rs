//! Port of `Khymics.Decompiler/Semantics/Vector3DotFolding.cs`.
//!
//! 把 `a.x * b.x + a.y * b.y + a.z * b.z` 收成 `Vector3.Dot(a, b)`。
//! 字段名必须是 x/y/z——这是 Vector3 布局，不是某个游戏的字段。
//!
//! NOTE(port): `HfaValuePacking::homogeneous_count`（F6）已接线；其当前实现为
//! deferred stub（返回 0），abi 非空时「三分量同型」拒绝会随之生效，待 F6 落地。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::AbiLayoutClassifier;

pub struct Vector3DotFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct Vector3DotFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

const MAX_FLATTEN_DEPTH: i32 = 24;
const MAX_FLATTEN_TERMS: usize = 64;

impl Vector3DotFolding {
    pub fn apply(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Vector3DotFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return Vector3DotFoldingResult {
                method,
                folded: 0,
            };
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut reachable: Definitions = definitions.clone();
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_statement(statement, &reachable, abi, &mut folded);
                changed |= next != *statement;
                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    reachable.insert(*id, value.clone());
                }
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if folded == 0 {
            Vector3DotFoldingResult { method, folded: 0 }
        } else {
            Vector3DotFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
        abi: Option<&dyn AbiLayoutClassifier>,
        folded: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite(value, definitions, abi, folded, false),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite(value, definitions, abi, folded, false),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite(value, definitions, abi, folded, false)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite(value, definitions, abi, folded, false),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite(condition, definitions, abi, folded, false),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::rewrite_all(arguments, definitions, abi, folded),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        expressions: &[SemanticExpression],
        definitions: &Definitions,
        abi: Option<&dyn AbiLayoutClassifier>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::<SemanticExpression>::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|expr| {
                    (*Self::rewrite(&Arc::new(expr.clone()), definitions, abi, folded, false))
                        .clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    /// `inside_wider_dot`：这个节点是一条更宽点积的子和，不折。
    fn rewrite(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        abi: Option<&dyn AbiLayoutClassifier>,
        folded: &mut i32,
        inside_wider_dot: bool,
    ) -> Arc<SemanticExpression> {
        let wider = matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "+f"))
            && (inside_wider_dot || Self::wider_dot(expression, definitions));
        let current = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite(
                        left,
                        definitions,
                        abi,
                        folded,
                        wider && Self::is_sum(left),
                    ),
                    right: Self::rewrite(
                        right,
                        definitions,
                        abi,
                        folded,
                        wider && Self::is_sum(right),
                    ),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                dispatch,
                parameter_types,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Self::rewrite(r, definitions, abi, folded, false)),
                    arguments: Self::rewrite_all(arguments, definitions, abi, folded),
                    dispatch: *dispatch,
                    parameter_types: parameter_types.clone(),
                    structure_return: structure_return.clone(),
                    inlined_accessor: *inlined_accessor,
                    inlined_field: inlined_field.clone(),
                    hidden_method_info: hidden_method_info.clone(),
                    runtime_method_stack_offset: *runtime_method_stack_offset,
                    generic_arguments_proven: *generic_arguments_proven,
                    instance_value_return: instance_value_return.clone(),
                    usage_instance: usage_instance.clone(),
                    receiver_read: *receiver_read,
                    limited_argument: *limited_argument,
                    is_fully_shared_callee: *is_fully_shared_callee,
                    shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Self::rewrite(r, definitions, abi, folded, false)),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite(operand, definitions, abi, folded, false),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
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
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::rewrite_all(arguments, definitions, abi, folded),
                    access: access.clone(),
                    is_slot_address: *is_slot_address,
                    access_width: *access_width,
                    structure_return: structure_return.clone(),
                    calls_resolved_method: *calls_resolved_method,
                    float_registers: float_registers.clone(),
                    argument_registers: argument_registers.clone(),
                    usage_method: usage_method.clone(),
                    usage_field: usage_field.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        };

        if wider {
            return current;
        }
        match Self::try_dot(&current, definitions, abi) {
            Some(dot) => {
                *folded += 1;
                dot
            }
            None => current,
        }
    }

    fn is_sum(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "+f"))
    }

    /// 和里有一对操作数的 x/y/z 乘积，同一对操作数上又有别的分量的乘积：这是更宽的点积。
    fn wider_dot(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        let mut products: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>, Arc<str>)> =
            Vec::new();
        for term in Self::flatten_sum(&Arc::new(expression.clone()), definitions) {
            let derefed = SemanticDefinitions::deref(&term, definitions);
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &derefed.kind
                && matches!(operator.as_ref(), "*" | "*f")
                && let Some(left) = Self::any_component(left, definitions)
                && let Some(right) = Self::any_component(right, definitions)
                && left.1 == right.1
            {
                products.push((left.0, right.0, left.1));
            }
        }
        products.iter().any(|vector| {
            matches!(vector.2.as_ref(), "x" | "y" | "z")
                && products.iter().any(|other| {
                    !matches!(other.2.as_ref(), "x" | "y" | "z")
                        && ((Self::same(&other.0, &vector.0) && Self::same(&other.1, &vector.1))
                            || (Self::same(&other.0, &vector.1) && Self::same(&other.1, &vector.0)))
                })
        })
    }

    fn any_component(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<str>)> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Field { key, receiver, .. } = &derefed.kind else {
            return None;
        };
        let receiver = receiver.as_ref()?;
        Some((Self::vector_root(receiver, definitions), key.name.clone()))
    }

    fn try_dot(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<Arc<SemanticExpression>> {
        let _ = abi;
        // 局部的定义可能是点积，但不要在使用点展开。
        if matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) {
            return None;
        }
        let terms = Self::flatten_sum(expression, definitions);
        if terms.len() != 3 {
            return None;
        }

        let mut left: Option<Arc<SemanticExpression>> = None;
        let mut right: Option<Arc<SemanticExpression>> = None;
        let mut ty: Option<TypeKey> = None;
        let mut components: IndexSet<String> = IndexSet::new();
        for term in &terms {
            let (first, second, name) = Self::try_product(term, definitions)?;
            if !components.insert(name.to_string()) {
                return None;
            }
            if left.is_none() {
                ty = Self::owner(&first).or_else(|| Self::owner(&second));
                left = Some(first);
                right = Some(second);
                continue;
            }
            let left_ref = left.as_ref().unwrap();
            let right_ref = right.as_ref().unwrap();
            if !(Self::same(&first, left_ref) && Self::same(&second, right_ref))
                && !(Self::same(&first, right_ref) && Self::same(&second, left_ref))
            {
                return None;
            }
        }

        let (left, right) = (left?, right?);
        if components.len() != 3
            || !components.contains("x")
            || !components.contains("y")
            || !components.contains("z")
        {
            return None;
        }

        // 两个操作数得是同一种三分量向量：一边是 Quaternion（四分量）、一边是 Vector3 时不是任何一个类型的 Dot。
        if let (Some(left_type), Some(right_type)) = (Self::owner(&left), Self::owner(&right))
            && !TypeKey::same_definition(&left_type, &right_type)
        {
            return None;
        }
        if abi.is_some()
            && let Some(measured) = &ty
            && super::hfa_value_packing::HfaValuePacking::homogeneous_count(
                &TypeConstraint::ManagedValue {
                    ty: measured.clone(),
                    evidence: expression.evidence.clone(),
                },
                abi,
            ) != 3
        {
            return None;
        }

        let owner = ty.unwrap_or_else(|| {
            TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector3")
        });
        let result_ty = if matches!(expression.ty, TypeConstraint::Float { .. }) {
            expression.ty.clone()
        } else {
            TypeConstraint::Float {
                width: 32,
                evidence: expression.evidence.clone(),
            }
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, "Dot")),
                display_name: Arc::from("Dot"),
                receiver: None,
                arguments: Arc::from(vec![(*left).clone(), (*right).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                structure_return: None,
                inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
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
            ty: result_ty,
            evidence: expression.evidence.clone(),
        }))
    }

    fn flatten_sum(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Vec<Arc<SemanticExpression>> {
        let mut terms = Vec::with_capacity(4);
        let mut visiting: IndexSet<i32> = IndexSet::new();
        Self::flatten_sum_into(expression, definitions, &mut visiting, &mut terms, 0);
        terms
    }

    fn flatten_sum_into(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        visiting: &mut IndexSet<i32>,
        terms: &mut Vec<Arc<SemanticExpression>>,
        depth: i32,
    ) {
        if terms.len() >= MAX_FLATTEN_TERMS {
            return;
        }
        if depth >= MAX_FLATTEN_DEPTH {
            terms.push(expression.clone());
            return;
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if !visiting.insert(*id) {
                terms.push(expression.clone());
                return;
            }
            if let Some(defined) = definitions.get(id) {
                let defined = defined.clone();
                Self::flatten_sum_into(&defined, definitions, visiting, terms, depth + 1);
            } else {
                terms.push(expression.clone());
            }
            visiting.shift_remove(id);
            return;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "+" | "+f")
        {
            Self::flatten_sum_into(left, definitions, visiting, terms, depth + 1);
            Self::flatten_sum_into(right, definitions, visiting, terms, depth + 1);
            return;
        }
        terms.push(expression.clone());
    }

    fn try_product(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, Arc<str>)> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &derefed.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "*" | "*f") {
            return None;
        }
        let (left_root, left_name) = Self::try_component(left, definitions)?;
        let (right_root, right_name) = Self::try_component(right, definitions)?;
        if left_name != right_name {
            return None;
        }
        Some((left_root, right_root, left_name))
    }

    fn try_component(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<str>)> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Field { key, receiver, .. } = &derefed.kind else {
            return None;
        };
        if !matches!(key.name.as_ref(), "x" | "y" | "z") {
            return None;
        }
        let receiver = receiver.as_ref()?;
        Some((Self::vector_root(receiver, definitions), key.name.clone()))
    }

    /// 只剥身份拷贝，不把 `n = v.normalized` 展开成 getter。
    fn vector_root(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        let mut seen: IndexSet<i32> = IndexSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !seen.insert(*id) {
                break;
            }
            match definitions.get(id) {
                Some(definition)
                    if matches!(
                        definition.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) =>
                {
                    current = definition.clone();
                }
                _ => break,
            }
        }
        current
    }

    fn owner(expression: &Arc<SemanticExpression>) -> Option<TypeKey> {
        match &expression.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => match &expression.kind {
                SemanticExpressionKind::Call {
                    method: Some(method),
                    ..
                } => Some(method.declaring_type.clone()),
                SemanticExpressionKind::Field { key, .. } => Some(key.declaring_type.clone()),
                _ => None,
            },
        }
    }

    fn same(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Call {
                    display_name: da,
                    receiver: ra,
                    ..
                },
                SemanticExpressionKind::Call {
                    display_name: db,
                    receiver: rb,
                    ..
                },
            ) => {
                da == db
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    receiver: ra,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    receiver: rb,
                    ..
                },
            ) => {
                ka.name == kb.name
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
            }
            // 同一个数组的同一格。
            (
                SemanticExpressionKind::ArrayElement {
                    array: aa,
                    index: ia,
                    second: None,
                    extra_indices: ea,
                },
                SemanticExpressionKind::ArrayElement {
                    array: ab,
                    index: ib,
                    second: None,
                    extra_indices: eb,
                },
            ) if ea.is_empty() && eb.is_empty() => Self::same(aa, ab) && Self::same(ia, ib),
            _ => match (&left.kind, &right.kind) {
                (
                    SemanticExpressionKind::Constant { .. },
                    SemanticExpressionKind::Constant { .. },
                ) => {
                    SemanticConstants::try_int64(left).is_some()
                        && SemanticConstants::try_int64(left) == SemanticConstants::try_int64(right)
                }
                _ => false,
            },
        }
    }
}
