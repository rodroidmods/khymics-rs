//! Port of `Khymics.Decompiler/Semantics/Vector3MagnitudeFolding.cs` (1502 lines).
//!
//! 把内联的三分量平方和开方收回 `Vector3.magnitude` / `Vector3.Distance`，
//! 没有开方的同样三路平方和收回 `sqrMagnitude`。对不上就只把 `fsqrt` 收成 `MathF.Sqrt`。
//!
//! `ApplyCore`/`TryFoldSqrt`/`TrySquares`/`TryMagnitude`/`TryDistance`/`TryFoldSquareSum` 已落地
//! （`ContainsNonPureCallOrAllocation` 走 Wave-0 `KnownPureCalls`）。
//! NOTE(port): `TryPacked`（NEON 向量乘打包）、`TryFoldPairwiseAdd`、`TryFoldVectorEquality`、
//! `TryPackedAdjacentSquare` 尚未落地，按不匹配处理。
//! `IMethodDeclarationLookup` 是 Wave 0 `OperatorDeclarations.cs` 的接口，未落地，
//! 这里按其 C# 签名本地定义（lead 落地 Wave 0 后改引）。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

pub struct Vector3MagnitudeFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// NOTE(port): Wave 0 `OperatorDeclarations.IMethodDeclarationLookup` 本地镜像；
/// metadata 里某个类型自己声明了某个方法（静态与否、形参按浮点/整数宽度、值类型命名空间+名字，null 表示宿主）。
pub trait IMethodDeclarationLookup {
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool;
}

pub struct Vector3MagnitudeFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

const MATH_F_ASSEMBLY: &str = "mscorlib.dll";

impl Vector3MagnitudeFolding {
    pub fn apply(
        method: SemanticMethod,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Vector3MagnitudeFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return Vector3MagnitudeFoldingResult {
                method,
                folded: 0,
            };
        }
        Self::apply_core(method, methods)
    }

    fn apply_core(
        method: SemanticMethod,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Vector3MagnitudeFoldingResult {
        // 绝不穿过含非纯调用/构造的局部定义展开：仅保留无副作用定义与已知纯数学运算。
        let raw_definitions = SemanticDefinitions::collect(&method);
        let definitions: Definitions = raw_definitions
            .into_iter()
            .filter(|(_, value)| !Self::contains_non_pure_call_or_allocation(value))
            .collect();
        // 仍有高 lane 读取的打包 SIMD 局部：不可在 lane 拆分前把整颗赋值折成单 lane 的 magnitude。
        let mut high_lane_locals: IndexSet<i32> = IndexSet::new();
        for expr in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expr.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if !SemanticConstants::try_int64(&arguments[1]).is_some_and(|lane| lane == 0))
            {
                if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                    high_lane_locals.insert(*id);
                }
            }
        }
        if !high_lane_locals.is_empty() {
            let mut queue: Vec<i32> = high_lane_locals.iter().copied().collect();
            let mut head = 0;
            while head < queue.len() {
                let id = queue[head];
                head += 1;
                let Some(def) = definitions.get(&id) else {
                    continue;
                };
                for child in SemanticExpressionWalk::all(Some(def)) {
                    if let SemanticExpressionKind::Local { id: child_id, .. } = &child.kind
                        && high_lane_locals.insert(*child_id)
                    {
                        queue.push(*child_id);
                    }
                }
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if high_lane_locals.contains(id))
                {
                    statements.push(statement.clone());
                    continue;
                }
                let next = Self::rewrite_statement(statement, &definitions, methods, &mut folded);
                changed |= next != *statement;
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
            Vector3MagnitudeFoldingResult { method, folded: 0 }
        } else {
            Vector3MagnitudeFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn contains_non_pure_call_or_allocation(expression: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. } => {
                    !super::known_pure_calls::KnownPureCalls::is_pure(node)
                        && !super::known_pure_calls::KnownPureCalls::is_pure_value_getter(node)
                }
                SemanticExpressionKind::NewObject { .. } => {
                    !super::known_pure_calls::KnownPureCalls::is_pure_new_object(node)
                }
                SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("call."),
                _ => false,
            })
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
        methods: Option<&dyn IMethodDeclarationLookup>,
        folded: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite(value, definitions, methods, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite(value, definitions, methods, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite(value, definitions, methods, folded)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite(value, definitions, methods, folded),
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
                    condition: Self::rewrite(condition, definitions, methods, folded),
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
                    arguments: Self::rewrite_all(arguments, definitions, methods, folded),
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
        methods: Option<&dyn IMethodDeclarationLookup>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::<SemanticExpression>::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|expr| {
                    (*Self::rewrite(&Arc::new(expr.clone()), definitions, methods, folded)).clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_lambda(
        body: &[SemanticStatement],
        definitions: &Definitions,
        methods: Option<&dyn IMethodDeclarationLookup>,
        folded: &mut i32,
    ) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return Arc::from(Vec::<SemanticStatement>::new());
        }
        Arc::from(
            body.iter()
                .map(|stmt| Self::rewrite_statement(stmt, definitions, methods, folded))
                .collect::<Vec<_>>(),
        )
    }

    /// `Distance(a, b)` 本游戏 metadata 里有就写它；没有时它的定义体 `(a - b).magnitude`
    /// 用到的减法运算符和 magnitude 取值器都有就写那个；都没有就不收。查不了 metadata 时照旧。
    fn distance_call(
        owner: &TypeKey,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let single = TypeConstraint::Float {
            width: 32,
            evidence: evidence.clone(),
        };
        let declares = |name: &str, is_static: bool, params: &[Option<TypeConstraint>]| {
            methods.is_none_or(|m| m.declares_method(owner, name, is_static, params))
        };
        if declares("Distance", true, &[None, None]) {
            return Some(Self::make_call(
                owner,
                "Distance",
                None,
                vec![left.clone(), right.clone()],
                single,
                evidence,
            ));
        }
        if !declares("op_Subtraction", true, &[None, None])
            || !declares("get_magnitude", false, &[])
        {
            return None;
        }
        let vector = TypeConstraint::ManagedValue {
            ty: owner.clone(),
            evidence: evidence.clone(),
        };
        let difference = Self::make_call(
            owner,
            "op_Subtraction",
            None,
            vec![left.clone(), right.clone()],
            vector.clone(),
            evidence,
        );
        // op_Subtraction 的形参类型是 (vector, vector)。
        let difference =
            Self::with_parameter_types(difference, vec![vector.clone(), vector.clone()]);
        Some(Self::make_call(
            owner,
            "get_magnitude",
            Some(difference),
            Vec::new(),
            single,
            evidence,
        ))
    }

    /// 收成属性（magnitude / sqrMagnitude）要本游戏 metadata 里有那个取值器；查不了 metadata 时照旧。
    fn declares_getter(
        owner: &TypeKey,
        getter: &str,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> bool {
        methods.is_none_or(|m| m.declares_method(owner, getter, false, &[]))
    }

    fn make_call(
        owner: &TypeKey,
        name: &str,
        receiver: Option<Arc<SemanticExpression>>,
        arguments: Vec<Arc<SemanticExpression>>,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner.clone(), name)),
                display_name: Arc::from(name),
                receiver,
                arguments: Arc::from(
                    arguments
                        .into_iter()
                        .map(|arg| (*arg).clone())
                        .collect::<Vec<_>>(),
                ),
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
            ty,
            evidence: evidence.clone(),
        })
    }

    fn with_parameter_types(
        call: Arc<SemanticExpression>,
        parameter_types: Vec<TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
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
            ..
        } = &call.kind
        else {
            return call;
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: Arc::from(parameter_types),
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
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    fn expected_components(type_name: &str) -> Option<&'static [&'static str]> {
        match type_name {
            "Vector2" => Some(&["x", "y"]),
            "Vector3" => Some(&["x", "y", "z"]),
            "Vector4" => Some(&["x", "y", "z", "w"]),
            _ => None,
        }
    }

    fn is_numeric_zero(value: &ConstValue) -> bool {
        matches!(value, ConstValue::Null) || value.is_zero()
    }

    fn is_add(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        Self::is_binary(expression, &["+", "add", "fadd", "+f"])
    }

    fn is_mul(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        Self::is_binary(expression, &["*", "mul", "fmul", "*f"])
    }

    fn is_sub(
        expression: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        Self::is_binary(expression, &["-", "sub", "fsub", "-f"])
    }

    fn rewrite(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        methods: Option<&dyn IMethodDeclarationLookup>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        // x²+y²(+z²+w²) < kEpsilon² 是 operator==，不是距离。
        if let Some(equality) = Self::try_fold_vector_equality(expression, definitions) {
            *folded += 1;
            return equality;
        }
        if let Some(folded_sqrt) = Self::try_fold_sqrt(expression, definitions, methods) {
            *folded += 1;
            return folded_sqrt;
        }
        if let Some(folded_add) = Self::try_fold_pairwise_add(expression, definitions) {
            *folded += 1;
            return folded_add;
        }
        if let Some(squares) = Self::try_fold_square_sum(expression, definitions, methods) {
            *folded += 1;
            return squares;
        }
        match &expression.kind {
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
                        .map(|r| Self::rewrite(r, definitions, methods, folded)),
                    arguments: Self::rewrite_all(arguments, definitions, methods, folded),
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
                        .map(|r| Self::rewrite(r, definitions, methods, folded)),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite(left, definitions, methods, folded),
                    right: Self::rewrite(right, definitions, methods, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite(operand, definitions, methods, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Self::rewrite_all(arguments, definitions, methods, folded),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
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
                    arguments: Self::rewrite_all(arguments, definitions, methods, folded),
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
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite(array, definitions, methods, folded),
                    index: Self::rewrite(index, definitions, methods, folded),
                    second: second
                        .as_ref()
                        .map(|s| Self::rewrite(s, definitions, methods, folded)),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Lambda {
                    delegate_type: delegate_type.clone(),
                    parameters: parameters.clone(),
                    body: Self::rewrite_lambda(body, definitions, methods, folded),
                    graph: graph.clone(),
                    type_parameters: type_parameters.clone(),
                    structured_body: structured_body.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        }
    }

    /// 把内联的三分量平方和开方收回 magnitude / Distance；对不上就只把 fsqrt 收成 MathF.Sqrt。
    /// NOTE(port): TryPacked（NEON 向量乘打包形状）未落地，按 None 处理。
    fn try_fold_sqrt(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let (mut argument, mut ty, evidence): (
            Arc<SemanticExpression>,
            TypeConstraint,
            EvidenceSet,
        ) = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.fsqrt" && arguments.len() == 1 => (
                Arc::new(arguments[0].clone()),
                expression.ty.clone(),
                expression.evidence.clone(),
            ),
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if display_name.as_ref() == "Sqrt"
                && arguments.len() == 1
                && Self::is_sqrt_callee(expression) =>
            {
                (
                    Arc::new(arguments[0].clone()),
                    expression.ty.clone(),
                    expression.evidence.clone(),
                )
            }
            _ => return None,
        };
        argument = SemanticDefinitions::deref(&argument, definitions);
        if !matches!(&ty, TypeConstraint::Float { width, .. } if *width <= 32) {
            ty = TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            };
        }
        let mut addends: Vec<Arc<SemanticExpression>> = Vec::new();
        Self::collect_addends(&argument, &mut addends, definitions);
        if let Some(terms) = Self::try_squares(&addends, definitions) {
            if let Some(recovered) = Self::try_vector(&terms, definitions, methods) {
                return Some(recovered);
            }
            return Some(Self::math_sqrt(
                &Self::sum(&addends, &ty, &evidence),
                &ty,
                &evidence,
            ));
        }
        if Self::contains_pairwise_add(&argument) {
            return Some(Self::math_sqrt(
                &Self::sum(&addends, &ty, &evidence),
                &ty,
                &evidence,
            ));
        }
        if matches!(
            expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) {
            return Some(Self::math_sqrt(&argument, &ty, &evidence));
        }
        None
    }

    /// C# `TryFoldPairwiseAdd`（725–762）：`arm64.faddp` 把成对加法收成和。
    fn try_fold_pairwise_add(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.faddp")
        {
            return None;
        }
        let mut addends: Vec<Arc<SemanticExpression>> = Vec::new();
        Self::collect_addends(expression, &mut addends, definitions);
        let ty = if matches!(&expression.ty, TypeConstraint::Float { .. }) {
            expression.ty.clone()
        } else {
            TypeConstraint::Float {
                width: 32,
                evidence: expression.evidence.clone(),
            }
        };
        let result_width = match &ty {
            TypeConstraint::Float { width, .. } => *width,
            _ => 32,
        };
        if addends.is_empty()
            || (addends.len() == 1
                && matches!(&addends[0].kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "insert.compound_part" || name.as_ref() == "arm64.faddp"))
            || addends
                .iter()
                .any(|addend| Self::is_aggregate_addend(addend, result_width))
        {
            return None;
        }
        if addends.len() == 1 {
            Some(addends[0].clone())
        } else {
            Some(Self::sum(&addends, &ty, &expression.evidence))
        }
    }

    /// C# `IsAggregateAddend`（1058–1063）：操作数还停在整颗值类型、构造或更宽打包向量上时
    /// 不能把 `faddp` 消成单个操作数。
    fn is_aggregate_addend(expression: &SemanticExpression, result_width: i32) -> bool {
        if matches!(&expression.kind, SemanticExpressionKind::NewObject { .. }) {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && name.as_ref() == "insert.compound_part"
        {
            return true;
        }
        matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
            || matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width > result_width)
    }

    /// C# `TryFoldVectorEquality`（766–806）：`sqrMagnitude < kEpsilon²` 收回 `==`/`!=`。
    fn try_fold_vector_equality(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
            return None;
        }
        let sum_on_left = Self::is_equality_epsilon(right, definitions);
        let epsilon_on_left = Self::is_equality_epsilon(left, definitions);
        if sum_on_left == epsilon_on_left {
            return None;
        }
        let sum = if sum_on_left { left } else { right };
        let mut less = matches!(operator.as_ref(), "<" | "<=");
        if !sum_on_left {
            less = !less;
        }
        let (cmp_left, cmp_right) = Self::try_equality_vectors(sum, definitions)?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if less { "==" } else { "!=" }),
                left: cmp_left,
                right: cmp_right,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    /// C# `IsEqualityEpsilon`（809–838）：阈值逐位等于 float32 上算出的 `kEpsilon * kEpsilon`。
    fn is_equality_epsilon(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let mut current = SemanticDefinitions::deref(expression, definitions);
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "float_convert" | "int_convert" | "uint_convert" | "cast" | "as" | "conv"
                    ) =>
                {
                    current = SemanticDefinitions::deref(operand, definitions);
                }
                _ => break,
            }
        }
        let SemanticExpressionKind::Constant { value: raw, .. } = &current.kind else {
            return false;
        };
        let k_epsilon: f32 = 1e-5;
        let epsilon_squared = (k_epsilon * k_epsilon) as f32;
        match raw {
            ConstValue::F32(real) => *real == epsilon_squared,
            ConstValue::F64(real) => *real as f32 == epsilon_squared,
            _ => false,
        }
    }

    /// C# `TryEqualityVectors`（840–930）。
    fn try_equality_vectors(
        sum: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let deref_sum = SemanticDefinitions::deref(sum, definitions);
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(receiver),
            ..
        } = &deref_sum.kind
            && display_name.as_ref() == "get_sqrMagnitude"
            && let TypeConstraint::ManagedValue { ty: squared, .. } = &receiver.ty
            && Self::expected_components(&squared.name).is_some()
        {
            let deref_receiver = SemanticDefinitions::deref(receiver, definitions);
            if let SemanticExpressionKind::Call {
                receiver: None,
                method: Some(method),
                arguments,
                ..
            } = &deref_receiver.kind
                && method.name.as_ref() == "op_Subtraction"
                && TypeKey::same_definition(&method.declaring_type, squared)
                && arguments.len() == 2
            {
                return Some((
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                ));
            }
            return Some((
                receiver.clone(),
                Arc::new(Self::zero(squared.clone(), &receiver.evidence)),
            ));
        }

        let mut addends: Vec<Arc<SemanticExpression>> = Vec::new();
        Self::collect_addends(sum, &mut addends, definitions);
        if !(2..=4).contains(&addends.len()) {
            return None;
        }

        let mut parts: Vec<(
            Arc<str>,
            Arc<SemanticExpression>,
            Option<Arc<SemanticExpression>>,
            TypeKey,
        )> = Vec::new();
        for addend in &addends {
            let root = Self::try_square(addend)?;
            let deref_root = SemanticDefinitions::deref(&root, definitions);
            let (name, left, right, ty) =
                Self::try_equality_component(&deref_root, definitions)?;
            parts.push((name, left, right, ty));
        }

        let declaring = parts[0].3.clone();
        let expected = Self::expected_components(&declaring.name)?;
        if parts
            .iter()
            .any(|part| !TypeKey::same_definition(&part.3, &declaring))
            || parts.len() != expected.len()
        {
            return None;
        }
        let names: IndexSet<&str> = parts.iter().map(|part| part.0.as_ref()).collect();
        if names.len() != expected.len()
            || expected
                .iter()
                .any(|name| parts.iter().all(|part| part.0.as_ref() != *name))
        {
            return None;
        }
        if !Self::same_receiver(parts.iter().map(|part| &part.1), definitions) {
            return None;
        }
        let compared: Vec<&(Arc<str>, Arc<SemanticExpression>, Option<Arc<SemanticExpression>>, TypeKey)> =
            parts.iter().filter(|part| part.2.is_some()).collect();
        if !compared.is_empty()
            && (compared.len() != parts.len()
                || !Self::same_receiver(
                    compared
                        .iter()
                        .filter_map(|part| part.2.as_ref()),
                    definitions,
                ))
        {
            return None;
        }
        let left = parts[0].1.clone();
        let right = if compared.is_empty() {
            Arc::new(Self::zero(declaring, &left.evidence))
        } else {
            compared[0].2.clone()?
        };
        Some((left, right))
    }

    /// C# `TryEqualityComponent`（930–973）。
    fn try_equality_component(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(
        Arc<str>,
        Arc<SemanticExpression>,
        Option<Arc<SemanticExpression>>,
        TypeKey,
    )> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if matches!(&current.kind, SemanticExpressionKind::Field { .. })
            && let Some((name, left, ty)) = Self::try_vector_component(&current)
        {
            return Some((name, left, None, ty));
        }
        let (sub_left, sub_right) = Self::is_sub(&current)?;
        let sub_left = SemanticDefinitions::deref(&sub_left, definitions);
        let sub_right = SemanticDefinitions::deref(&sub_right, definitions);
        if Self::is_float_zero(&sub_right, definitions)
            && let Some((name, left, ty)) = Self::try_vector_component(&sub_left)
        {
            return Some((name, left, None, ty));
        }
        if matches!(&sub_left.kind, SemanticExpressionKind::Field { .. })
            && matches!(&sub_right.kind, SemanticExpressionKind::Field { .. })
            && let Some((name, left, ty)) = Self::try_vector_component(&sub_left)
            && let Some((other_name, right, other_type)) =
                Self::try_vector_component(&sub_right)
            && name == other_name
            && TypeKey::same_definition(&ty, &other_type)
        {
            return Some((name, left, Some(right), ty));
        }
        None
    }

    /// C# `TryVectorComponent`（975–985）。
    fn try_vector_component(
        field: &Arc<SemanticExpression>,
    ) -> Option<(Arc<str>, Arc<SemanticExpression>, TypeKey)> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &field.kind
        else {
            return None;
        };
        if !matches!(key.name.as_ref(), "x" | "y" | "z" | "w") {
            return None;
        }
        Some((key.name.clone(), receiver.clone(), key.declaring_type.clone()))
    }

    /// C# `IsFloatZero`（1010–1022）。
    fn is_float_zero(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let mut current = SemanticDefinitions::deref(expression, definitions);
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "float_convert"
                            | "int_convert"
                            | "uint_convert"
                            | "cast"
                            | "as"
                            | "conv"
                            | "+"
                    ) =>
                {
                    current = SemanticDefinitions::deref(operand, definitions);
                }
                _ => break,
            }
        }
        matches!(&current.kind, SemanticExpressionKind::Constant { value, .. }
            if Self::is_numeric_zero(value))
    }

    /// C# `Zero`（1000–1008）：`Vector*.zero` 静态字段。
    fn zero(ty: TypeKey, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: FieldKey::new(ty.clone(), "zero"),
                receiver: None,
                is_static: true,
            },
            ty: TypeConstraint::ManagedValue {
                ty,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    /// C# `TryPackedAdjacentSquare`（1301–1337）：NEON 把相邻两个 float 打进一个 64 位
    /// 寄存器再一起平方，`load.compound_part(x², 1)` 是相邻分量 y²。
    fn try_packed_adjacent_square(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
            return None;
        }
        if SemanticConstants::try_int64(&arguments[1]) != Some(1) {
            return None;
        }
        let inner = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        let root = Self::try_square(&inner)?;
        let root = SemanticDefinitions::deref(&root, definitions);
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(_),
            is_static,
        } = &root.kind
        else {
            return None;
        };
        if !Self::is_component(&key.name) {
            return None;
        }
        let next = Self::next_component(&key.name)?;
        let mut new_key = key.clone();
        new_key.name = Arc::from(next);
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: new_key,
                receiver: match &root.kind {
                    SemanticExpressionKind::Field { receiver, .. } => receiver.clone(),
                    _ => None,
                },
                is_static: *is_static,
            },
            ty: root.ty.clone(),
            evidence: root.evidence.clone(),
        }))
    }

    /// C# `NextComponent`（1339–1348）。
    fn next_component(name: &str) -> Option<&'static str> {
        match name {
            "x" => Some("y"),
            "y" => Some("z"),
            "z" => Some("w"),
            _ => None,
        }
    }

    fn contains_pairwise_add(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "arm64.faddp" =>
            {
                true
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::contains_pairwise_add(left) || Self::contains_pairwise_add(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::contains_pairwise_add(operand),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                receiver.as_ref().is_some_and(Self::contains_pairwise_add)
                    || arguments
                        .iter()
                        .any(|a| Self::contains_pairwise_add(&Arc::new(a.clone())))
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|a| Self::contains_pairwise_add(&Arc::new(a.clone()))),
            _ => false,
        }
    }

    fn sum(
        terms: &[Arc<SemanticExpression>],
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let mut result = terms[0].clone();
        for term in terms.iter().skip(1) {
            result = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+f"),
                    left: result,
                    right: term.clone(),
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            });
        }
        result
    }

    fn is_sqrt_callee(call: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return false;
        };
        match method.as_ref().map(|m| m.declaring_type.name.as_ref()) {
            None => true,
            Some("MathF" | "Math" | "Mathf") => true,
            Some(_) => false,
        }
    }

    fn math_sqrt(
        argument: &Arc<SemanticExpression>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Self::make_call(
            &TypeKey::new(MATH_F_ASSEMBLY, "System", "MathF"),
            "Sqrt",
            None,
            vec![argument.clone()],
            ty.clone(),
            evidence,
        )
    }

    fn collect_addends(
        expression: &Arc<SemanticExpression>,
        terms: &mut Vec<Arc<SemanticExpression>>,
        definitions: &Definitions,
    ) {
        let mut expanding: IndexSet<i32> = IndexSet::new();
        Self::collect_addends_inner(expression, terms, definitions, &mut expanding, 0);
    }

    fn collect_addends_inner(
        expression: &Arc<SemanticExpression>,
        terms: &mut Vec<Arc<SemanticExpression>>,
        definitions: &Definitions,
        expanding: &mut IndexSet<i32>,
        depth: i32,
    ) {
        // v = v + t：Deref 停在加法，左操作数还是 v，再展开就绕回去。
        if depth > 64 {
            if !Self::contains_same(terms, expression) {
                terms.push(expression.clone());
            }
            return;
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            if !expanding.insert(*id) {
                if !Self::contains_same(terms, expression) {
                    terms.push(expression.clone());
                }
                return;
            }
            let derefed = SemanticDefinitions::deref(expression, definitions);
            Self::collect_addends_inner(&derefed, terms, definitions, expanding, depth + 1);
            expanding.shift_remove(id);
            return;
        }
        let derefed = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Unary { operator, operand } = &derefed.kind
            && matches!(
                operator.as_ref(),
                "float_convert" | "int_convert" | "uint_convert" | "cast" | "as" | "conv"
            )
        {
            Self::collect_addends_inner(operand, terms, definitions, expanding, depth + 1);
            return;
        }
        if let Some((left, right)) = Self::is_add(&derefed) {
            Self::collect_addends_inner(&left, terms, definitions, expanding, depth + 1);
            Self::collect_addends_inner(&right, terms, definitions, expanding, depth + 1);
            return;
        }
        if let Some(inserted) = Self::try_inserted_lane_values(&derefed) {
            for lane in inserted {
                // NEON 常把已经加过的 z² 再插进向量再水平加。源码没有两次 z²。
                if Self::contains_same(terms, &lane) {
                    continue;
                }
                Self::collect_addends_inner(&lane, terms, definitions, expanding, depth + 1);
            }
            return;
        }
        // 两路平方被收成 new Vector2(x², y²) 之后，fsqrt / faddp 仍是标量：水平相加。
        if let SemanticExpressionKind::NewObject { arguments, .. } = &derefed.kind
            && matches!(arguments.len(), 2 | 3 | 4)
        {
            for argument in arguments.iter() {
                Self::collect_addends_inner(
                    &Arc::new(argument.clone()),
                    terms,
                    definitions,
                    expanding,
                    depth + 1,
                );
            }
            return;
        }
        // ARM64 把 x² 与 z² 打进同一个 2s 向量，再用 faddp 水平相加。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &derefed.kind
            && name.as_ref() == "arm64.faddp"
        {
            if arguments.len() == 1 {
                let operand =
                    SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
                if let SemanticExpressionKind::NewObject {
                    arguments: inner, ..
                } = &operand.kind
                    && inner.len() >= 3
                {
                    Self::collect_addends_inner(
                        &Arc::new(inner[0].clone()),
                        terms,
                        definitions,
                        expanding,
                        depth + 1,
                    );
                    Self::collect_addends_inner(
                        &Arc::new(inner[1].clone()),
                        terms,
                        definitions,
                        expanding,
                        depth + 1,
                    );
                    return;
                }
            }
            for argument in arguments.iter() {
                Self::collect_addends_inner(
                    &Arc::new(argument.clone()),
                    terms,
                    definitions,
                    expanding,
                    depth + 1,
                );
            }
            return;
        }
        if !Self::contains_same(terms, &derefed) {
            terms.push(derefed);
        }
    }

    fn contains_same(
        terms: &[Arc<SemanticExpression>],
        candidate: &Arc<SemanticExpression>,
    ) -> bool {
        // Default / 占位平方可以出现两次（缺的 y² 和 z²），不能并成一项。
        if Self::is_placeholder_tree(candidate) {
            return false;
        }
        terms
            .iter()
            .any(|term| !Self::is_placeholder_tree(term) && Self::same(term, candidate))
    }

    fn is_placeholder_tree(expression: &Arc<SemanticExpression>) -> bool {
        Self::is_placeholder(expression)
            || matches!(&expression.kind, SemanticExpressionKind::Binary { left, right, .. }
                if Self::is_placeholder_tree(left) && Self::is_placeholder_tree(right))
    }

    /// `faddp(insert(insert(v, 0, x²), 1, y²))` 就是两路平方相加。底座寄存器是旧值，不要算进去。
    fn try_inserted_lane_values(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        let mut found: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut current = expression.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            else {
                break;
            };
            if name.as_ref() != "insert.compound_part" || arguments.len() != 3 {
                break;
            }
            let Some(index) = SemanticConstants::try_int64(&arguments[1]).filter(|i| *i >= 0)
            else {
                break;
            };
            found.insert(index as i32, Arc::new(arguments[2].clone()));
            current = Arc::new(arguments[0].clone());
        }
        if found.is_empty() {
            return None;
        }
        let mut lanes: Vec<(i32, Arc<SemanticExpression>)> = found.into_iter().collect();
        lanes.sort_by_key(|(index, _)| *index);
        Some(lanes.into_iter().map(|(_, value)| value).collect())
    }

    fn try_squares(
        terms: &[Arc<SemanticExpression>],
        _definitions: &Definitions,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        if !matches!(terms.len(), 2 | 3) {
            return None;
        }
        let mut roots: Vec<Arc<SemanticExpression>> = Vec::new();
        for term in terms {
            if let Some(root) = Self::try_square(term) {
                roots.push(root);
                continue;
            }
            if let Some(adjacent) = Self::try_packed_adjacent_square(term, _definitions) {
                roots.push(adjacent);
                continue;
            }
            return None;
        }
        Some(roots)
    }

    fn try_square(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "float_convert" | "int_convert" | "uint_convert" | "cast" | "as" | "conv"
                    ) =>
                {
                    current = operand.clone();
                }
                _ => break,
            }
        }
        let (left, right) = Self::is_mul(&current)?;
        if Self::same(&left, &right) {
            Some(left)
        } else {
            None
        }
    }

    /// 没有 `fsqrt` 的三分量平方和就是 `sqrMagnitude`。
    fn try_fold_square_sum(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        Self::is_add(expression)?;
        let mut addends: Vec<Arc<SemanticExpression>> = Vec::new();
        Self::collect_addends(expression, &mut addends, definitions);
        let terms = Self::try_squares(&addends, definitions)?;
        let magnitude = Self::try_magnitude(&terms, definitions, methods)?;
        let SemanticExpressionKind::Call {
            method: Some(key),
            display_name,
            ..
        } = &magnitude.kind
        else {
            return None;
        };
        if display_name.as_ref() != "get_magnitude"
            || !Self::declares_getter(&key.declaring_type, "get_sqrMagnitude", methods)
        {
            return None;
        }
        let mut new_key = key.clone();
        new_key.name = Arc::from("get_sqrMagnitude");
        Some(with_call_method_and_name(
            &magnitude,
            new_key,
            "get_sqrMagnitude",
        ))
    }

    fn try_vector(
        terms: &[Arc<SemanticExpression>],
        definitions: &Definitions,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        Self::try_magnitude(terms, definitions, methods)
            .or_else(|| Self::try_distance(terms, definitions, methods))
    }

    fn try_magnitude(
        terms: &[Arc<SemanticExpression>],
        definitions: &Definitions,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut fields: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut placeholders: i32 = 0;
        for term in terms {
            let current = SemanticDefinitions::deref(term, definitions);
            if Self::is_placeholder(&current) {
                placeholders += 1;
                continue;
            }
            if matches!(&current.kind, SemanticExpressionKind::Field { key, .. } if Self::is_component(&key.name))
            {
                fields.push(current);
                continue;
            }
            if let Some(adjacent) = Self::try_packed_adjacent_square(&current, definitions) {
                fields.push(adjacent);
                continue;
            }
            return None;
        }
        if fields.is_empty() || placeholders as usize + fields.len() != terms.len() {
            return None;
        }
        let (receiver, ty) = Self::try_components(&fields, definitions, placeholders)?;
        if !Self::declares_getter(&ty, "get_magnitude", methods) {
            return None;
        }
        Some(Self::make_call(
            &ty,
            "get_magnitude",
            Some(receiver),
            Vec::new(),
            fields[0].ty.clone(),
            &fields[0].evidence.clone(),
        ))
    }

    fn try_distance(
        terms: &[Arc<SemanticExpression>],
        definitions: &Definitions,
        methods: Option<&dyn IMethodDeclarationLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut parts: Vec<(Arc<str>, Arc<SemanticExpression>, Arc<SemanticExpression>)> =
            Vec::new();
        let mut ty: Option<TypeKey> = None;
        let mut sample: Option<Arc<SemanticExpression>> = None;
        let mut placeholders = 0;
        for term in terms {
            let current = SemanticDefinitions::deref(term, definitions);
            if Self::is_placeholder(&current) {
                placeholders += 1;
                continue;
            }
            let (left_arc, right_arc) = Self::is_sub(&current)?;
            let left = SemanticDefinitions::deref(&left_arc, definitions);
            let right = SemanticDefinitions::deref(&right_arc, definitions);
            if let (
                SemanticExpressionKind::Field {
                    key: lk,
                    receiver: Some(lr),
                    ..
                },
                SemanticExpressionKind::Field {
                    key: rk,
                    receiver: Some(rr),
                    ..
                },
            ) = (&left.kind, &right.kind)
                && Self::is_component(&lk.name)
                && lk.name == rk.name
            {
                ty.get_or_insert_with(|| lk.declaring_type.clone());
                sample.get_or_insert_with(|| left.clone());
                parts.push((lk.name.clone(), lr.clone(), rr.clone()));
                continue;
            }
            if let (Some(left_type), Some(right_type)) = (
                Self::is_vector_value(&left, definitions),
                Self::is_vector_value(&right, definitions),
            ) && TypeKey::same_definition(&left_type, &right_type)
            {
                ty.get_or_insert_with(|| left_type.clone());
                sample.get_or_insert_with(|| left.clone());
                parts.push((Arc::from("x"), left.clone(), right.clone()));
                continue;
            }
            return None;
        }
        let ty = ty?;
        let sample = sample?;
        if parts.is_empty()
            || placeholders + parts.len() != terms.len()
            || !Self::same_receiver(parts.iter().map(|part| &part.1), definitions)
            || !Self::same_receiver(parts.iter().map(|part| &part.2), definitions)
            || !Self::is_component_set(
                &parts.iter().map(|part| part.0.clone()).collect::<Vec<_>>(),
                parts.len() + placeholders,
            )
        {
            return None;
        }
        if !Self::has_exactly_components(&ty, parts.len() + placeholders) {
            return None;
        }
        Self::distance_call(
            &ty,
            &parts[0].1,
            &parts[0].2,
            &sample.evidence.clone(),
            methods,
        )
    }

    fn is_vector_value(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let TypeConstraint::ManagedValue { ty, .. } = &current.ty
            && matches!(ty.name.as_ref(), "Vector2" | "Vector3" | "Vector4")
        {
            return Some(ty.clone());
        }
        if matches!(&current.kind, SemanticExpressionKind::Call { display_name, .. }
            if matches!(display_name.as_ref(), "get_position" | "get_localPosition"))
        {
            return Some(match &current.ty {
                TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                _ => TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector3"),
            });
        }
        None
    }

    fn try_components(
        fields: &[Arc<SemanticExpression>],
        definitions: &Definitions,
        placeholders: i32,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let SemanticExpressionKind::Field {
            key: first_key,
            receiver: Some(first_receiver),
            ..
        } = &fields[0].kind
        else {
            return None;
        };
        let receiver = Self::normalize_receiver(first_receiver, definitions);
        let owner = first_key.declaring_type.clone();
        let receivers: Vec<Arc<SemanticExpression>> = fields
            .iter()
            .filter_map(|field| match &field.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(r), ..
                } => Some(r.clone()),
                _ => None,
            })
            .collect();
        if receivers.len() != fields.len()
            || !Self::same_receiver(receivers.iter(), definitions)
            || !fields.iter().all(|field| match &field.kind {
                SemanticExpressionKind::Field { key, .. } => {
                    TypeKey::same_definition(&key.declaring_type, &owner)
                }
                _ => false,
            })
            || !Self::is_component_set(
                &fields
                    .iter()
                    .filter_map(|field| match &field.kind {
                        SemanticExpressionKind::Field { key, .. } => Some(key.name.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>(),
                fields.len() + placeholders as usize,
            )
            || !Self::has_exactly_components(&owner, fields.len() + placeholders as usize)
        {
            return None;
        }
        Some((receiver, owner))
    }

    /// 平方和的项数就是宿主向量的全部分量。
    fn has_exactly_components(owner: &TypeKey, count: usize) -> bool {
        owner.namespace.as_ref() == "UnityEngine"
            && Self::expected_components(&owner.name)
                .is_some_and(|components| components.len() == count)
    }

    fn is_component_set(names: &[Arc<str>], count: usize) -> bool {
        let set: IndexSet<&str> = names.iter().map(|name| name.as_ref()).collect();
        if set.iter().any(|name| !Self::is_component(*name)) {
            return false;
        }
        // 只有 {x,z} 是 XZ 平面 hypot，不是 Vector3.Distance。
        if set.contains("z") && !set.contains("y") {
            return false;
        }
        count == 3 && set.iter().all(|name| matches!(*name, "x" | "y" | "z")) && set.contains("x")
    }

    fn is_component(name: &str) -> bool {
        matches!(name, "x" | "y" | "z")
    }

    fn same_receiver<'a>(
        receivers: impl Iterator<Item = &'a Arc<SemanticExpression>>,
        definitions: &Definitions,
    ) -> bool {
        let mut first: Option<Arc<SemanticExpression>> = None;
        for receiver in receivers {
            let current = Self::normalize_receiver(receiver, definitions);
            match &first {
                None => first = Some(current),
                Some(first) => {
                    if !Self::equivalent(first, &current, definitions) {
                        return false;
                    }
                }
            }
        }
        first.is_some()
    }

    fn normalize_receiver(
        receiver: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let current = SemanticDefinitions::deref(receiver, definitions);
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(nested),
            is_static,
        } = &current.kind
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(Self::normalize_receiver(nested, definitions)),
                    is_static: *is_static,
                },
                ty: current.ty.clone(),
                evidence: current.evidence.clone(),
            });
        }
        current
    }

    fn equivalent(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        if Self::same(left, right) {
            return true;
        }
        Self::same(
            &Self::normalize_receiver(left, definitions),
            &Self::normalize_receiver(right, definitions),
        )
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
                ka.name == kb.name
                    && sa == sb
                    && match (ra, rb) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same(a, b),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Binary {
                    operator: oa,
                    left: la,
                    right: ra,
                },
                SemanticExpressionKind::Binary {
                    operator: ob,
                    left: lb,
                    right: rb,
                },
            ) => oa == ob && Self::same(la, lb) && Self::same(ra, rb),
            (
                SemanticExpressionKind::RuntimeIntrinsic { name: na, .. },
                SemanticExpressionKind::RuntimeIntrinsic { name: nb, .. },
            ) => na.as_ref() == "Default" && nb.as_ref() == "Default",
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
            (SemanticExpressionKind::Unknown { .. }, SemanticExpressionKind::Unknown { .. }) => {
                true
            }
            (
                SemanticExpressionKind::Constant { value: va, .. },
                SemanticExpressionKind::Constant { value: vb, .. },
            ) => Self::is_numeric_zero(va) && Self::is_numeric_zero(vb),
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
            ) if ea.is_empty() && eb.is_empty() => {
                Self::same(aa, ab)
                    && (Self::same(ia, ib)
                        || (SemanticConstants::try_int64(ia).is_some()
                            && SemanticConstants::try_int64(ia)
                                == SemanticConstants::try_int64(ib)))
            }
            _ => false,
        }
    }

    fn is_placeholder(expression: &Arc<SemanticExpression>) -> bool {
        if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
            || matches!(expression.kind, SemanticExpressionKind::Unknown { .. })
        {
            return true;
        }
        if let SemanticExpressionKind::Constant { value, .. } = &expression.kind {
            return Self::is_numeric_zero(value);
        }
        match Self::is_sub(expression).or_else(|| Self::is_add(expression)) {
            Some((left, right)) => Self::is_placeholder(&left) && Self::is_placeholder(&right),
            None => false,
        }
    }

    fn is_binary(
        expression: &SemanticExpression,
        operators: &[&str],
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operators.contains(&operator.as_ref())
        {
            return Some((left.clone(), right.clone()));
        }
        None
    }
}

fn with_call_method_and_name(
    call: &Arc<SemanticExpression>,
    method: MethodKey,
    display_name: &str,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Call {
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
        ..
    } = &call.kind
    else {
        return call.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: Some(method),
            display_name: Arc::from(display_name),
            receiver: receiver.clone(),
            arguments: arguments.clone(),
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
        ty: call.ty.clone(),
        evidence: call.evidence.clone(),
    })
}
