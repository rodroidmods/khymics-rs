//! Port of `Khymics.Decompiler/Semantics/PrimitiveValueFieldFolding.cs` (513 lines).
//!
//! ECMA-335 内建基元值类型的唯一实例字段就是值本身；单字段包装器的拷贝/运算投影；
//! 值类型枚举局部的降格；基元 ManagedValue 写法的统一。
//!
//! `ApplySingleFieldWrapperOps` 里 C# 的 `lookup as IOperatorDeclarationLookup` 经
//! `IInstanceFieldLookup::operator_declarations_lookup` 借用面取回同一对象。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::operator_declarations::IOperatorDeclarationLookup;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{
    IInstanceFieldLookup, InstanceFieldBinding, is_primitive_value_type,
};

pub struct PrimitiveValueFieldFolding;

impl PrimitiveValueFieldFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let changed = Cell::new(false);
        let result =
            SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &expression.kind
                    && matches!(
                        expression.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                    )
                    && is_primitive_value_type(&key.declaring_type)
                    && Self::is_variable_of(receiver, &key.declaring_type)
                {
                    changed.set(true);
                    return receiver.clone();
                }
                expression
            });
        if changed.get() { result } else { method }
    }

    /// 单字段值类型包装器：`dst:val S = src:val S.soleField` 等价于整颗拷贝 `dst = src`。
    pub fn apply_single_field_struct_copies(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let mut changed = false;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut block_changed = false;
            for index in 0..statements.len() {
                let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                else {
                    continue;
                };
                let TypeConstraint::ManagedValue {
                    ty: target_type, ..
                } = &target.ty
                else {
                    continue;
                };
                let SemanticExpressionKind::Field {
                    key: field_key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &value.kind
                else {
                    continue;
                };
                let TypeConstraint::ManagedValue {
                    ty: source_type, ..
                } = &receiver.ty
                else {
                    continue;
                };
                if !TypeKey::same_definition(target_type, source_type)
                    || is_primitive_value_type(target_type)
                {
                    continue;
                }
                let Some(layout) = lookup.value_type_instance_fields(target_type, Some(&context))
                else {
                    continue;
                };
                if layout.len() != 1 || layout[0].offset != 0 {
                    continue;
                }
                if !FieldKey::same_definition(&layout[0].key, field_key) {
                    continue;
                }
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: receiver.clone(),
                    },
                    evidence: statements[index].evidence.clone(),
                };
                block_changed = true;
                changed = true;
            }
            blocks.push(if block_changed {
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            } else {
                block.clone()
            });
        }
        if changed {
            AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    /// ≤8 字节单字段包装值类型在标量运算里投影为唯一偏移 0 字段。
    pub fn apply_single_field_wrapper_ops(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        // C# `lookup as IOperatorDeclarationLookup`。
        let operators = lookup
            .operator_declarations_lookup()
            .map(|operators| operators as &dyn IOperatorDeclarationLookup);
        let context = method.method.declaring_type.clone();
        let cache: RefCell<HashMap<TypeKey, Option<InstanceFieldBinding>>> =
            RefCell::new(HashMap::new());
        let changed = Cell::new(false);

        let try_sole = |ty: &TypeKey| -> Option<InstanceFieldBinding> {
            if let Some(cached) = cache.borrow().get(ty) {
                return cached.clone();
            }
            let found = if !is_primitive_value_type(ty)
                && !ManagedArrayType::is_array_key(ty)
                && lookup.is_value_type(ty, Some(&context)) == Some(true)
                && lookup
                    .unboxed_instance_size(ty, Some(&context))
                    .is_some_and(|size| size > 0 && size <= 8)
            {
                lookup
                    .value_type_instance_fields(ty, Some(&context))
                    .and_then(|layout| {
                        (layout.len() == 1
                            && layout[0].offset == 0
                            && layout[0].key.name.as_ref() != "value__"
                            && matches!(
                                layout[0].ty,
                                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                            ))
                        .then(|| InstanceFieldBinding {
                            key: layout[0].key.clone(),
                            ty: layout[0].ty.clone(),
                        })
                    })
            } else {
                None
            };
            cache.borrow_mut().insert(ty.clone(), found.clone());
            found
        };

        let project = |operand: &SemanticExpression| -> SemanticExpression {
            let TypeConstraint::ManagedValue { ty: key, .. } = &operand.ty else {
                return operand.clone();
            };
            let Some(sole) = try_sole(key) else {
                return operand.clone();
            };
            changed.set(true);
            if matches!(&operand.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
                || (matches!(&operand.kind, SemanticExpressionKind::Constant { .. })
                    && SemanticConstants::try_int64(operand) == Some(0))
            {
                let zero = match &sole.ty {
                    TypeConstraint::Integer { width: 1, .. } => ConstValue::Bool(false),
                    TypeConstraint::Float { width: 32, .. } => ConstValue::F32(0.0),
                    TypeConstraint::Float { .. } => ConstValue::F64(0.0),
                    _ => ConstValue::I64(0),
                };
                return SemanticExpression::constant(
                    zero,
                    sole.ty.clone(),
                    operand.evidence.clone(),
                );
            }
            SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: sole.key.clone(),
                    receiver: Some(Arc::new(operand.clone())),
                    is_static: false,
                },
                sole.ty.clone(),
                operand.evidence.clone(),
            )
        };

        let result = SemanticExpressionMap::map_method(&method, &|expression: Arc<
            SemanticExpression,
        >| {
            match &expression.kind {
                SemanticExpressionKind::Binary { .. }
                    if Self::is_primitive_binary_operator(&expression) =>
                {
                    Self::rewrite_binary(&expression, &project, operators)
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if Self::is_primitive_unary_operator(operator)
                        && matches!(&operand.ty, TypeConstraint::ManagedValue { ty: key, .. } if try_sole(key).is_some()) =>
                {
                    Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: Arc::new(project(operand)),
                        },
                        expression.ty.clone(),
                        expression.evidence.clone(),
                    ))
                }
                _ => expression,
            }
        });
        if changed.get() { result } else { method }
    }

    fn is_primitive_binary_operator(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>" | ">>u" | "+f" | "-f" | "*f" | "/f" | "==" | "!=" | "<" | "<=" | ">" | ">="))
    }

    fn is_primitive_unary_operator(operator: &str) -> bool {
        matches!(
            operator,
            "~" | "-"
                | "-f"
                | "truncate"
                | "sign_extend"
                | "zero_extend"
                | "int_convert"
                | "uint_convert"
                | "float_convert"
        )
    }

    fn rewrite_binary<F: Fn(&SemanticExpression) -> SemanticExpression>(
        expression: &Arc<SemanticExpression>,
        project: &F,
        operators: Option<&dyn IOperatorDeclarationLookup>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return expression.clone();
        };
        let left_key = match &left.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        };
        let right_key = match &right.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        };
        if left_key.is_none() && right_key.is_none() {
            return expression.clone();
        }
        // 若左右同型且该结构体自声明了对应 C# 运算符（如 op_Equality / op_BitwiseAnd），保留结构体运算。
        if let (Some(same_left), Some(same_right)) = (&left_key, &right_key)
            && TypeKey::same_definition(same_left, same_right)
        {
            let op_method = match operator.as_ref() {
                "==" => Some("op_Equality"),
                "!=" => Some("op_Inequality"),
                "+" => Some("op_Addition"),
                "-" => Some("op_Subtraction"),
                "*" => Some("op_Multiply"),
                "/" => Some("op_Division"),
                "&" => Some("op_BitwiseAnd"),
                "|" => Some("op_BitwiseOr"),
                "^" => Some("op_ExclusiveOr"),
                "<" => Some("op_LessThan"),
                "<=" => Some("op_LessThanOrEqual"),
                ">" => Some("op_GreaterThan"),
                ">=" => Some("op_GreaterThanOrEqual"),
                _ => None,
            };
            if let Some(op_method) = op_method
                && operators.is_some_and(|operators| {
                    operators.declares_operator(same_left, op_method, &[None, None])
                })
            {
                return expression.clone();
            }
        }
        let new_left = if left_key.is_some() {
            project(left)
        } else {
            (**left).clone()
        };
        let new_right = if right_key.is_some() {
            project(right)
        } else {
            (**right).clone()
        };
        if new_left == **left && new_right == **right {
            return expression.clone();
        }
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: Arc::new(new_left),
                right: Arc::new(new_right),
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        ))
    }

    /// 复用栈槽拆出的枚举局部：所有写都落在其唯一字段 `.value__`、所有读都只是把底层整数交出去时降格为底层整数。
    pub fn demote_value_only_enum_locals(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let mut enum_locals: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut saw_value_field_write: HashSet<i32> = HashSet::new();
        let mut disqualified: HashSet<i32> = HashSet::new();

        let try_enum_underlying = |ty: &TypeConstraint| -> Option<TypeConstraint> {
            let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
                return None;
            };
            if is_primitive_value_type(key) {
                return None;
            }
            let layout = lookup.value_type_instance_fields(key, Some(&context))?;
            if layout.len() == 1
                && layout[0].key.name.as_ref() == "value__"
                && matches!(layout[0].ty, TypeConstraint::Integer { .. })
            {
                Some(layout[0].ty.clone())
            } else {
                None
            }
        };

        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Field { key, is_static: false, receiver: Some(r) } if key.name.as_ref() == "value__" && matches!(r.kind, SemanticExpressionKind::Local { .. })) =>
                {
                    let SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } = &target.kind
                    else {
                        unreachable!()
                    };
                    let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
                        unreachable!()
                    };
                    if let Some(underlying) = try_enum_underlying(&receiver.ty) {
                        enum_locals.entry(*id).or_insert(underlying);
                        if matches!(
                            value.ty,
                            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                        ) {
                            saw_value_field_write.insert(*id);
                        } else {
                            disqualified.insert(*id);
                        }
                        continue;
                    }
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    if let Some(underlying) = try_enum_underlying(&target.ty) {
                        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                            unreachable!()
                        };
                        enum_locals.entry(*id).or_insert(underlying);
                        let is_default = matches!(
                            &value.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                                if name.as_ref() == "Default" && arguments.is_empty()
                        );
                        if !is_default {
                            disqualified.insert(*id);
                        }
                        continue;
                    }
                }
                SemanticStatementKind::Assign { target, .. } => {
                    for local in SemanticExpressionWalk::all(Some(target)) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                            disqualified.insert(*id);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut candidates: HashMap<i32, TypeConstraint> = enum_locals
            .into_iter()
            .filter(|(id, _)| saw_value_field_write.contains(id) && !disqualified.contains(id))
            .collect();
        if candidates.is_empty() {
            return method;
        }

        // 校验每处读：不能把局部当该枚举本身交出去。
        fn inspect_read(
            expression: &Arc<SemanticExpression>,
            allowed_integer_context: bool,
            candidates: &mut HashMap<i32, TypeConstraint>,
        ) {
            match &expression.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } if key.name.as_ref() == "value__"
                    && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id)) =>
                {
                    return;
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "truncate" | "cast" | "sign_extend" | "zero_extend"
                    ) && matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id)) =>
                {
                    return;
                }
                SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id) => {
                    if !allowed_integer_context {
                        candidates.remove(id);
                    }
                    return;
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver {
                        inspect_read(receiver, false, candidates);
                    }
                    for (i, argument) in arguments.iter().enumerate() {
                        let param_ok = parameter_types.is_empty()
                            || i >= parameter_types.len()
                            || matches!(
                                &parameter_types[i],
                                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                            )
                            || matches!(
                                &parameter_types[i],
                                TypeConstraint::ManagedReference { ty: Some(key), .. }
                                    if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object"
                            );
                        inspect_read(&Arc::new(argument.clone()), param_ok, candidates);
                    }
                    return;
                }
                _ => {
                    for child in SemanticExpressionWalk::all(Some(expression))
                        .into_iter()
                        .skip(1)
                    {
                        inspect_read(&child, false, candidates);
                    }
                }
            }
        }

        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if Self::is_value_field_of_candidate(target, &candidates) =>
                {
                    inspect_read(value, false, &mut candidates);
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id))
                        && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty()) =>
                {
                    // C# 在此 break（不校验），保留候选。
                }
                SemanticStatementKind::Assign { target, value } => {
                    inspect_read(target, false, &mut candidates);
                    let allowed = matches!(
                        target.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                    );
                    inspect_read(value, allowed, &mut candidates);
                }
                SemanticStatementKind::Return { value: Some(value) } => {
                    let allowed = matches!(method.return_type, TypeConstraint::Integer { .. });
                    inspect_read(value, allowed, &mut candidates);
                }
                _ => {
                    for root in SemanticExpressionWalk::roots(statement) {
                        inspect_read(&root, false, &mut candidates);
                    }
                }
            }
        }

        if candidates.is_empty() {
            return method;
        }

        let mut rewritten_blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty())
                    && let Some(integer) = candidates.get(id)
                {
                    let mut new_target = (**target).clone();
                    new_target.ty = integer.clone();
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: Arc::new(SemanticExpression::constant(
                                ConstValue::I32(0),
                                integer.clone(),
                                value.evidence.clone(),
                            )),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    continue;
                }
                statements.push(SemanticExpressionMap::map_statement(statement, &|expression| {
                    match &expression.kind {
                        SemanticExpressionKind::Field {
                            key,
                            receiver: Some(receiver),
                            is_static: false,
                        } if key.name.as_ref() == "value__"
                            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id)) =>
                        {
                            let receiver_id = match &receiver.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => unreachable!(),
                            };
                            let integer = candidates.get(&receiver_id).expect("candidate").clone();
                            let mut local = (**receiver).clone();
                            local.ty = integer;
                            Arc::new(local)
                        }
                        SemanticExpressionKind::Local { id, .. }
                            if candidates.contains_key(id) =>
                        {
                            let mut local = (*expression).clone();
                            local.ty = candidates[id].clone();
                            Arc::new(local)
                        }
                        _ => expression,
                    }
                }));
            }
            rewritten_blocks.push(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }

        AccessPathFolding::with_blocks(&method, rewritten_blocks)
    }

    /// 把「基元的值类型」写法统一成基元约束。
    pub fn normalize_types(method: SemanticMethod) -> SemanticMethod {
        let changed = Cell::new(false);
        let result =
            SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
                if let Some(primitive) = Self::primitive_constraint(&expression.ty) {
                    changed.set(true);
                    let mut copy = (*expression).clone();
                    copy.ty = primitive;
                    return Arc::new(copy);
                }
                expression
            });
        if changed.get() { result } else { method }
    }

    /// ECMA-335 内建基元的值类型写法对应的基元约束。
    pub fn primitive_constraint(ty: &TypeConstraint) -> Option<TypeConstraint> {
        let TypeConstraint::ManagedValue {
            ty: key, evidence, ..
        } = ty
        else {
            return None;
        };
        if key.namespace.as_ref() != "System" {
            return None;
        }
        let int_ty =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };
        match key.name.as_ref() {
            "Boolean" => Some(int_ty(1, Signedness::Unsigned, false)),
            "Char" => Some(int_ty(16, Signedness::Unsigned, true)),
            "SByte" => Some(int_ty(8, Signedness::Signed, false)),
            "Byte" => Some(int_ty(8, Signedness::Unsigned, false)),
            "Int16" => Some(int_ty(16, Signedness::Signed, false)),
            "UInt16" => Some(int_ty(16, Signedness::Unsigned, false)),
            "Int32" => Some(int_ty(32, Signedness::Signed, false)),
            "UInt32" => Some(int_ty(32, Signedness::Unsigned, false)),
            "Int64" => Some(int_ty(64, Signedness::Signed, false)),
            "UInt64" => Some(int_ty(64, Signedness::Unsigned, false)),
            "IntPtr" => Some(int_ty(64, Signedness::Signed, false)),
            "UIntPtr" => Some(int_ty(64, Signedness::Unsigned, false)),
            "Single" => Some(TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            }),
            "Double" => Some(TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            }),
            _ => None,
        }
    }

    fn is_variable_of(receiver: &SemanticExpression, primitive: &TypeKey) -> bool {
        match &receiver.ty {
            TypeConstraint::ManagedValue { ty, .. } => Self::same_type(ty, primitive),
            TypeConstraint::ManagedByRef { ty: Some(ty), .. } => Self::same_type(ty, primitive),
            TypeConstraint::Float { width, .. } => {
                primitive.namespace.as_ref() == "System"
                    && matches!(
                        (primitive.name.as_ref(), *width),
                        ("Single", 32) | ("Double", 64)
                    )
            }
            TypeConstraint::Integer { width, .. } if *width < 64 => {
                if primitive.namespace.as_ref() != "System" {
                    return false;
                }
                let managed = TypeConstraint::ManagedValue {
                    ty: primitive.clone(),
                    evidence: receiver.evidence.clone(),
                };
                matches!(
                    Self::primitive_constraint(&managed),
                    Some(TypeConstraint::Integer { width: held, .. }) if held == *width
                )
            }
            _ => false,
        }
    }

    /// `target` 是候选枚举局部的 `.value__` 字段写（DemoteValueOnlyEnumLocals 的校验臂）。
    fn is_value_field_of_candidate(
        target: &Arc<SemanticExpression>,
        candidates: &HashMap<i32, TypeConstraint>,
    ) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &target.kind
        else {
            return false;
        };
        key.name.as_ref() == "value__"
            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if candidates.contains_key(id))
    }

    /// 基元在不同 image 里落在 mscorlib / System.Private.CoreLib，按命名空间与名字比。
    fn same_type(left: &TypeKey, right: &TypeKey) -> bool {
        left.namespace == right.namespace && left.name == right.name
    }
}
