//! Port of `Khymics.Decompiler/Semantics/ValueContextConstantTyping.cs`.
//!
//! 值类型位置上的裸整数常量是那颗值的字节像（`ValueImageDecoding`）。
//! 不超过 8 字节的复合类型经一个通用寄存器返回、按值传参（AAPCS64 §6.8.2 C.12、§6.9），寄存器里就是它从起点开始的字节：
//! clang 把 `return new FxaaSettings { preset = FxaaPreset.Default }` 写成 `mov w0, #2; ret`，降层之后是 `return 2`，
//! 发射端把 int 赋给结构体（CS0029），读的人也看不出是哪个字段取了什么值。
//! 位置：方法返回、调用 / 构造的按值形参、值类型局部的赋值，以及这些位置上 select 的两臂。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::value_image_decoding::ValueImageDecoding;

#[derive(Clone, Debug)]
pub struct ValueContextConstantTypingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl ValueContextConstantTypingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

pub struct ValueContextConstantTyping;

impl ValueContextConstantTyping {
    pub fn apply(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> ValueContextConstantTypingResult {
        let Some(fields) = fields else {
            return ValueContextConstantTypingResult::new(method, 0);
        };

        let folded = Cell::new(0i32);
        let body_return =
            super::async_state_machine_folding::AsyncStateMachineFolding::body_return_type(
                &method,
                Some(fields),
            );
        let method =
            Self::type_register_value_locals(&method, fields, body_return.as_ref(), &folded);

        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let rewritten =
                    Self::rewrite_statement(statement, body_return.as_ref(), fields, &folded);
                if rewritten != *statement {
                    let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                    builder[index] = rewritten;
                }
            }
            blocks.push(match statements {
                Some(statements) => SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ),
                None => block.clone(),
            });
        }

        if folded.get() == 0 {
            ValueContextConstantTypingResult::new(method, 0)
        } else {
            ValueContextConstantTypingResult::new(
                super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks),
                folded.get(),
            )
        }
    }

    /// 寄存器里的小值类型（不超过 8 字节的复合类型经一个通用寄存器传递 / 返回，AAPCS64 C.12）：各路给寄存器一个值
    /// （`x8 = 0` / `x8 = new float?(v)`）再汇到一处用，降层按寄存器把这个 φ 定成 64 位整数。
    /// 寄存器里就是那颗值本身。定成那个类型，返回不再经寄存器重解释；零由下面「值类型局部的赋值」那条按字节像解成 default。
    /// 用在别处（比较、算术、取 lane）的不动。
    fn type_register_value_locals(
        method: &SemanticMethod,
        fields: &dyn IInstanceFieldLookup,
        body_return: Option<&TypeConstraint>,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        fn small(ty: &TypeConstraint, fields: &dyn IInstanceFieldLookup) -> Option<TypeKey> {
            match ty {
                TypeConstraint::ManagedValue { ty: key, .. }
                    if ValueImageDecoding::is_aggregate(key, fields, None)
                        && fields
                            .unboxed_instance_size(key, None)
                            .is_some_and(|size| size > 0 && size <= 8) =>
                {
                    Some(key.clone())
                }
                _ => None,
            }
        }

        let return_key = body_return.and_then(|ty| small(ty, fields));
        let mut types: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        let statements: Vec<&SemanticStatement> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .collect();

        for statement in &statements {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };

            if !matches!(
                target.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            ) {
                rejected.insert(*target_id);
            } else if (matches!(value.kind, SemanticExpressionKind::Constant { .. })
                && SemanticConstants::try_int64(value) == Some(0))
                || matches!(
                    &value.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"
                )
            {
                continue;
            } else if let Some(key) = small(&value.ty, fields)
                && (!types.contains_key(target_id)
                    || types
                        .get(target_id)
                        .and_then(|known| small(known, fields))
                        .is_some_and(|previous| TypeKey::same_definition(&previous, &key)))
            {
                types.entry(*target_id).or_insert_with(|| value.ty.clone());
            } else {
                rejected.insert(*target_id);
            }
        }

        // 返回寄存器：声明的返回类型就是这颗值的类型（闭合实例以它为准）；只有零赋值的也按它定。
        for statement in &statements {
            if let SemanticStatementKind::Return {
                value: Some(returned),
            } = &statement.kind
                && let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &returned.kind
                && name.as_ref() == "abi.return_cast"
                && arguments.len() == 1
                && let SemanticExpressionKind::Local { id: local_id, .. } = &arguments[0].kind
            {
                let known_ok = types.get(local_id).is_none_or(|known| {
                    small(known, fields).is_some_and(|held| {
                        return_key
                            .as_ref()
                            .is_some_and(|declared| TypeKey::same_definition(&held, declared))
                    })
                });
                if return_key.is_none() || !known_ok {
                    rejected.insert(*local_id);
                } else {
                    types.insert(*local_id, method.return_type.clone());
                }
            }
        }

        for statement in &statements {
            let reads: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Return {
                    value: Some(returned),
                } if matches!(&returned.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if name.as_ref() == "abi.return_cast"
                        && matches!(
                            arguments.first().map(|a| &a.kind),
                            Some(SemanticExpressionKind::Local { .. })
                        )) =>
                {
                    continue;
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.ty, TypeConstraint::ManagedValue { ty: _, .. })
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(value.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    let TypeConstraint::ManagedValue { ty: copy_key, .. } = &target.ty else {
                        unreachable!()
                    };
                    if let SemanticExpressionKind::Local { id: copied_id, .. } = &value.kind
                        && let Some(held) = types.get(copied_id)
                        && !small(held, fields)
                            .is_some_and(|held_key| TypeKey::same_definition(&held_key, copy_key))
                    {
                        rejected.insert(*copied_id);
                    }
                    continue;
                }
                SemanticStatementKind::Assign { value, .. } => {
                    SemanticExpressionWalk::all(Some(value))
                }
                _ => SemanticExpressionWalk::roots(statement)
                    .iter()
                    .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                    .collect(),
            };

            for read in reads {
                if let SemanticExpressionKind::Local { id, .. } = &read.kind {
                    rejected.insert(*id);
                }
            }
        }

        let candidates: HashMap<i32, TypeConstraint> = types
            .into_iter()
            .filter(|(id, _)| !rejected.contains(id))
            .collect();
        if candidates.is_empty() {
            return method.clone();
        }

        let retyped = Cell::new(0i32);
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| {
                        if let SemanticStatementKind::Return {
                            value: Some(returned),
                        } = &statement.kind
                            && let SemanticExpressionKind::RuntimeIntrinsic {
                                name, arguments, ..
                            } = &returned.kind
                            && name.as_ref() == "abi.return_cast"
                            && arguments.len() == 1
                            && let SemanticExpressionKind::Local { id: local_id, .. } =
                                &arguments[0].kind
                            && let Some(ty) = candidates.get(local_id)
                        {
                            let local_expr = Arc::new(SemanticExpression {
                                kind: arguments[0].kind.clone(),
                                ty: ty.clone(),
                                evidence: statement.evidence.clone(),
                            });
                            return SemanticStatement {
                                kind: SemanticStatementKind::Return {
                                    value: Some(local_expr),
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                        SemanticExpressionRewrite::statement(
                            statement,
                            &|expression| {
                                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                                    && let Some(ty) = candidates.get(id)
                                {
                                    retyped.set(retyped.get() + 1);
                                    return Arc::new(SemanticExpression {
                                        kind: expression.kind.clone(),
                                        ty: ty.clone(),
                                        evidence: expression.evidence.clone(),
                                    });
                                }
                                expression
                            },
                            false,
                        )
                    })
                    .collect();
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                )
            })
            .collect();

        folded.set(folded.get() + retyped.get().max(1));
        super::access_path_folding::AccessPathFolding::with_blocks(method, blocks)
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        return_type: Option<&TypeConstraint>,
        fields: &dyn IInstanceFieldLookup,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        let count = Cell::new(0i32);
        let mut rewritten = SemanticExpressionRewrite::statement(
            statement,
            &|expression| Self::expression(expression, fields, &count),
            false,
        );

        match &rewritten.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                if let Some(new_value) = Self::in_context(value, &target.ty, fields, &count) {
                    rewritten = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: new_value,
                        },
                        evidence: rewritten.evidence.clone(),
                    };
                }
            }
            // 值类型数组的整格写（`str d0, [uv, i, lsl #3]`）：元素类型就是这颗值的类型。
            SemanticStatementKind::Assign {
                target: target_expr,
                value,
            } if matches!(
                &target_expr.kind,
                SemanticExpressionKind::ArrayElement { second: None, .. }
            ) =>
            {
                if let Some(slot) = Self::element_type(target_expr, fields)
                    && let Some(new_value) = Self::in_context(value, &slot, fields, &count)
                {
                    let new_target = Arc::new(SemanticExpression {
                        kind: target_expr.kind.clone(),
                        ty: slot.clone(),
                        evidence: target_expr.evidence.clone(),
                    });
                    rewritten = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: new_target,
                            value: new_value,
                        },
                        evidence: rewritten.evidence.clone(),
                    };
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                if let Some(return_type) = return_type
                    && let Some(new_value) = Self::in_context(value, return_type, fields, &count)
                {
                    rewritten = SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(new_value),
                        },
                        evidence: rewritten.evidence.clone(),
                    };
                }
            }
            _ => {}
        }

        folded.set(folded.get() + count.get());
        rewritten
    }

    fn repeat(bits: u64, element_bytes: i32, size: i32) -> Vec<u8> {
        let mut image = vec![0u8; size as usize];
        for offset in 0..size {
            image[offset as usize] = (bits >> ((offset % element_bytes) * 8)) as u8;
        }
        image
    }

    /// 值类型数组元素的类型：元素节点自己带着就用它，否则按数组的类型取。
    fn element_type(
        element: &SemanticExpression,
        fields: &dyn IInstanceFieldLookup,
    ) -> Option<TypeConstraint> {
        if matches!(element.ty, TypeConstraint::ManagedValue { .. }) {
            return Some(element.ty.clone());
        }
        let SemanticExpressionKind::ArrayElement { array, .. } = &element.kind else {
            return None;
        };
        let declared = khymics_core::ir::ManagedArrayType::try_element(&array.ty)?;
        match &declared {
            TypeConstraint::ManagedReference {
                ty: Some(key),
                evidence,
            } => {
                if fields.is_value_type(key, None) == Some(true) {
                    Some(TypeConstraint::ManagedValue {
                        ty: key.clone(),
                        evidence: evidence.clone(),
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn expression(
        expression: Arc<SemanticExpression>,
        fields: &dyn IInstanceFieldLookup,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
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
            } if !parameter_types.is_empty() => {
                let Some(new_arguments) =
                    Self::arguments(arguments, parameter_types, fields, folded)
                else {
                    return expression;
                };
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: receiver.clone(),
                        arguments: new_arguments,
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
                })
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } if !parameter_types.is_empty() => {
                let Some(new_arguments) =
                    Self::arguments(arguments, parameter_types, fields, folded)
                else {
                    return expression;
                };
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments: new_arguments,
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => expression,
        }
    }

    fn arguments(
        arguments: &[SemanticExpression],
        parameters: &[TypeConstraint],
        fields: &dyn IInstanceFieldLookup,
        folded: &Cell<i32>,
    ) -> Option<Arc<[SemanticExpression]>> {
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for index in 0..arguments.len().min(parameters.len()) {
            let argument = Arc::new(arguments[index].clone());
            if let Some(value) = Self::in_context(&argument, &parameters[index], fields, folded) {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*value).clone();
            }
        }
        builder.map(Arc::from)
    }

    /// 值类型位置上的值：裸整数常量解成 `new T { … }`；select 两臂各自按这个位置解。没有可解的返回 null。
    /// 引用位置（类、接口、数组、字符串）上的裸整数 0 是空引用。
    fn in_context(
        value: &Arc<SemanticExpression>,
        target: &TypeConstraint,
        fields: &dyn IInstanceFieldLookup,
        folded: &Cell<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        if let TypeConstraint::ManagedReference {
            ty: Some(referenced),
            ..
        } = target
            && fields.is_value_type(referenced, None) == Some(false)
        {
            return Self::null_in_context(value, target, folded);
        }

        let TypeConstraint::ManagedValue { ty, .. } = target else {
            return None;
        };
        if !ValueImageDecoding::is_aggregate(ty, fields, None) {
            return None;
        }
        let size = fields.unboxed_instance_size(ty, None)?;

        // 裸整数常量解成整颗值。
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && let Some((image, defined)) = ValueImageDecoding::try_image(value)
            && size <= defined
            && let Some(whole) = ValueImageDecoding::whole(
                ty,
                &image[..size as usize],
                fields,
                None,
                &value.evidence,
            )
        {
            folded.set(folded.get() + 1);
            return Some(whole);
        }

        // 常量广播（`fmov v0.2s, #1.0` / `movi`）写进不超过 8 字节的值。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width: element_bytes,
            ..
        } = &value.kind
            && name.as_ref() == "arm64.lane_splat"
            && arguments.len() == 1
            && matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
            && size <= 8
            && matches!(element_bytes, 1 | 2 | 4 | 8)
            && size % element_bytes == 0
            && let Some(bits) =
                ValueImageDecoding::splat_element_bits(&arguments[0], *element_bytes)
            && let Some(splatted) = ValueImageDecoding::whole(
                ty,
                &Self::repeat(bits, *element_bytes, size),
                fields,
                None,
                &value.evidence,
            )
        {
            folded.set(folded.get() + 1);
            return Some(splatted);
        }

        // 降层把返回寄存器按签名重解释成 abi.return_cast(x0)：解出整颗值之后这层重解释就不需要了。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
        {
            let register = Arc::new(arguments[0].clone());
            return Self::in_context(&register, target, fields, folded);
        }

        // 寄存器里超出值体积的那些位没有定义（AAPCS64 C.12）：`and x0, x0, #0xffffffff` 清掉它们。
        if size < 8
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &value.kind
            && operator.as_ref() == "&"
        {
            let (mask, masked) = match SemanticConstants::try_int64(left) {
                Some(m) => (Some(m), right.clone()),
                None => match SemanticConstants::try_int64(right) {
                    Some(m) => (Some(m), left.clone()),
                    None => (None, left.clone()),
                },
            };
            if let Some(mask) = mask
                && (mask as u64) == (1u64 << (size * 8)) - 1
                && let TypeConstraint::ManagedValue {
                    ty: masked_type, ..
                } = &masked.ty
                && TypeKey::same_definition(masked_type, ty)
            {
                folded.set(folded.get() + 1);
                return Some(masked);
            }
        }

        // select 两臂各自按这个位置解。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
            && arguments.len() == 3
        {
            let when_true =
                Self::in_context(&Arc::new(arguments[1].clone()), target, fields, folded);
            let when_false =
                Self::in_context(&Arc::new(arguments[2].clone()), target, fields, folded);
            if when_true.is_none() && when_false.is_none() {
                return None;
            }
            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
            if let Some(when_true) = when_true {
                new_arguments[1] = (*when_true).clone();
            }
            if let Some(when_false) = when_false {
                new_arguments[2] = (*when_false).clone();
            }
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
                ..
            } = &value.kind
            else {
                unreachable!()
            };
            return Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(new_arguments),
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
                target.clone(),
                value.evidence.clone(),
            )));
        }

        None
    }

    fn null_in_context(
        value: &Arc<SemanticExpression>,
        target: &TypeConstraint,
        folded: &Cell<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && matches!(
                value.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            )
            && SemanticConstants::try_int64(value) == Some(0)
        {
            folded.set(folded.get() + 1);
            return Some(Arc::new(SemanticExpression {
                kind: value.kind.clone(),
                ty: target.clone(),
                evidence: value.evidence.clone(),
            }));
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
            && arguments.len() == 3
        {
            let when_true = Self::null_in_context(&Arc::new(arguments[1].clone()), target, folded);
            let when_false = Self::null_in_context(&Arc::new(arguments[2].clone()), target, folded);
            if when_true.is_none() && when_false.is_none() {
                return None;
            }
            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
            if let Some(when_true) = when_true {
                new_arguments[1] = (*when_true).clone();
            }
            if let Some(when_false) = when_false {
                new_arguments[2] = (*when_false).clone();
            }
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
                ..
            } = &value.kind
            else {
                unreachable!()
            };
            return Some(Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(new_arguments),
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
                value.ty.clone(),
                value.evidence.clone(),
            )));
        }

        None
    }
}
