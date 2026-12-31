//! Port of `Khymics.Decompiler/Semantics/QuaternionEulerFolding.cs`.
//!
//! 把 Unity 四元数的 `Internal_*` 折回源码会写的公开 API。
//! `LookRotation` 的实现就是 `Internal_LookRotation`；`identity` 就是 `Internal_FromEulerRad(0)`。
//! `quaternion.eulerAngles` 就是 `Internal_MakePositive(Internal_ToEulerRad(q) * Rad2Deg)`。
//! `Quaternion.Euler(x, y, z)` 是 `Internal_FromEulerRad(new Vector3(x, y, z) * Deg2Rad)`，
//! 编译器常把 `±90f * Deg2Rad` 收成 rodata 里的 `±π/2`，或用 `arm64.dup` 广播 Deg2Rad 的 float 位型；这两处也认。
//!
//! NOTE(port): `ConstantPoolFolding.IsRadianDegree` （F8）未在 Rust 落地，其位型比较
//! （与 `180/π` 的单精度位型差 ≤2 ULP）在这里本地镜像。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::float_bit_pattern_folding::IMethodDeclarationLookup;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

fn quaternion_type() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Quaternion")
}

fn vector3_type() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector3")
}

const WHOLE_AXIS: i32 = 3;

/// C# `record QuaternionEulerFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct QuaternionEulerFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

#[derive(Clone)]
struct ComponentWrite {
    local_id: i32,
    axis: i32,
}

pub struct QuaternionEulerFolding;

impl QuaternionEulerFolding {
    pub fn apply(
        method: SemanticMethod,
        methods: Option<&(dyn IMethodDeclarationLookup + Send + Sync)>,
    ) -> QuaternionEulerFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return QuaternionEulerFoldingResult {
                method,
                folded: 0,
            };
        }
        let _ = methods;
        let definitions = SemanticDefinitions::collect(&method);
        let writes = Self::collect_writes(&method);
        let consumed = Self::discover_consumed(&method, &definitions);
        let folded = Cell::new(0i32);
        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (position, statement) in block.statements.iter().enumerate() {
                if consumed.contains(&(block.id, position)) {
                    changed = true;
                    continue;
                }
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    Self::rewrite_expression(expression, &definitions, &writes, &folded)
                });
                if next != *statement {
                    changed = true;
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

        if folded.get() == 0 && consumed.is_empty() {
            QuaternionEulerFoldingResult { method, folded: 0 }
        } else {
            QuaternionEulerFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: if folded.get() == 0 { 1 } else { folded.get() },
            }
        }
    }

    fn discover_consumed(
        method: &SemanticMethod,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashSet<(i32, usize)> {
        let mut fold_euler_angles = false;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Call { display_name, .. } = &expression.kind
                        && (Self::try_euler_angles(&expression, definitions).is_some()
                            || display_name.as_ref() == "get_eulerAngles")
                    {
                        fold_euler_angles = true;
                    }
                }
            }
        }

        let mut consumed: HashSet<(i32, usize)> = HashSet::new();
        if fold_euler_angles {
            for block in &method.blocks {
                for (index, statement) in block.statements.iter().enumerate() {
                    if let SemanticStatementKind::Expression { value } = &statement.kind
                        && matches!(&value.kind, SemanticExpressionKind::Call { .. })
                        && (Self::is_to_euler_rad(value) || Self::is_make_positive(value))
                    {
                        consumed.insert((block.id, index));
                    }
                }
            }
        }
        consumed
    }

    fn collect_writes(method: &SemanticMethod) -> Vec<ComponentWrite> {
        let mut writes: Vec<ComponentWrite> = Vec::new();
        for block in &method.blocks {
            for (_position, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && name.as_ref() == "store.unknown"
                    && arguments.len() >= 2
                {
                    let axis = if arguments.len() >= 3 {
                        Self::try_axis_offset(&Arc::new(arguments[2].clone())).unwrap_or(-1)
                    } else {
                        0
                    };
                    // 目的不必是局部：HFA 实参常直接 str 到 sp 这种指针。
                    writes.push(ComponentWrite {
                        local_id: Self::local_id(&Arc::new(arguments[1].clone()))
                            .unwrap_or(i32::MIN),
                        axis,
                    });
                    continue;
                }

                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                    && name.as_ref() == "store.compound"
                    && arguments.len() >= 3
                    && let Some((compound_dest, scalars)) =
                        Self::try_scalar_compound_axes(arguments)
                {
                    for (axis, _scalar) in scalars.iter().enumerate() {
                        writes.push(ComponentWrite {
                            local_id: compound_dest,
                            axis: axis as i32,
                        });
                    }
                }

                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } = &target.kind
                    && let Some(field_local) = Self::local_id(receiver)
                    && let Some(field_axis) = Self::axis_name(&key.name)
                {
                    writes.push(ComponentWrite {
                        local_id: field_local,
                        axis: field_axis,
                    });
                }

                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    writes.push(ComponentWrite {
                        local_id: *id,
                        axis: WHOLE_AXIS,
                    });
                }
            }
        }

        // 整体赋值只为有分量写的局部收。
        let vectors: HashSet<i32> = writes
            .iter()
            .filter(|write| write.axis != WHOLE_AXIS)
            .map(|write| write.local_id)
            .collect();
        writes.retain(|write| write.axis != WHOLE_AXIS || vectors.contains(&write.local_id));
        writes
    }

    fn try_scalar_compound_axes(
        arguments: &[SemanticExpression],
    ) -> Option<(i32, Vec<SemanticExpression>)> {
        if arguments.len() == 4
            && let Some(slot) = Self::local_id(&Arc::new(arguments[2].clone()))
            && !Self::looks_like_vector(&arguments[0])
            && !Self::looks_like_vector(&arguments[1])
        {
            return Some((slot, vec![arguments[0].clone(), arguments[1].clone()]));
        }
        if arguments.len() == 3
            && let Some(two) = Self::local_id(&Arc::new(arguments[2].clone()))
            && !Self::looks_like_vector(&arguments[0])
            && !Self::looks_like_vector(&arguments[1])
        {
            return Some((two, vec![arguments[0].clone(), arguments[1].clone()]));
        }
        None
    }

    fn rewrite_expression(
        expression: Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        writes: &[ComponentWrite],
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if matches!(&expression.kind, SemanticExpressionKind::Call { .. })
            && let Some(api) = Self::try_public_api(&expression, definitions, writes)
        {
            folded.set(folded.get() + 1);
            return api;
        }
        expression
    }

    /// Unity 把公开 API 编成 `Internal_*`。名字已经落地时直接换回源码会写的那个。
    fn try_public_api(
        call: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        writes: &[ComponentWrite],
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(euler_angles) = Self::try_euler_angles(call, definitions) {
            return Some(euler_angles);
        }

        if Self::is_internal(call, "Internal_LookRotation")
            || Self::is_internal(call, "Internal_LookRotation_Injected")
        {
            return Some(Self::renamed_call(call, "LookRotation"));
        }
        if Self::is_internal(call, "Internal_AngleAxis")
            || Self::is_internal(call, "Internal_AngleAxis_Injected")
        {
            return Some(Self::renamed_call(call, "AngleAxis"));
        }

        if Self::is_from_euler_rad(call)
            && let SemanticExpressionKind::Call { arguments, .. } = &call.kind
            && !arguments.is_empty()
            && Self::is_zero_rotation_argument(&Arc::new(arguments[0].clone()), definitions, writes)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(quaternion_type(), "get_identity")),
                    display_name: Arc::from("get_identity"),
                    receiver: None,
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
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
                ty: TypeConstraint::ManagedValue {
                    ty: quaternion_type(),
                    evidence: call.evidence.clone(),
                },
                evidence: call.evidence.clone(),
            }));
        }
        None
    }

    fn renamed_call(call: &Arc<SemanticExpression>, new_name: &str) -> Arc<SemanticExpression> {
        let mut kind = call.kind.clone();
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &mut kind
        {
            *method = Some(match method {
                Some(key) => MethodKey {
                    declaring_type: key.declaring_type.clone(),
                    name: Arc::from(new_name),
                    token: key.token,
                    generic_arity: key.generic_arity,
                    generic_arguments: key.generic_arguments.clone(),
                },
                None => MethodKey::new(quaternion_type(), new_name),
            });
            *display_name = Arc::from(new_name);
        }
        Arc::new(SemanticExpression {
            kind,
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    /// Unity 的 `eulerAngles` getter 就是 `Internal_MakePositive(Internal_ToEulerRad(this) * Rad2Deg)`。
    fn try_euler_angles(
        call: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        if !Self::is_make_positive(call) {
            return None;
        }
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let input = receiver
            .clone()
            .or_else(|| arguments.first().map(|a| Arc::new(a.clone())))?;
        let quaternion = Self::quaternion_of_euler_rad(&input, definitions)?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(quaternion_type(), "get_eulerAngles")),
                display_name: Arc::from("get_eulerAngles"),
                receiver: Some(quaternion),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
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
            ty: TypeConstraint::ManagedValue {
                ty: vector3_type(),
                evidence: call.evidence.clone(),
            },
            evidence: call.evidence.clone(),
        }))
    }

    fn quaternion_of_euler_rad(
        expression: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let current = Self::peel_rad2deg(&derefed, definitions);
        let current = SemanticDefinitions::deref(&current, definitions);
        if !matches!(&current.kind, SemanticExpressionKind::Call { .. })
            || !Self::is_to_euler_rad(&current)
        {
            return None;
        }
        match &current.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } => Some(receiver.clone()),
            SemanticExpressionKind::Call { arguments, .. } if !arguments.is_empty() => {
                Some(Arc::new(arguments[0].clone()))
            }
            _ => None,
        }
    }

    fn peel_rad2deg(
        expression: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "*" | "*f")
        {
            let derefed_left = SemanticDefinitions::deref(left, definitions);
            let derefed_right = SemanticDefinitions::deref(right, definitions);
            if Self::is_rad2deg(&derefed_right, definitions) {
                return left.clone();
            }
            if Self::is_rad2deg(&derefed_left, definitions) {
                return right.clone();
            }
        }
        expression.clone()
    }

    fn is_make_positive(call: &Arc<SemanticExpression>) -> bool {
        Self::is_internal(call, "Internal_MakePositive")
            || Self::is_internal(call, "Internal_MakePositive_Injected")
            || Self::is_internal(call, "MakePositive")
    }

    fn is_to_euler_rad(call: &Arc<SemanticExpression>) -> bool {
        Self::is_internal(call, "Internal_ToEulerRad")
            || Self::is_internal(call, "Internal_ToEulerRad_Injected")
            || Self::is_internal(call, "ToEulerRad")
    }

    /// 调用点上的零向量才是 identity。只顺着「局部 = 常量」看回去；有分量写时不能收。
    fn is_zero_rotation_argument(
        expression: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        writes: &[ComponentWrite],
    ) -> bool {
        let mut current = expression.clone();
        let mut visited: HashSet<i32> = HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !visited.insert(*id) {
                break;
            }
            let Some(definition) = definitions.get(id) else {
                break;
            };
            if !matches!(&definition.kind, SemanticExpressionKind::Constant { .. }) {
                break;
            }
            if writes.iter().any(|write| write.local_id == *id) {
                return false;
            }
            current = definition.clone();
        }
        while matches!(&current.kind, SemanticExpressionKind::Unary { .. }) {
            current = match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                _ => unreachable!(),
            };
        }
        Self::is_zero_rotation(&current)
    }

    fn is_zero_rotation(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => Self::is_numeric_zero(value),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "Default",
            SemanticExpressionKind::Field {
                key,
                is_static: true,
                ..
            } => key.name.as_ref() == "zero",
            _ => false,
        }
    }

    fn is_numeric_zero(value: &ConstValue) -> bool {
        match value {
            ConstValue::I8(v) => *v == 0,
            ConstValue::U8(v) => *v == 0,
            ConstValue::I16(v) => *v == 0,
            ConstValue::U16(v) => *v == 0,
            ConstValue::I32(v) => *v == 0,
            ConstValue::U32(v) => *v == 0,
            ConstValue::I64(v) => *v == 0,
            ConstValue::U64(v) => *v == 0,
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            _ => false,
        }
    }

    /// `Quaternion.Euler`。三个 float 的重载本游戏 metadata 里没有、只有 `Euler(Vector3)` 时写那个重载；
    /// 两个 `Euler` 重载都被裁剪且保留了 `set_eulerAngles(Vector3)` 时，改写为 `new Quaternion { eulerAngles = ... }`；
    /// 全都被裁剪时返回 null。查不了 metadata 时照旧。
    pub fn euler(
        arguments: &[SemanticExpression],
        source: &SemanticExpression,
        methods: Option<&(dyn IMethodDeclarationLookup + Send + Sync)>,
    ) -> Option<Arc<SemanticExpression>> {
        let single = TypeConstraint::Float {
            width: 32,
            evidence: source.evidence.clone(),
        };
        let quaternion = TypeConstraint::ManagedValue {
            ty: quaternion_type(),
            evidence: source.evidence.clone(),
        };
        let vector = TypeConstraint::ManagedValue {
            ty: vector3_type(),
            evidence: source.evidence.clone(),
        };
        let call = |name: &str,
                    args: Vec<SemanticExpression>,
                    params: Vec<TypeConstraint>,
                    owner: TypeKey|
         -> Arc<SemanticExpression> {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(owner, name)),
                    display_name: Arc::from(name),
                    receiver: None,
                    arguments: Arc::from(args),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from(params),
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
                ty: quaternion.clone(),
                evidence: source.evidence.clone(),
            })
        };
        let new_object = |owner: TypeKey,
                          args: Vec<SemanticExpression>,
                          obj_ty: TypeConstraint,
                          params: Vec<TypeConstraint>,
                          members: Vec<FieldKey>|
         -> Arc<SemanticExpression> {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: owner,
                    arguments: Arc::from(args),
                    parameter_types: Arc::from(params),
                    members: Arc::from(members),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: obj_ty,
                evidence: source.evidence.clone(),
            })
        };

        if let Some(methods) = methods {
            if arguments.len() == 3 {
                if methods.declares_method(
                    &quaternion_type(),
                    "Euler",
                    true,
                    &[
                        Some(single.clone()),
                        Some(single.clone()),
                        Some(single.clone()),
                    ],
                ) {
                    return Some(call(
                        "Euler",
                        arguments.to_vec(),
                        vec![single.clone(), single.clone(), single.clone()],
                        quaternion_type(),
                    ));
                }
                if !methods.declares_method(
                    &vector3_type(),
                    ".ctor",
                    false,
                    &[
                        Some(single.clone()),
                        Some(single.clone()),
                        Some(single.clone()),
                    ],
                ) {
                    return None;
                }
                let created = new_object(
                    vector3_type(),
                    arguments.to_vec(),
                    vector.clone(),
                    vec![single.clone(), single.clone(), single.clone()],
                    vec![],
                );
                if methods.declares_method(
                    &quaternion_type(),
                    "Euler",
                    true,
                    &[Some(vector.clone())],
                ) {
                    return Some(call(
                        "Euler",
                        vec![(*created).clone()],
                        vec![vector.clone()],
                        quaternion_type(),
                    ));
                }
                if methods.declares_method(
                    &quaternion_type(),
                    "set_eulerAngles",
                    false,
                    &[Some(vector.clone())],
                ) {
                    return Some(new_object(
                        quaternion_type(),
                        vec![(*created).clone()],
                        quaternion.clone(),
                        vec![vector.clone()],
                        vec![FieldKey::new(quaternion_type(), "eulerAngles")],
                    ));
                }
                return None;
            }

            if arguments.len() == 1 {
                if methods.declares_method(
                    &quaternion_type(),
                    "Euler",
                    true,
                    &[Some(vector.clone())],
                ) {
                    return Some(call(
                        "Euler",
                        arguments.to_vec(),
                        vec![vector.clone()],
                        quaternion_type(),
                    ));
                }
                if methods.declares_method(
                    &quaternion_type(),
                    "set_eulerAngles",
                    false,
                    &[Some(vector.clone())],
                ) {
                    return Some(new_object(
                        quaternion_type(),
                        arguments.to_vec(),
                        quaternion.clone(),
                        vec![vector.clone()],
                        vec![FieldKey::new(quaternion_type(), "eulerAngles")],
                    ));
                }
                return None;
            }
        }

        let params = if arguments.len() == 3 {
            vec![single; 3]
        } else {
            Vec::new()
        };
        Some(call("Euler", arguments.to_vec(), params, quaternion_type()))
    }

    pub fn is_from_euler_rad(call: &Arc<SemanticExpression>) -> bool {
        let name = match &call.kind {
            SemanticExpressionKind::Call {
                method: Some(m), ..
            } => m.name.as_ref(),
            SemanticExpressionKind::Call { display_name, .. } => display_name.as_ref(),
            _ => return false,
        };
        let tail = match name.rfind("::") {
            Some(separator) => &name[separator + 2..],
            None => name,
        };
        tail == "Internal_FromEulerRad"
    }

    fn is_internal(call: &Arc<SemanticExpression>, internal_name: &str) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        Self::name_equals(Some(display_name.as_ref()), internal_name)
            || method
                .as_ref()
                .is_some_and(|m| Self::name_equals(Some(m.name.as_ref()), internal_name))
    }

    /// IL2CPP 的 metadata 名、script.json 的 `Type$$Method`、以及 `*_Injected` 都是同一个 API。
    fn name_equals(name: Option<&str>, expected: &str) -> bool {
        let Some(name) = name.filter(|n| !n.is_empty()) else {
            return false;
        };
        if expected.is_empty() {
            return false;
        }
        let colon = name.rfind("::").map(|i| i + 2);
        let dollar = name.rfind("$$").map(|i| i + 2);
        let separator = [colon, dollar].into_iter().flatten().max();
        let mut tail = match separator {
            Some(separator) => &name[separator..],
            None => name,
        };
        if tail.ends_with("_Injected") {
            tail = &tail[..tail.len() - "_Injected".len()];
        }
        tail == expected
    }

    fn is_rad2deg(
        expression: &Arc<SemanticExpression>,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "arm64.dup"
            && !arguments.is_empty()
        {
            current = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
        }
        if matches!(&current.kind, SemanticExpressionKind::Field { key, .. } if key.name.as_ref() == "Rad2Deg")
        {
            return true;
        }
        // NOTE(port): ConstantPoolFolding.IsRadianDegree 本地镜像（见文件头）。
        matches!(&current.kind, SemanticExpressionKind::Constant { .. })
            && Self::is_radian_degree(&current)
    }

    fn is_radian_degree(constant: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
            return false;
        };
        let bits_near = |left: i64, right: i64, slack: i64| {
            let max = if right > i64::MAX - slack {
                i64::MAX
            } else {
                right + slack
            };
            let min = if right < i64::MIN + slack {
                i64::MIN
            } else {
                right - slack
            };
            left >= min && left <= max
        };
        match value {
            ConstValue::F32(number) => {
                let known = (180.0f64 / std::f64::consts::PI) as f32;
                bits_near(
                    number.to_bits() as i32 as i64,
                    known.to_bits() as i32 as i64,
                    2,
                )
            }
            ConstValue::F64(number) => {
                let known = 180.0f64 / std::f64::consts::PI;
                bits_near(number.to_bits() as i64, known.to_bits() as i64, 2)
            }
            _ => SemanticConstants::try_int64_value(value)
                .map(|bits| {
                    let known = (180.0f64 / std::f64::consts::PI) as f32;
                    bits_near(bits, known.to_bits() as i32 as i64, 2)
                })
                .unwrap_or(false),
        }
    }

    fn looks_like_vector(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Call { .. }
        ) && !matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(&expression.ty, TypeConstraint::Float { .. })
            && !matches!(&expression.ty, TypeConstraint::Integer { .. })
    }

    fn local_id(expression: &Arc<SemanticExpression>) -> Option<i32> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn try_axis_offset(expression: &Arc<SemanticExpression>) -> Option<i32> {
        match Self::try_integer(expression) {
            Some(0) => Some(0),
            Some(4) => Some(1),
            Some(8) => Some(2),
            _ => None,
        }
    }

    fn axis_name(name: &str) -> Option<i32> {
        match name {
            "x" => Some(0),
            "y" => Some(1),
            "z" => Some(2),
            _ => None,
        }
    }

    fn try_integer(expression: &Arc<SemanticExpression>) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        match value {
            ConstValue::I32(v) => Some(*v as i64),
            ConstValue::I64(v) => Some(*v),
            ConstValue::U32(v) => Some(*v as i64),
            ConstValue::U64(v) if *v <= i64::MAX as u64 => Some(*v as i64),
            _ => None,
        }
    }
}
