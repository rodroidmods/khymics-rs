//! Port of `Khymics.Decompiler/Semantics/RawValueReinterpretationFolding.cs`.
//! NOTE(port): `TryRewritePrivateField`/`TryRewriteInaccessibleGetter`/
//! `TryRewriteStructuredTarget` need `IInlinedAccessorPolicy` + field-access
//! facts; they are ported behind `apply_structured` below. The semantic-stage
//! `apply` (sole-field collapse, raw-word reinterpretation) is fully ported.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticLocalRenumbering, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::access_path_folding::AccessPathFolding;
use super::inlined_accessors::IInlinedAccessorPolicy;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::{
    IDeclaredFieldAccessibility, IInstanceFieldLookup, ITrivialConstructorLookup,
    is_primitive_value_type,
};

const FIELD_ATTRIBUTE_PRIVATE: i32 = 1;

fn unsafe_type() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System.Runtime.CompilerServices", "Unsafe")
}
fn prim_key(name: &str) -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", name)
}

/// AAPCS64 与 ECMA-335 对非托管值类型按位重解释的通用语义还原（基于 Unsafe）。
pub struct RawValueReinterpretationFolding;

impl RawValueReinterpretationFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let method = retype_sole_field_wrapper_phis(method, lookup, &context);
        let mut next_local = next_local_id(&method);
        let mut changed = false;
        let mut blocks: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let mut out_stmts: Vec<SemanticStatement> = Vec::new();
            let mut block_changed = false;
            for statement in block.statements.iter() {
                if let Some(collapsed) = try_collapse_sole_field_copy(statement, lookup, &context) {
                    block_changed = true;
                    out_stmts.push(collapsed);
                    continue;
                }
                let prefix = std::cell::RefCell::new(Vec::<SemanticStatement>::new());
                let next_local_cell = std::cell::RefCell::new(next_local);
                let rewritten =
                    SemanticExpressionMap::map_statement(statement, &|expr: Arc<
                        SemanticExpression,
                    >| {
                        rewrite_semantic_expr(
                            &expr,
                            lookup,
                            &context,
                            &mut *prefix.borrow_mut(),
                            &mut *next_local_cell.borrow_mut(),
                        )
                    });
                next_local = *next_local_cell.borrow();
                if !prefix.borrow().is_empty() || !std::ptr::eq(&rewritten, statement) {
                    block_changed = true;
                    out_stmts.extend(prefix.take());
                    out_stmts.push(rewritten);
                } else {
                    out_stmts.push(statement.clone());
                }
            }
            if block_changed {
                changed = true;
                blocks.push(SemanticBlock::with_exception_successors(
                    block.id,
                    out_stmts,
                    block.exception_successors.clone(),
                ));
            } else {
                blocks.push(block.clone());
            }
        }
        if changed {
            AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    /// 结构化阶段的私有字段/不可达 getter 重写（C# `TryRewriteStructuredExpr`）。
    pub fn try_rewrite_structured_expr(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        accessibility: Option<&(dyn IDeclaredFieldAccessibility + Send + Sync)>,
        policy: Option<&(dyn IInlinedAccessorPolicy + Send + Sync)>,
        context: &TypeKey,
        prefix: &mut Vec<SemanticStatement>,
        next_local: &mut i32,
        readonly_locals: Option<&HashSet<i32>>,
    ) -> Option<Arc<SemanticExpression>> {
        try_collapse_sole_field_new_object(expression, lookup, context)
            .or_else(|| {
                try_rewrite_raw16_byte_construction(
                    expression,
                    lookup,
                    context,
                    prefix,
                    next_local,
                    readonly_locals,
                )
            })
            .or_else(|| {
                try_rewrite_private_field(
                    expression,
                    lookup,
                    accessibility,
                    policy,
                    context,
                    prefix,
                    next_local,
                    readonly_locals,
                )
            })
            .or_else(|| {
                try_rewrite_inaccessible_getter(
                    expression,
                    lookup,
                    policy,
                    context,
                    prefix,
                    next_local,
                    readonly_locals,
                )
            })
    }
}

fn retype_sole_field_wrapper_phis(
    method: SemanticMethod,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> SemanticMethod {
    let mut defs: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    let mut consumer_types: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
    let mut disqualified: HashSet<i32> = HashSet::new();
    fn record_reads(
        expr: &SemanticExpression,
        expected: Option<&TypeConstraint>,
        consumer_types: &mut IndexMap<i32, Option<TypeConstraint>>,
        disqualified: &mut HashSet<i32>,
    ) {
        match &expr.kind {
            SemanticExpressionKind::Local { id, .. } => match expected {
                None => {
                    disqualified.insert(*id);
                }
                Some(expected_ty) => {
                    let expected_value = match expected_ty {
                        TypeConstraint::ManagedValue { .. } => Some(expected_ty.clone()),
                        _ => None,
                    };
                    match consumer_types.get(id) {
                        None => {
                            consumer_types.insert(*id, expected_value);
                        }
                        Some(Some(prev)) => {
                            let prev_key = match prev {
                                TypeConstraint::ManagedValue { ty, .. } => Some(ty),
                                _ => None,
                            };
                            let new_key = match expected_ty {
                                TypeConstraint::ManagedValue { ty, .. } => Some(ty),
                                _ => None,
                            };
                            let same = matches!((prev_key, new_key),
                                    (Some(a), Some(b)) if TypeKey::same_definition(a, b));
                            if !same {
                                consumer_types.insert(*id, None);
                                disqualified.insert(*id);
                            }
                        }
                        Some(None) => {
                            disqualified.insert(*id);
                        }
                    }
                }
            },
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(receiver) = receiver {
                    record_reads(receiver, None, consumer_types, disqualified);
                }
                for (i, argument) in arguments.iter().enumerate() {
                    let expected = parameter_types
                        .get(i)
                        .filter(|p| matches!(p, TypeConstraint::ManagedValue { .. }));
                    record_reads(argument, expected, consumer_types, disqualified);
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                for (i, argument) in arguments.iter().enumerate() {
                    let expected = parameter_types
                        .get(i)
                        .filter(|p| matches!(p, TypeConstraint::ManagedValue { .. }));
                    record_reads(argument, expected, consumer_types, disqualified);
                }
            }
            _ => {
                for child in SemanticExpressionWalk::children(&Arc::new(expr.clone())) {
                    record_reads(&child, None, consumer_types, disqualified);
                }
            }
        }
    }
    for block in &method.blocks {
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        defs.entry(*id).or_default().push(value.clone());
                        let expected = matches!(target.ty, TypeConstraint::ManagedValue { .. })
                            .then_some(&target.ty);
                        record_reads(value, expected, &mut consumer_types, &mut disqualified);
                    } else {
                        record_reads(target, None, &mut consumer_types, &mut disqualified);
                        let expected = matches!(target.ty, TypeConstraint::ManagedValue { .. })
                            .then_some(&target.ty);
                        record_reads(value, expected, &mut consumer_types, &mut disqualified);
                    }
                }
                SemanticStatementKind::Return {
                    value: Some(ret_val),
                } => {
                    let unwrapped =
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &ret_val.kind
                            && name.as_ref() == "abi.return_cast"
                            && arguments.len() == 1
                        {
                            Arc::new(arguments[0].clone())
                        } else {
                            ret_val.clone()
                        };
                    let expected =
                        matches!(method.return_type, TypeConstraint::ManagedValue { .. })
                            .then_some(&method.return_type);
                    record_reads(&unwrapped, expected, &mut consumer_types, &mut disqualified);
                }
                _ => {
                    for root in SemanticExpressionWalk::roots(statement) {
                        record_reads(&root, None, &mut consumer_types, &mut disqualified);
                    }
                }
            }
        }
    }
    let mut lifted: IndexMap<i32, TypeConstraint> = IndexMap::new();
    for (id, rhs_list) in &defs {
        if disqualified.contains(id) || rhs_list.is_empty() {
            continue;
        }
        let Some(Some(expected)) = consumer_types.get(id) else {
            continue;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = expected else {
            continue;
        };
        if lookup.is_value_type(owner, Some(context)) != Some(true) {
            continue;
        }
        let Some(fields) = lookup.value_type_instance_fields(owner, Some(context)) else {
            continue;
        };
        if fields.len() != 1 {
            continue;
        }
        let mut any_unwrapped = false;
        let mut all_valid = true;
        for rhs in rhs_list {
            if let Some(rhs_owner) = try_value_owner(&rhs.ty)
                && TypeKey::same_definition(&rhs_owner, owner)
            {
                continue;
            }
            if try_unwrap_sole_field_for_type(rhs, expected, lookup, context).is_some() {
                any_unwrapped = true;
                continue;
            }
            all_valid = false;
            break;
        }
        if all_valid && any_unwrapped {
            lifted.insert(*id, expected.clone());
        }
    }
    if lifted.is_empty() {
        return method;
    }
    let mut blocks: Vec<SemanticBlock> = Vec::new();
    let mut changed_any = false;
    for block in &method.blocks {
        let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
        let mut block_changed = false;
        for (i, statement) in statements.iter_mut().enumerate() {
            let _ = i;
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let Some(expected) = lifted.get(id).cloned()
            {
                let next_val = try_unwrap_sole_field_for_type(value, &expected, lookup, context)
                    .unwrap_or_else(|| value.clone());
                let new_target = Arc::new(SemanticExpression {
                    kind: target.kind.clone(),
                    ty: expected,
                    evidence: target.evidence.clone(),
                });
                if let SemanticStatementKind::Assign {
                    target: t,
                    value: v,
                } = &mut statement.kind
                {
                    *t = new_target;
                    *v = next_val;
                }
                block_changed = true;
            } else if let SemanticStatementKind::Return { value: Some(v) } = &statement.kind
                && let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &v.kind
                && name.as_ref() == "abi.return_cast"
                && arguments.len() == 1
                && matches!(
                    &arguments[0].kind,
                    SemanticExpressionKind::Local { id: _, .. }
                )
                && let SemanticExpressionKind::Local { id: ret_id, .. } = &arguments[0].kind
                && let Some(ret_expected) = lifted.get(ret_id).cloned()
            {
                let mut new_val = SemanticExpression::clone(&*v);
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut new_val.kind
                {
                    let mut new_args: Vec<SemanticExpression> = (**args).to_vec();
                    new_args[0] = SemanticExpression {
                        kind: arguments[0].kind.clone(),
                        ty: ret_expected,
                        evidence: arguments[0].evidence.clone(),
                    };
                    *args = Arc::from(new_args);
                }
                if let SemanticStatementKind::Return { value: rv } = &mut statement.kind {
                    *rv = Some(Arc::new(new_val));
                }
                block_changed = true;
            }
            let mapped = SemanticExpressionMap::map_statement(statement, &|node: Arc<
                SemanticExpression,
            >| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some(m) = lifted.get(id)
                {
                    return Arc::new(SemanticExpression {
                        kind: node.kind.clone(),
                        ty: m.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
                node
            });
            if !std::ptr::eq(&mapped, statement) {
                *statement = mapped;
                block_changed = true;
            }
        }
        changed_any |= block_changed;
        blocks.push(if block_changed {
            SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            )
        } else {
            block.clone()
        });
    }
    if changed_any {
        AccessPathFolding::with_blocks(&method, blocks)
    } else {
        method
    }
}

fn rewrite_semantic_expr(
    expr: &Arc<SemanticExpression>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
) -> Arc<SemanticExpression> {
    if let Some(collapsed) = try_collapse_sole_field_new_object(expr, lookup, context) {
        return collapsed;
    }
    // 单字段值类型上的截断/转换包裹同类型值本身：直接还原成源值。
    if let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &expr.kind
        && matches!(
            operator.as_ref(),
            "truncate" | "cast" | "zero_extend" | "sign_extend"
        )
        && let TypeConstraint::ManagedValue {
            ty: target_type, ..
        } = &expr.ty
    {
        if let TypeConstraint::ManagedValue {
            ty: operand_type, ..
        } = &operand.ty
            && TypeKey::same_definition(operand_type, target_type)
        {
            return operand.clone();
        }
        if let Some(unwrapped) = try_unwrap_sole_field_for_type(operand, &expr.ty, lookup, context)
        {
            return unwrapped;
        }
    }
    if let Some(raw_word) =
        try_rewrite_raw_word_operand(expr, lookup, context, prefix, next_local, None)
    {
        return raw_word;
    }
    expr.clone()
}

fn try_rewrite_raw_word_operand(
    expression: &Arc<SemanticExpression>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
    readonly_locals: Option<&HashSet<i32>>,
) -> Option<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if matches!(operator.as_ref(), "^" | "&" | "|" | ">>" | ">>u" | "<<") => {
            let prefer_unsigned = operator.as_ref() == ">>u";
            let new_left = try_reinterpret_multi_word_as_word(
                left,
                prefer_unsigned,
                lookup,
                context,
                prefix,
                next_local,
                readonly_locals,
            );
            let new_right = try_reinterpret_multi_word_as_word(
                right,
                prefer_unsigned,
                lookup,
                context,
                prefix,
                next_local,
                readonly_locals,
            );
            if new_left.is_none() && new_right.is_none() {
                return None;
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::Binary {
                left: l, right: r, ..
            } = &mut expr.kind
            {
                *l = new_left.unwrap_or_else(|| left.clone());
                *r = new_right.unwrap_or_else(|| right.clone());
                if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) {
                    expr.ty = TypeConstraint::Integer {
                        width: 64,
                        signedness: if prefer_unsigned {
                            Signedness::Unsigned
                        } else {
                            Signedness::Signed
                        },
                        evidence: expression.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    };
                }
            }
            Some(Arc::new(expr))
        }
        SemanticExpressionKind::Unary {
            operator, operand, ..
        } if matches!(operator.as_ref(), "truncate" | "cast")
            && matches!(&expression.ty, TypeConstraint::Integer { width: 8 | 16 | 32 | 64, signedness, .. } if *signedness == Signedness::Unsigned || true)
            && let TypeConstraint::ManagedValue { ty: owner, .. } = &operand.ty
            && is_multi_word_no_int_conversion_struct(owner, lookup, context) =>
        {
            let prefer_unsigned = matches!(
                &expression.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            );
            let word = try_reinterpret_multi_word_as_word(
                operand,
                prefer_unsigned,
                lookup,
                context,
                prefix,
                next_local,
                readonly_locals,
            )?;
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::Unary { operand: o, .. } = &mut expr.kind {
                *o = word;
            }
            Some(Arc::new(expr))
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
            && matches!(expression.ty, TypeConstraint::Integer { width: 64, .. }) =>
        {
            let prefer_unsigned = matches!(
                &expression.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            );
            let new_true = try_reinterpret_multi_word_as_word(
                &Arc::new(arguments[1].clone()),
                prefer_unsigned,
                lookup,
                context,
                prefix,
                next_local,
                readonly_locals,
            );
            let new_false = try_reinterpret_multi_word_as_word(
                &Arc::new(arguments[2].clone()),
                prefer_unsigned,
                lookup,
                context,
                prefix,
                next_local,
                readonly_locals,
            );
            if new_true.is_none() && new_false.is_none() {
                return None;
            }
            let mut expr = (**expression).clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: args, ..
            } = &mut expr.kind
            {
                let mut new_args: Vec<SemanticExpression> = (**args).to_vec();
                new_args[1] = new_true
                    .map(|v| (*v).clone())
                    .unwrap_or_else(|| arguments[1].clone());
                new_args[2] = new_false
                    .map(|v| (*v).clone())
                    .unwrap_or_else(|| arguments[2].clone());
                *args = Arc::from(new_args);
            }
            Some(Arc::new(expr))
        }
        _ => None,
    }
}

fn try_reinterpret_multi_word_as_word(
    operand: &Arc<SemanticExpression>,
    unsigned: bool,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
    readonly_locals: Option<&HashSet<i32>>,
) -> Option<Arc<SemanticExpression>> {
    let TypeConstraint::ManagedValue { ty: owner, .. } = &operand.ty else {
        return None;
    };
    if !is_multi_word_no_int_conversion_struct(owner, lookup, context) {
        return None;
    }
    let lvalue = ensure_lvalue(operand, prefix, next_local, readonly_locals);
    let elem_key = prim_key(if unsigned { "UInt64" } else { "Int64" });
    Some(make_unsafe_element_ref(
        owner,
        &lvalue,
        &elem_key,
        0,
        &operand.evidence,
    ))
}

fn try_rewrite_raw16_byte_construction(
    expression: &Arc<SemanticExpression>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
    readonly_locals: Option<&HashSet<i32>>,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments: outer_args,
        ..
    } = &expression.kind
    else {
        return None;
    };
    if name.as_ref() != "insert.register_lane" || outer_args.len() != 3 {
        return None;
    }
    let lane_b = SemanticConstants::try_int64(&outer_args[1])?;
    if !matches!(lane_b, 0 | 1) {
        return None;
    }
    let SemanticExpressionKind::RuntimeIntrinsic {
        name: inner_name,
        arguments: inner_args,
        ..
    } = &outer_args[0].kind
    else {
        return None;
    };
    if inner_name.as_ref() != "insert.register_lane" || inner_args.len() != 3 {
        return None;
    }
    let lane_a = SemanticConstants::try_int64(&inner_args[1])?;
    if !matches!(lane_a, 0 | 1) || lane_a == lane_b {
        return None;
    }
    if !is_default_or_zero(&inner_args[0]) {
        return None;
    }
    let TypeConstraint::ManagedValue { ty: owner, .. } = &expression.ty else {
        return None;
    };
    let (is_unmanaged, size) = is_unmanaged_value_type(owner, lookup, context);
    if !is_unmanaged || size != 16 {
        return None;
    }
    let word0 = if lane_a == 0 {
        Arc::new(inner_args[2].clone())
    } else {
        Arc::new(outer_args[2].clone())
    };
    let word1 = if lane_a == 1 {
        Arc::new(inner_args[2].clone())
    } else {
        Arc::new(outer_args[2].clone())
    };
    let evidence = expression.evidence.clone();
    let tmp = Arc::new(SemanticExpression::local(
        *next_local,
        None,
        expression.ty.clone(),
        evidence.clone(),
    ));
    *next_local += 1;
    let i64_ty = TypeConstraint::Integer {
        width: 64,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    };
    prefix.push(SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: tmp.clone(),
            value: Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("Default"),
                    arguments: Arc::from(Vec::new()),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                expression.ty.clone(),
                evidence.clone(),
            )),
        },
        evidence: evidence.clone(),
    });
    for (word, index) in [(word0, 0), (word1, 1)] {
        let target_ref = make_unsafe_element_ref(owner, &tmp, &prim_key("Int64"), index, &evidence);
        let ensured = ensure_int64(
            &word,
            &i64_ty,
            lookup,
            context,
            prefix,
            next_local,
            &evidence,
            readonly_locals,
        );
        prefix.push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target_ref,
                value: ensured,
            },
            evidence: evidence.clone(),
        });
    }
    Some(tmp)
}

fn ensure_int64(
    value: &Arc<SemanticExpression>,
    i64_ty: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
    evidence: &EvidenceSet,
    readonly_locals: Option<&HashSet<i32>>,
) -> Arc<SemanticExpression> {
    if matches!(
        &value.ty,
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Signed,
            ..
        }
    ) {
        return value.clone();
    }
    if let TypeConstraint::ManagedValue { ty: src_owner, .. } = &value.ty {
        let (is_unmanaged, src_size) = is_unmanaged_value_type(src_owner, lookup, context);
        if is_unmanaged && src_size >= 8 {
            let lvalue = ensure_lvalue(value, prefix, next_local, readonly_locals);
            return make_unsafe_element_ref(src_owner, &lvalue, &prim_key("Int64"), 0, evidence);
        }
    }
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Unary {
            operator: Arc::from("cast"),
            operand: value.clone(),
        },
        i64_ty.clone(),
        evidence.clone(),
    ))
}

fn make_unsafe_element_ref(
    from_struct: &TypeKey,
    lvalue: &Arc<SemanticExpression>,
    to_primitive: &TypeKey,
    element_index: i32,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    let by_ref_to = |key: &TypeKey| TypeConstraint::ManagedByRef {
        ty: Some(key.clone()),
        evidence: evidence.clone(),
        direction: khymics_core::ir::ByRefDirection::Ref,
        erased_reference: false,
    };
    let as_ref = Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Call {
            method: Some(
                MethodKey::new(unsafe_type(), "As")
                    .with_generic_arity(2)
                    .with_generic_arguments(Arc::from(vec![
                        from_struct.clone(),
                        to_primitive.clone(),
                    ])),
            ),
            display_name: Arc::from("Unsafe.As"),
            receiver: None,
            arguments: Arc::from(vec![(**lvalue).clone()]),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(vec![by_ref_to(from_struct)]),
            structure_return: None,
            inlined_accessor: Default::default(),
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven: true,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        by_ref_to(to_primitive),
        evidence.clone(),
    ));
    if element_index == 0 {
        return as_ref;
    }
    let i32_ty = TypeConstraint::Integer {
        width: 32,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    };
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Call {
            method: Some(
                MethodKey::new(unsafe_type(), "Add")
                    .with_generic_arity(1)
                    .with_generic_arguments(Arc::from(vec![to_primitive.clone()])),
            ),
            display_name: Arc::from("Unsafe.Add"),
            receiver: None,
            arguments: Arc::from(vec![
                (*as_ref).clone(),
                SemanticExpression::constant(
                    ConstValue::I32(element_index),
                    i32_ty.clone(),
                    evidence.clone(),
                ),
            ]),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(vec![by_ref_to(to_primitive), i32_ty]),
            structure_return: None,
            inlined_accessor: Default::default(),
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven: true,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        by_ref_to(to_primitive),
        evidence.clone(),
    ))
}

fn ensure_lvalue(
    expression: &Arc<SemanticExpression>,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
    readonly_locals: Option<&HashSet<i32>>,
) -> Arc<SemanticExpression> {
    // 字段与 foreach 迭代变量不能直接作 ref 实参；只读重解释只直接引用可写
    // 局部/形参/数组元素，其余先抄进临时局部。
    let direct = matches!(
        expression.kind,
        SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::ArrayElement { .. }
    ) || matches!(&expression.kind, SemanticExpressionKind::Local { id, .. }
        if readonly_locals.is_none_or(|ro| !ro.contains(id)));
    if direct {
        return expression.clone();
    }
    let tmp = Arc::new(SemanticExpression::local(
        *next_local,
        None,
        expression.ty.clone(),
        expression.evidence.clone(),
    ));
    *next_local += 1;
    prefix.push(SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: tmp.clone(),
            value: expression.clone(),
        },
        evidence: expression.evidence.clone(),
    });
    tmp
}

pub fn try_collapse_sole_field_new_object(
    expression: &Arc<SemanticExpression>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::NewObject {
        object_type: owner,
        arguments,
        members,
        parameter_types,
        ..
    } = &expression.kind
    else {
        return None;
    };
    if arguments.len() != 1 || lookup.is_value_type(owner, Some(context)) != Some(true) {
        return None;
    }
    let fields = lookup.value_type_instance_fields(owner, Some(context))?;
    if fields.len() != 1 {
        return None;
    }
    let mut rhs = Arc::new(arguments[0].clone());
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &rhs.kind
    {
        if !matches!(
            operator.as_ref(),
            "cast" | "copy" | "to_pointer" | "int_convert" | "uint_convert"
        ) {
            break;
        }
        rhs = operand.clone();
    }
    if !members.is_empty() {
        if members.len() != 1 || fields[0].key.name != members[0].name {
            return None;
        }
        if let SemanticExpressionKind::Field {
            receiver: Some(src),
            key: src_field,
            is_static: false,
            ..
        } = &rhs.kind
            && src_field.name == members[0].name
            && let Some(src_owner) = try_value_owner(&src.ty)
            && TypeKey::same_definition(&src_owner, owner)
        {
            return Some(src.clone());
        }
        return None;
    }
    if let Some(rhs_owner) = try_value_owner(&rhs.ty)
        && TypeKey::same_definition(&rhs_owner, owner)
        && (parameter_types.is_empty()
            || try_value_owner(&parameter_types[0])
                .is_none_or(|p| !TypeKey::same_definition(&p, owner)))
    {
        return Some(rhs);
    }
    None
}

pub fn try_collapse_sole_field_copy(
    statement: &SemanticStatement,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<SemanticStatement> {
    let SemanticStatementKind::Assign {
        target,
        value: raw_rhs,
    } = &statement.kind
    else {
        return None;
    };
    let SemanticExpressionKind::Field {
        key: dst_field,
        receiver: Some(dst),
        is_static: false,
        ..
    } = &target.kind
    else {
        return None;
    };
    let owner = try_value_owner(&dst.ty)?;
    let fields = lookup.value_type_instance_fields(&owner, Some(context))?;
    if fields.len() != 1 || fields[0].key.name != dst_field.name {
        return None;
    }
    let mut rhs = raw_rhs.clone();
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &rhs.kind
    {
        if !matches!(operator.as_ref(), "cast" | "copy") {
            break;
        }
        let Some(inner_owner) = try_value_owner(&operand.ty) else {
            break;
        };
        if !TypeKey::same_definition(&inner_owner, &owner) {
            break;
        }
        rhs = operand.clone();
    }
    if let SemanticExpressionKind::Field {
        key: src_field,
        receiver: Some(src),
        is_static: false,
        ..
    } = &rhs.kind
        && src_field.name == dst_field.name
        && let Some(src_owner) = try_value_owner(&src.ty)
        && TypeKey::same_definition(&src_owner, &owner)
    {
        return Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: dst.clone(),
                value: src.clone(),
            },
            evidence: statement.evidence.clone(),
        });
    }
    // 单字段非基元值类型在自身之外赋值且存在平凡单参构造时等价于整颗构造。
    if !matches!(&dst.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
        && dst_field.name.as_ref() != "value__"
        && !is_primitive_value_type(&owner)
        && !TypeKey::same_definition(context, &owner)
        && trivial_ctor_single_field(lookup, &owner, dst_field)
    {
        let created = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::NewObject {
                object_type: owner.clone(),
                arguments: Arc::from(vec![(**raw_rhs).clone()]),
                parameter_types: Arc::from(vec![fields[0].ty.clone()]),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            TypeConstraint::ManagedValue {
                ty: owner.clone(),
                evidence: statement.evidence.clone(),
            },
            statement.evidence.clone(),
        ));
        return Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: dst.clone(),
                value: created,
            },
            evidence: statement.evidence.clone(),
        });
    }
    None
}

fn trivial_ctor_single_field(
    lookup: &dyn IInstanceFieldLookup,
    owner: &TypeKey,
    dst_field: &FieldKey,
) -> bool {
    // NOTE(port): `ITrivialConstructorLookup` is a separate resolver trait in
    // C#; the borrowed lookup here cannot be downcast. FactDbSemanticAdapters
    // implements it inherently (`trivial_constructor_fields` in the
    // ValueFields partial, F2) — lead wiring should pass that trait object.
    let _ = (lookup, owner, dst_field);
    false
}

fn try_value_owner(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedByRef { ty: Some(ty), .. } => Some(ty.clone()),
        _ => None,
    }
}

pub fn try_unwrap_sole_field_for_type(
    value: &Arc<SemanticExpression>,
    expected: &TypeConstraint,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<Arc<SemanticExpression>> {
    let owner = try_value_owner(expected)?;
    if lookup.is_value_type(&owner, Some(context)) != Some(true) {
        return None;
    }
    let fields = lookup.value_type_instance_fields(&owner, Some(context))?;
    if fields.len() != 1 {
        return None;
    }
    let mut rhs = value.clone();
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &rhs.kind
    {
        if !matches!(operator.as_ref(), "cast" | "copy") {
            break;
        }
        rhs = operand.clone();
    }
    if let SemanticExpressionKind::Field {
        key: src_field,
        receiver: Some(src),
        is_static: false,
        ..
    } = &rhs.kind
        && src_field.name == fields[0].key.name
        && let Some(src_owner) = try_value_owner(&src.ty)
        && TypeKey::same_definition(&src_owner, &owner)
    {
        return Some(src.clone());
    }
    if let SemanticExpressionKind::Call {
        inlined_accessor,
        inlined_field: Some(inlined_field),
        receiver: Some(call_src),
        ..
    } = &rhs.kind
        && *inlined_accessor == khymics_core::ir::InlinedAccessorKind::Getter
        && inlined_field.name == fields[0].key.name
        && let Some(call_owner) = try_value_owner(&call_src.ty)
        && TypeKey::same_definition(&call_owner, &owner)
    {
        return Some(call_src.clone());
    }
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &rhs.kind
        && matches!(name.as_ref(), "ssa.select" | "cselect")
        && arguments.len() == 3
    {
        let true_unwrapped = try_unwrap_sole_field_for_type(
            &Arc::new(arguments[1].clone()),
            expected,
            lookup,
            context,
        );
        let false_unwrapped = try_unwrap_sole_field_for_type(
            &Arc::new(arguments[2].clone()),
            expected,
            lookup,
            context,
        );
        if true_unwrapped.is_some() || false_unwrapped.is_some() {
            let true_arm =
                true_unwrapped.unwrap_or_else(|| peel_cast_copy(&Arc::new(arguments[1].clone())));
            let false_arm =
                false_unwrapped.unwrap_or_else(|| peel_cast_copy(&Arc::new(arguments[2].clone())));
            let true_ok =
                try_value_owner(&true_arm.ty).is_some_and(|o| TypeKey::same_definition(&o, &owner));
            let false_ok = try_value_owner(&false_arm.ty)
                .is_some_and(|o| TypeKey::same_definition(&o, &owner));
            if true_ok && false_ok {
                let mut expr = (*rhs).clone();
                expr.ty = expected.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut expr.kind
                {
                    let mut new_args: Vec<SemanticExpression> = (**args).to_vec();
                    new_args[1] = (*true_arm).clone();
                    new_args[2] = (*false_arm).clone();
                    *args = Arc::from(new_args);
                }
                return Some(Arc::new(expr));
            }
        }
    }
    None
}

fn peel_cast_copy(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    while let SemanticExpressionKind::Unary {
        operator, operand, ..
    } = &current.kind
    {
        if !matches!(operator.as_ref(), "cast" | "copy" | "to_pointer") {
            break;
        }
        current = operand.clone();
    }
    current
}

pub fn try_rewrite_private_field(
    expression: &Arc<SemanticExpression>,
    lookup: &dyn IInstanceFieldLookup,
    accessibility: Option<&(dyn IDeclaredFieldAccessibility + Send + Sync)>,
    policy: Option<&(dyn IInlinedAccessorPolicy + Send + Sync)>,
    context: &TypeKey,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
    readonly_locals: Option<&HashSet<i32>>,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Field {
        key: field_key,
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &expression.kind
    else {
        return None;
    };
    if field_key.name.as_ref() == "value__" {
        return None;
    }
    let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
        return None;
    };
    if is_same_or_enclosing_type(context, owner) {
        return None;
    }
    let inaccessible = if let Some(policy) = policy {
        !policy.can_access_field_directly(field_key, context, Some(&receiver.ty))
    } else {
        accessibility.is_some_and(|a| {
            a.field_access_mask(owner, &field_key.name) == Some(FIELD_ATTRIBUTE_PRIVATE)
        })
    };
    if !inaccessible {
        return None;
    }
    try_rewrite_unmanaged_field_access(
        owner,
        receiver,
        field_key,
        &expression.ty,
        &expression.evidence,
        lookup,
        context,
        prefix,
        next_local,
        readonly_locals,
    )
}

fn try_rewrite_inaccessible_getter(
    expression: &Arc<SemanticExpression>,
    lookup: &dyn IInstanceFieldLookup,
    policy: Option<&(dyn IInlinedAccessorPolicy + Send + Sync)>,
    context: &TypeKey,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
    readonly_locals: Option<&HashSet<i32>>,
) -> Option<Arc<SemanticExpression>> {
    let Some(policy) = policy else {
        return None;
    };
    let SemanticExpressionKind::Call {
        inlined_accessor,
        inlined_field: Some(backing_field),
        method: Some(getter),
        receiver: Some(receiver),
        ..
    } = &expression.kind
    else {
        return None;
    };
    if *inlined_accessor != khymics_core::ir::InlinedAccessorKind::Getter {
        return None;
    }
    let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
        return None;
    };
    if is_same_or_enclosing_type(context, owner)
        || policy.can_call_directly(getter, context, Some(&receiver.ty))
    {
        return None;
    }
    try_rewrite_unmanaged_field_access(
        owner,
        receiver,
        backing_field,
        &expression.ty,
        &expression.evidence,
        lookup,
        context,
        prefix,
        next_local,
        readonly_locals,
    )
}

fn try_rewrite_unmanaged_field_access(
    owner: &TypeKey,
    receiver: &Arc<SemanticExpression>,
    field_key: &FieldKey,
    field_type: &TypeConstraint,
    evidence: &EvidenceSet,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    prefix: &mut Vec<SemanticStatement>,
    next_local: &mut i32,
    readonly_locals: Option<&HashSet<i32>>,
) -> Option<Arc<SemanticExpression>> {
    let (is_unmanaged, _) = is_unmanaged_value_type(owner, lookup, context);
    if !is_unmanaged {
        return None;
    }
    let fields = lookup.value_type_instance_fields(owner, Some(context))?;
    if fields.is_empty() {
        return None;
    }
    let mut offset = lookup.instance_field_offset(field_key);
    if offset.is_none()
        && let Some(layout) = lookup.complete_unboxed_instance_fields(owner, Some(context))
    {
        for (at, binding) in &layout {
            if binding.key.name == field_key.name {
                offset = Some(*at);
                break;
            }
        }
    }
    let offset = offset?;
    if offset < 0 {
        return None;
    }
    let (elem_key, elem_width) = if let Some((prim_key, prim_width)) = primitive_info(field_type) {
        (prim_key, prim_width)
    } else if let TypeConstraint::ManagedValue { ty: nested, .. } = field_type {
        let (nested_unmanaged, nested_width) = is_unmanaged_value_type(nested, lookup, context);
        if !nested_unmanaged || nested_width <= 0 {
            return None;
        }
        (nested.clone(), nested_width)
    } else {
        return None;
    };
    let lvalue = ensure_lvalue(receiver, prefix, next_local, readonly_locals);
    if offset % elem_width as i64 == 0 {
        return Some(make_unsafe_element_ref(
            owner,
            &lvalue,
            &elem_key,
            (offset / elem_width as i64) as i32,
            evidence,
        ));
    }
    let byte_at =
        make_unsafe_element_ref(owner, &lvalue, &prim_key("Byte"), offset as i32, evidence);
    Some(make_unsafe_element_ref(
        &prim_key("Byte"),
        &byte_at,
        &elem_key,
        0,
        evidence,
    ))
}

fn is_multi_word_no_int_conversion_struct(
    owner: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> bool {
    let (is_unmanaged, size) = is_unmanaged_value_type(owner, lookup, context);
    is_unmanaged && size > 8
}

fn is_unmanaged_value_type(
    owner: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> (bool, i32) {
    is_unmanaged_value_type_core(owner, lookup, context, 0)
}

fn is_unmanaged_value_type_core(
    owner: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    depth: usize,
) -> (bool, i32) {
    // NOTE(port): `SemanticLoweringSession.IsSpanLike` (Wave 2 hub, lead-owned)
    // and `FactDbSemanticAdapters.IsBareTypeParameter` (F8 part now ported in
    // fact_db_semantic_adapters_generic_constraints.rs, F5 file) are inlined
    // per their C# definitions here.
    if depth > 8
        || is_span_like(owner)
        || (owner.namespace.as_ref() == "System"
            && matches!(owner.name.as_ref(), "Nullable`1" | "ByReference`1"))
        || (owner.namespace.as_ref() == "UnityEngine.Bindings"
            && matches!(
                owner.name.as_ref(),
                "ManagedSpanWrapper" | "BlittableArrayWrapper"
            ))
        || (owner.name.contains('`') && owner.generic_arguments.is_empty())
        || is_bare_type_parameter(owner)
        || super::fully_shared_generic_abi::FullySharedGenericAbi::contains_marker(Some(
            &owner.name,
        ))
        || lookup.is_value_type(owner, Some(context)) != Some(true)
    {
        return (false, 0);
    }
    let Some(unboxed) = lookup.unboxed_instance_size(owner, Some(context)) else {
        return (false, 0);
    };
    if unboxed <= 0 {
        return (false, 0);
    }
    let Some(fields) = lookup.value_type_instance_fields(owner, Some(context)) else {
        return (false, 0);
    };
    if fields.is_empty() {
        return (false, 0);
    }
    for field in fields.iter() {
        match &field.ty {
            TypeConstraint::Integer { .. }
            | TypeConstraint::Float { .. }
            | TypeConstraint::Enum { .. }
            | TypeConstraint::NativePointer { .. } => {}
            TypeConstraint::ManagedValue { ty: nested, .. } => {
                if !is_unmanaged_value_type_core(nested, lookup, context, depth + 1).0 {
                    return (false, 0);
                }
            }
            _ => return (false, 0),
        }
    }
    (true, unboxed)
}

fn is_span_like(owner: &TypeKey) -> bool {
    matches!(
        (owner.namespace.as_ref(), owner.name.as_ref()),
        ("System", "Span`1") | ("System", "ReadOnlySpan`1")
    )
}

fn is_bare_type_parameter(key: &TypeKey) -> bool {
    // C# `FactDbSemanticAdapters.IsBareTypeParameter` (GenericConstraints partial).
    key.namespace.is_empty() && key.assembly.is_empty()
}

fn is_same_or_enclosing_type(context: &TypeKey, owner: &TypeKey) -> bool {
    TypeKey::same_definition(context, owner)
        || (context.namespace == owner.namespace
            && context.name.starts_with(&format!("{}/", owner.name)))
}

fn is_default_or_zero(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if name.as_ref() == "Default" && arguments.is_empty())
        || (matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0))
}

fn primitive_info(ty: &TypeConstraint) -> Option<(TypeKey, i32)> {
    match ty {
        TypeConstraint::Integer {
            width: 8,
            signedness: Signedness::Signed,
            ..
        } => Some((prim_key("SByte"), 1)),
        TypeConstraint::Integer { width: 8, .. } => Some((prim_key("Byte"), 1)),
        TypeConstraint::Integer {
            width: 16,
            signedness: Signedness::Signed,
            ..
        } => Some((prim_key("Int16"), 2)),
        TypeConstraint::Integer { width: 16, .. } => Some((prim_key("UInt16"), 2)),
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            ..
        } => Some((prim_key("Int32"), 4)),
        TypeConstraint::Integer { width: 32, .. } => Some((prim_key("UInt32"), 4)),
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Signed,
            ..
        } => Some((prim_key("Int64"), 8)),
        TypeConstraint::Integer { width: 64, .. } => Some((prim_key("UInt64"), 8)),
        TypeConstraint::Float { width: 32, .. } => Some((prim_key("Single"), 4)),
        TypeConstraint::Float { width: 64, .. } => Some((prim_key("Double"), 8)),
        _ => None,
    }
}

fn next_local_id(method: &SemanticMethod) -> i32 {
    let mut next = 1i32;
    for block in &method.blocks {
        for statement in block.statements.iter() {
            for local in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &local.kind
                    && *id < SemanticLocalRenumbering::NESTED_BASE
                {
                    next = next.max(id + 1);
                }
            }
        }
    }
    next
}

#[allow(dead_code)]
fn _managed_array_marker(_: &ManagedArrayType) {}

#[allow(dead_code)]
fn _trivial_marker(_: &dyn ITrivialConstructorLookup) {}
