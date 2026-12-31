//! Port of `Khymics.Decompiler/Structuring/StructuredInlinedValueMethodPass.cs` (3802 lines):
//! 被内联的有返回值的小方法写回调用：式子里读了从当前类型访问不到的成员（私有字段、私有方法），源码不可能这么写，它一定来自被 clang 内联的方法
//! （`Instance.GetItem(2).Num` 是 `GetItemNum(2)`、`item._data & 3` 是 `item.Stars`）。
//! 候选是成员声明类型（及接收者类型到它的继承链）上可访问的、有返回值的小方法；候选自己的函数体（单块，单赋值临时代入之后的 return 式子）当模板，
//! 和这个式子逐节点比：this、形参绑定到对应的子式（同一形参再次出现时要结构相同），字段、方法按元数据身份比。完全对上才换成一次调用。
//! 语句级的、没有返回值的内联由 `CalleeOutliningFolding` 处理。判据只来自访问性、元数据身份和被调方自己的代码。
//!
//! NOTE(port): C# `ConditionalWeakTable<SemanticMethod, Box>` 模板缓存无 Rust 等价面；
//! `Template`/`StructuredTemplate` 的结果是纯函数，改每次现算（结果逐字相同）。
//! NOTE(port): C# 以 `ReferenceEqualityComparer` 按语句引用建的字典（`SetterThroughJoin` 的
//! `arguments`、`ConstructorThroughJoin` 的 `rewrittenDefs`）在 Rust 以结构相等匹配代替
//! （`SemanticStatement` 克隆面没有稳定引用身份）；重复的等值语句会一并命中。
//! NOTE(port): `Emit.CSharpTypeRenderer.RenderName` 尚未落地，`type_render_name` 暂以
//! `semantics::semantic_dump::type_name` 为桩（与 `pass_hits.rs` 同口径），Emit 波次落地后换回。
//! NOTE(port): 构造/call 的 `with`-式节点更换以「克隆节点改字段」镜像；`InlinedAccessor`/
//! `InlinedField` 在构造时填入。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use super::structuring_options::StructuredResugaringContext;
use crate::semantics::semantic_resolvers::ValueTypeField;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::SemanticExpressionMap as CoreMap;
use khymics_core::ir::SemanticExpressionRewrite;
use khymics_core::ir::SemanticExpressionWalk as CoreWalk;
use khymics_core::ir::{
    CallDispatch, CollectionInitializerItem, ConstValue, InlinedAccessorKind, SemanticBlock,
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::flow_equivalence::{FlowEquivalence, StructuralEquality};
use crate::semantics::allocation_ctor_folding::AllocationCtorFolding;
use crate::semantics::callee_outlining::CalleeOutliningFolding;
use crate::semantics::callee_outlining_facts::{
    ICalleeOutliningFacts, OutliningCandidate, OutliningMember,
};
use crate::semantics::inlined_accessors::{InlinedAccessorBodies, InlinedAccessorPurity};
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::leftover_allocation_folding::UNINITIALIZED_NAME;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;
use crate::semantics::semantic_resolvers::is_primitive_value_type;
use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::expression_inlining_pass::ExpressionInliningPass;
use super::scalarized_value_merge::ScalarizedValueMerge;
use super::structured_ast::{CatchClause, StructuredStatement};
use super::structured_blocks::StructuredBlocks;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_remainder_pass::StructuredRemainderPass;
use super::structuring_options::IStructuredResugaringPass;

/// C# 常量：`MaximumDepth = 6`。
const MAXIMUM_DEPTH: i32 = 6;
/// C# 常量：`MaximumStructuredTemplateBytes = 160`（`StructuredLine` 的代码字节数预算）。
#[allow(dead_code)]
const MAXIMUM_STRUCTURED_TEMPLATE_BYTES: i32 = 160;

fn trace_named_getter_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_NAMEDGETTER") == Some("1"))
}

fn trace_initializer_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_INITCTOR") == Some("1"))
}

fn trace_inlined_ctor_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_INLINED_CTOR") == Some("1"))
}

/// NOTE(port): `Emit.CSharpTypeRenderer.RenderName` 桩。
fn type_render_name(ty: &TypeConstraint) -> String {
    crate::semantics::semantic_dump::type_name(ty)
}

#[allow(dead_code)]
fn wrap(value: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(value.clone())
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn is_local(expression: &SemanticExpression, id: i32) -> bool {
    local_id(expression) == Some(id)
}

fn param_index(expression: &SemanticExpression) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Parameter { index, .. } => *index,
        _ => -1,
    }
}

fn plain_name(name: &str) -> String {
    let stripped = if let Some(rest) = name.strip_prefix("m_") {
        rest
    } else {
        name.trim_start_matches('_')
    };
    stripped.to_lowercase()
}

fn is_numeric_binary_operator(op: &str) -> bool {
    matches!(
        op,
        "+" | "-"
            | "*"
            | "/"
            | "%"
            | "&"
            | "|"
            | "^"
            | "<<"
            | ">>"
            | ">>u"
            | "+f"
            | "-f"
            | "*f"
            | "/f"
            | "<"
            | "<="
            | ">"
            | ">="
            | "<u"
            | "<=u"
            | ">u"
            | ">=u"
    )
}

fn is_numeric_unary_operator(op: &str) -> bool {
    matches!(
        op,
        "-" | "~"
            | "neg"
            | "fneg"
            | "int_convert"
            | "uint_convert"
            | "float_convert"
            | "sign_extend"
            | "zero_extend"
            | "truncate"
    )
}

fn ordered_parameters(body: &SemanticMethod) -> Vec<SemanticExpression> {
    let mut parameters: Vec<SemanticExpression> = body
        .parameters
        .iter()
        .filter(|p| param_index(p) >= 0)
        .cloned()
        .collect();
    parameters.sort_by_key(param_index);
    parameters
}

fn constant_zero(ty: TypeConstraint, evidence: EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::I32(0),
            written_to_register: false,
        },
        ty,
        evidence,
    })
}

fn call_new(
    method: MethodKey,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
    parameter_types: Arc<[TypeConstraint]>,
) -> Arc<SemanticExpression> {
    let display_name = method.name.clone();
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: Some(method),
            display_name,
            dispatch: CallDispatch::Direct,
            receiver,
            arguments: Arc::from(arguments),
            parameter_types,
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
    })
}

fn call_new_accessor(
    method: MethodKey,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
    parameter_types: Arc<[TypeConstraint]>,
    accessor: InlinedAccessorKind,
    inlined_field: Option<FieldKey>,
) -> Arc<SemanticExpression> {
    let mut node = call_new(method, receiver, arguments, ty, evidence, parameter_types);
    let expr = Arc::make_mut(&mut node);
    if let SemanticExpressionKind::Call {
        inlined_accessor,
        inlined_field: field_slot,
        ..
    } = &mut expr.kind
    {
        *inlined_accessor = accessor;
        *field_slot = inlined_field;
    }
    node
}

fn new_object_new(
    object_type: &TypeKey,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
    parameter_types: Arc<[TypeConstraint]>,
    members: Arc<[FieldKey]>,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: object_type.clone(),
            arguments: Arc::from(arguments),
            parameter_types,
            members,
            collection_items: Arc::from(Vec::<CollectionInitializerItem>::new()),
        },
        ty,
        evidence,
    })
}

fn field_new(
    key: &FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: key.clone(),
            receiver,
            is_static,
        },
        ty,
        evidence,
    })
}

fn local_new(
    id: i32,
    name: Option<Arc<str>>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id,
            preferred_name: name,
            ssa_identity: 0,
        },
        ty,
        evidence,
    })
}

fn parameter_new(
    index: i32,
    name: Arc<str>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Parameter { index, name },
        ty,
        evidence,
    })
}

fn binary_new(
    operator: &str,
    left: &Arc<SemanticExpression>,
    right: &Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left: left.clone(),
            right: right.clone(),
        },
        ty,
        evidence,
    })
}

fn unary_new(
    operator: &str,
    operand: &Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Unary {
            operator: Arc::from(operator),
            operand: operand.clone(),
        },
        ty,
        evidence,
    })
}

fn intrinsic_new(
    name: &str,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(name),
            arguments: Arc::from(arguments),
            access: None,
            is_slot_address: false,
            access_width: 0,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
            usage_method: None,
            usage_field: None,
        },
        ty,
        evidence,
    })
}

fn with_ty(node: &Arc<SemanticExpression>, ty: TypeConstraint) -> Arc<SemanticExpression> {
    let mut node = node.clone();
    Arc::make_mut(&mut node).ty = ty;
    node
}

fn with_arguments(
    node: &Arc<SemanticExpression>,
    arguments: Arc<[SemanticExpression]>,
) -> Arc<SemanticExpression> {
    let mut node = node.clone();
    if let SemanticExpressionKind::Call {
        arguments: slot, ..
    } = &mut Arc::make_mut(&mut node).kind
    {
        *slot = arguments;
    }
    node
}

fn with_receiver(
    node: &Arc<SemanticExpression>,
    receiver: Option<Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut node = node.clone();
    if let SemanticExpressionKind::Call { receiver: slot, .. } = &mut Arc::make_mut(&mut node).kind
    {
        *slot = receiver;
    }
    node
}

fn walk_lambda_captures(body: &Arc<[SemanticStatement]>, captured: &mut HashSet<i32>) {
    for statement in body.iter() {
        for node in CoreWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                captured.insert(*id);
            }
        }
    }
}

fn substitute_locals(
    value: &Arc<SemanticExpression>,
    definitions: &HashMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    CoreMap::map(value.clone(), &|node: Arc<SemanticExpression>| {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
            if let Some(definition) = definitions.get(id) {
                return definition.clone();
            }
        }
        node
    })
}

/// `BindConstructor` 的结果（C# 局部记录 `BoundConstructor`）。
struct BoundConstructor {
    values: HashMap<i32, Arc<SemanticExpression>>,
    fields: HashSet<String>,
    positions: HashMap<String, i32>,
}

pub struct StructuredInlinedValueMethodPass;

impl StructuredInlinedValueMethodPass {
    fn canonical(
        mut expression: Arc<SemanticExpression>,
        stable: &HashMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut depth = 0;
        while depth < 8 {
            let next = match local_id(&expression) {
                Some(id) => match stable.get(&id) {
                    Some(definition) => definition.clone(),
                    None => break,
                },
                None => break,
            };
            expression = next;
            depth += 1;
        }
        expression
    }

    fn absorb_expr(
        expression: &Arc<SemanticExpression>,
        absorbable: &HashMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Arc<SemanticExpression> {
        if depth > 8 {
            return expression.clone();
        }
        CoreMap::map(expression.clone(), &|node: Arc<SemanticExpression>| {
            if let Some(id) = local_id(&node) {
                if let Some(definition) = absorbable.get(&id) {
                    return Self::absorb_expr(definition, absorbable, depth + 1);
                }
            }
            node
        })
    }

    fn constructed_value(
        value: &Arc<SemanticExpression>,
        expected: Option<&TypeConstraint>,
        lookup: &dyn IInstanceFieldLookup,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        folded: &Cell<bool>,
    ) -> Arc<SemanticExpression> {
        let wrapper_type = match expected {
            Some(TypeConstraint::ManagedValue { ty: wrapper, .. }) => wrapper.clone(),
            _ => return value.clone(),
        };
        if !matches!(
            value.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
        ) {
            return value.clone();
        }
        if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
            return value.clone();
        }
        let layout = lookup
            .value_type_instance_fields(&wrapper_type, Some(&caller.declaring_type))
            .map(|arc| arc.iter().cloned().collect::<Vec<ValueTypeField>>())
            .unwrap_or_default();
        let sole = match layout.len() {
            1 if layout[0].offset == 0
                && matches!(
                    layout[0].ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                ) =>
            {
                layout[0].clone()
            }
            _ => return value.clone(),
        };
        let wrapper_ty = expected.expect("wrapper expected").clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: intrinsic_name,
            arguments: intrinsic_arguments,
            ..
        } = &value.kind
        {
            if SemanticSubstitution::is_select(&**intrinsic_name)
                && intrinsic_arguments.len() == 3
                && matches!(&intrinsic_arguments[1].ty, TypeConstraint::ManagedValue { ty: yes, .. } if TypeKey::same_definition(yes, &wrapper_type))
                && matches!(&intrinsic_arguments[2].ty, TypeConstraint::ManagedValue { ty: no, .. } if TypeKey::same_definition(no, &wrapper_type))
            {
                folded.set(true);
                return with_ty(value, wrapper_ty);
            }
        }
        let initializer = new_object_new(
            &wrapper_type,
            vec![(**value).clone()],
            wrapper_ty,
            value.evidence.clone(),
            Arc::from(vec![sole.ty.clone()]),
            Arc::from(vec![sole.key.clone()]),
        );
        match Self::initializer_constructor(&initializer, caller, facts) {
            Some(created) => {
                folded.set(true);
                created
            }
            None => value.clone(),
        }
    }

    fn unwrapped_numeric(
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        folded: &Cell<bool>,
    ) -> Arc<SemanticExpression> {
        let wrapper_type = match &value.ty {
            TypeConstraint::ManagedValue { ty: wrapper, .. } => wrapper.clone(),
            _ => return value.clone(),
        };
        if is_primitive_value_type(&wrapper_type) {
            return value.clone();
        }
        let layout = lookup
            .value_type_instance_fields(&wrapper_type, Some(&caller.declaring_type))
            .map(|arc| arc.iter().cloned().collect::<Vec<ValueTypeField>>())
            .unwrap_or_default();
        let sole = match layout.len() {
            1 if layout[0].offset == 0
                && matches!(
                    layout[0].ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                ) =>
            {
                layout[0].clone()
            }
            _ => return value.clone(),
        };
        if sole.key.name.as_ref() == "value__" {
            return value.clone();
        }
        let field = field_new(
            &sole.key,
            Some(value.clone()),
            false,
            sole.ty.clone(),
            value.evidence.clone(),
        );
        if let Some(getter) = Self::folded(&field, caller, facts) {
            folded.set(true);
            return getter;
        }
        if let Some(resolved) = facts.resolve_field(&sole.key) {
            if facts.is_accessible(caller, &resolved) == Some(false) {
                folded.set(true);
                return field;
            }
        }
        value.clone()
    }

    fn transform_arguments(
        arguments: &Arc<[SemanticExpression]>,
        parameter_types: &Arc<[TypeConstraint]>,
        lookup: &dyn IInstanceFieldLookup,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        folded: &Cell<bool>,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() || parameter_types.is_empty() {
            return arguments.clone();
        }
        let count = arguments.len().min(parameter_types.len());
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for index in 0..count {
            let expected = &parameter_types[index];
            let argument = Arc::new(arguments[index].clone());
            let transformed = if matches!(
                expected,
                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
            ) {
                Self::unwrapped_numeric(&argument, lookup, caller, facts, folded)
            } else {
                Self::constructed_value(&argument, Some(expected), lookup, caller, facts, folded)
            };
            if !Arc::ptr_eq(&transformed, &argument) {
                builder.get_or_insert_with(|| arguments.iter().cloned().collect())[index] =
                    (*transformed).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn map_sole_field_expr(
        node: Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        folded: &Cell<bool>,
    ) -> Arc<SemanticExpression> {
        match &node.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if is_numeric_binary_operator(operator) => {
                let new_left = Self::unwrapped_numeric(left, lookup, caller, facts, folded);
                let new_right = Self::unwrapped_numeric(right, lookup, caller, facts, folded);
                if !Arc::ptr_eq(&new_left, left) || !Arc::ptr_eq(&new_right, right) {
                    binary_new(
                        operator,
                        &new_left,
                        &new_right,
                        node.ty.clone(),
                        node.evidence.clone(),
                    )
                } else {
                    node
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if is_numeric_unary_operator(operator) =>
            {
                let new_operand = Self::unwrapped_numeric(operand, lookup, caller, facts, folded);
                if !Arc::ptr_eq(&new_operand, operand) {
                    unary_new(
                        operator,
                        &new_operand,
                        node.ty.clone(),
                        node.evidence.clone(),
                    )
                } else {
                    node
                }
            }
            SemanticExpressionKind::Call {
                parameter_types,
                arguments,
                ..
            } if !parameter_types.is_empty() => {
                let transformed = Self::transform_arguments(
                    arguments,
                    parameter_types,
                    lookup,
                    caller,
                    facts,
                    folded,
                );
                if transformed.as_ref() != arguments.as_ref() {
                    with_arguments(&node, transformed)
                } else {
                    node
                }
            }
            SemanticExpressionKind::NewObject {
                parameter_types,
                arguments,
                ..
            } if !parameter_types.is_empty() => {
                let transformed = Self::transform_arguments(
                    arguments,
                    parameter_types,
                    lookup,
                    caller,
                    facts,
                    folded,
                );
                if transformed.as_ref() != arguments.as_ref() {
                    let mut node = node;
                    if let SemanticExpressionKind::NewObject {
                        arguments: slot, ..
                    } = &mut Arc::make_mut(&mut node).kind
                    {
                        *slot = transformed;
                    }
                    node
                } else {
                    node
                }
            }
            _ => node,
        }
    }

    fn read_rewrite(
        expression: Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
        stable: &HashMap<i32, Arc<SemanticExpression>>,
        absorbable: &HashMap<i32, Arc<SemanticExpression>>,
        folded: &Cell<bool>,
    ) -> Arc<SemanticExpression> {
        let canonical = |value: &Arc<SemanticExpression>| Self::canonical(value.clone(), stable);
        if let SemanticExpressionKind::NewObject { members, .. } = &expression.kind {
            if !members.is_empty() {
                if let Some(source) = Self::copied_initializer(&expression, caller, facts) {
                    folded.set(true);
                    return source;
                }
            }
        }
        if let SemanticExpressionKind::NewObject { members, .. } = &expression.kind {
            if members.is_empty() {
                if let Some(lookup) = field_lookup {
                    if let Some(source) =
                        Self::positional_copy(&expression, caller, facts, lookup, &canonical)
                    {
                        folded.set(true);
                        return source;
                    }
                }
            }
        }
        if let SemanticExpressionKind::NewObject { members, .. } = &expression.kind {
            if !members.is_empty() {
                if let Some(created) = Self::initializer_constructor(&expression, caller, facts) {
                    folded.set(true);
                    return created;
                }
            }
        }
        // 单成员包装 + 唯一 getter 的恒等模式（C# Read 第 4 步）。
        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            collection_items,
            ..
        } = &expression.kind
        {
            if members.len() == 1
                && arguments.len() == 1
                && collection_items.is_empty()
                && matches!(expression.ty, TypeConstraint::ManagedValue { .. })
            {
                if let SemanticExpressionKind::Constant { .. } = &arguments[0].kind {
                    // 与 C# 一致地不作 Constant 排除；下行 ManagedReference 型检查自然过滤。
                }
                if let TypeConstraint::ManagedReference {
                    ty: Some(referenced),
                    ..
                } = &arguments[0].ty
                {
                    if let Some(lookup) = field_lookup {
                        let layout = lookup
                            .value_type_instance_fields(object_type, Some(&caller.declaring_type))
                            .map(|arc| arc.iter().cloned().collect::<Vec<ValueTypeField>>())
                            .unwrap_or_default();
                        if layout.len() == 1
                            && layout[0].key.name == members[0].name
                            && TypeKey::same_definition(
                                &layout[0].key.declaring_type,
                                &members[0].declaring_type,
                            )
                        {
                            if let Some(only_field) = facts.resolve_field(&members[0]) {
                                if facts.is_writable(caller, &only_field) == Some(false) {
                                    if let Some(identity) =
                                        facts.identity_getter(caller, referenced, object_type)
                                    {
                                        folded.set(true);
                                        return call_new(
                                            identity.method.clone(),
                                            Some(Arc::new(arguments[0].clone())),
                                            Vec::new(),
                                            expression.ty.clone(),
                                            expression.evidence.clone(),
                                            Arc::from(Vec::<TypeConstraint>::new()),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(created) = Self::identity_getter_read(&expression, caller, facts) {
            folded.set(true);
            return created;
        }
        if let Some(initializer) =
            Self::fields_of_ctorless_value(&expression, caller, facts, field_lookup)
        {
            folded.set(true);
            let expanded = if absorbable.is_empty() {
                None
            } else {
                let candidate = Self::absorb_expr(&initializer, absorbable, 0);
                if Arc::ptr_eq(&candidate, &initializer) {
                    None
                } else {
                    Some(candidate)
                }
            };
            return Self::copied_initializer(&initializer, caller, facts)
                .or_else(|| Self::initializer_constructor(&initializer, caller, facts))
                .or_else(|| expanded.and_then(|e| Self::initializer_constructor(&e, caller, facts)))
                .unwrap_or(initializer);
        }
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(owner),
            is_static: false,
        } = &expression.kind
        {
            if let Some(inaccessible) = facts.resolve_field(key) {
                if facts.is_accessible(caller, &inaccessible) == Some(false)
                    && Self::folded(&expression, caller, facts).is_none()
                {
                    if let Some(getter) =
                        facts.named_getter(caller, &inaccessible, &key.declaring_type)
                    {
                        let (verdict, getter_type) = Self::named_getter_body(
                            &getter,
                            &inaccessible,
                            key,
                            owner,
                            caller,
                            facts,
                        );
                        if verdict == Some(true) {
                            folded.set(true);
                            let ty = getter_type.unwrap_or_else(|| expression.ty.clone());
                            return call_new_accessor(
                                getter.clone(),
                                Some(owner.clone()),
                                Vec::new(),
                                ty,
                                expression.evidence.clone(),
                                Arc::from(Vec::<TypeConstraint>::new()),
                                InlinedAccessorKind::Getter,
                                Some(key.clone()),
                            );
                        }
                    }
                }
            }
        }
        if let SemanticExpressionKind::Call {
            method: Some(called),
            receiver: Some(holder),
            ..
        } = &expression.kind
        {
            if let TypeConstraint::ManagedReference { ty: Some(held), .. } = &holder.ty {
                let module = called.declaring_type.clone();
                if !TypeKey::same_definition(held, &module) {
                    if let Some(lookup) = field_lookup {
                        if lookup.is_value_type(&module, Some(&caller.declaring_type)) == Some(true)
                        {
                            if let Some(module_getter) =
                                facts.identity_getter(caller, held, &module)
                            {
                                folded.set(true);
                                let receiver = call_new(
                                    module_getter.method.clone(),
                                    Some(holder.clone()),
                                    Vec::new(),
                                    TypeConstraint::ManagedValue {
                                        ty: module.clone(),
                                        evidence: expression.evidence.clone(),
                                    },
                                    expression.evidence.clone(),
                                    Arc::from(Vec::<TypeConstraint>::new()),
                                );
                                return with_receiver(&expression, Some(receiver));
                            }
                        }
                    }
                }
            }
        }
        let is_fold_candidate = match &expression.kind {
            SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name: intrinsic_name,
                arguments: _intrinsic_arguments,
                ..
            } => intrinsic_name.as_ref() == "ssa.select",
            _ => false,
        };
        if is_fold_candidate {
            if let Some(call) = Self::folded(&expression, caller, facts)
                .or_else(|| Self::folded_negation(&expression, caller, facts))
            {
                folded.set(true);
                return call;
            }
        }
        if matches!(expression.kind, SemanticExpressionKind::Call { .. }) {
            if let Some(call) = Self::public_wrapper(&expression, caller, facts, &canonical) {
                folded.set(true);
                return call;
            }
        }
        expression
    }

    fn written_rewrite(
        target: Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        folded: &Cell<bool>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Field { key, receiver, .. } = &target.kind {
            if let Some(property) = Self::folded(&target, caller, facts) {
                if let SemanticExpressionKind::Call {
                    method: Some(getter_key),
                    inlined_accessor: InlinedAccessorKind::Getter,
                    ..
                } = &property.kind
                {
                    let getter_name = getter_key.name.clone();
                    if getter_name.starts_with("get_") {
                        let setter_key = MethodKey::new(
                            getter_key.declaring_type.clone(),
                            Arc::from(format!("set_{}", &getter_name[4..])),
                        );
                        if let Some(setter) = facts.resolve_method(&setter_key) {
                            if facts.is_accessible(caller, &setter) == Some(true)
                                && Self::setter_writes_only(
                                    &setter_key,
                                    key,
                                    receiver.as_ref(),
                                    caller,
                                    facts,
                                )
                            {
                                folded.set(true);
                                return property;
                            }
                        }
                    }
                }
            }
        }
        target
    }

    fn setter_through_join(
        body: &StructuredStatement,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<StructuredStatement> {
        let semantics = StructuredExpressionWalk::semantics(body);
        let mut assignments: HashMap<i32, Vec<SemanticStatement>> = HashMap::new();
        for statement in &semantics {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let Some(id) = local_id(target) {
                    assignments.entry(id).or_default().push(statement.clone());
                }
            }
        }
        let mut reads: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(body) {
            if let Some(id) = local_id(&node) {
                *reads.entry(id).or_insert(0) += 1;
            }
        }
        for store in &semantics {
            let (receiver, key, carried) = match &store.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(
                        target.kind,
                        SemanticExpressionKind::Field {
                            is_static: false,
                            ..
                        }
                    ) =>
                {
                    if let SemanticExpressionKind::Field {
                        key,
                        receiver: Some(receiver),
                        ..
                    } = &target.kind
                    {
                        (receiver.clone(), key.clone(), value.clone())
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            let carried_id = match local_id(&carried) {
                Some(id) => id,
                None => continue,
            };
            let definitions = match assignments.get(&carried_id) {
                Some(definitions) => definitions.clone(),
                None => continue,
            };
            if reads.get(&carried_id).copied().unwrap_or(0) != definitions.len() as i32 + 1 {
                continue;
            }
            let field = match facts.resolve_field(&key) {
                Some(field) => field,
                None => continue,
            };
            if facts.is_writable(caller, &field) != Some(false) {
                continue;
            }
            let getter_key = match facts.named_getter(caller, &field, &key.declaring_type) {
                Some(getter) => getter,
                None => continue,
            };
            if !getter_key.name.starts_with("get_") {
                continue;
            }
            let property: Arc<str> = Arc::from(&getter_key.name[4..]);
            let setter_key = MethodKey::new(
                getter_key.declaring_type.clone(),
                Arc::from(format!("set_{property}")),
            );
            let setter = match facts.resolve_method(&setter_key) {
                Some(setter) => setter,
                None => continue,
            };
            if facts.is_accessible(caller, &setter) != Some(true) {
                continue;
            }
            let bodied = facts
                .candidates(caller, &field, Some(receiver.as_ref()))
                .into_iter()
                .find(|candidate| candidate.member.identity() == setter.identity())
                .filter(|candidate| !candidate.is_static && !candidate.is_overridable)
                .map(|candidate| candidate.clone());
            let bodied = match bodied {
                Some(bodied) => bodied,
                None => continue,
            };
            let template = match Self::setter_value(&bodied, facts, &field.name) {
                Some(template) => template,
                None => continue,
            };
            if CoreWalk::all(Some(&template))
                .iter()
                .any(|node| param_index(node) == -1)
            {
                continue;
            }
            if !CoreWalk::all(Some(&template))
                .iter()
                .any(|node| param_index(node) == 0)
            {
                continue;
            }
            if !Self::pure_template(&template) {
                continue;
            }
            let mut arguments: Vec<(SemanticStatement, Arc<SemanticExpression>)> = Vec::new();
            let mut placeholders: i32 = 0;
            let mut join_ok = true;
            for definition in &definitions {
                let value = match &definition.kind {
                    SemanticStatementKind::Assign { value, .. } => value.clone(),
                    _ => continue,
                };
                if Self::is_uninitialized_call(&value) {
                    placeholders += 1;
                    continue;
                }
                let mut bound: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
                if !Self::unify(&template, &value, &mut bound, facts, 0) || !bound.contains_key(&0)
                {
                    arguments.clear();
                    join_ok = false;
                    break;
                }
                arguments.push((definition.clone(), bound[&0].clone()));
            }
            if !join_ok
                || arguments.is_empty()
                || arguments.len() as i32 + placeholders != definitions.len() as i32
            {
                continue;
            }
            let parameter_type = arguments[0].1.ty.clone();
            let mut local = carried.clone();
            Arc::make_mut(&mut local).ty = parameter_type.clone();
            let local_arc = local.clone();
            let store_clone = store.clone();
            let arguments_mapper = arguments.clone();
            let mapped = StructuredExpressionMap::map(
                body,
                &|node: Arc<SemanticExpression>| node,
                Some(&|statement: &SemanticStatement| {
                    if let SemanticStatementKind::Assign { .. } = &statement.kind {
                        if let Some((_, value)) =
                            arguments_mapper.iter().find(|(def, _)| def == statement)
                        {
                            return SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: local_arc.clone(),
                                    value: value.clone(),
                                },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    if statement == &store_clone {
                        if let SemanticStatementKind::Assign { value: written, .. } =
                            &store_clone.kind
                        {
                            let call = call_new(
                                setter_key.clone(),
                                Some(receiver.clone()),
                                vec![(*local_arc).clone()],
                                written.ty.clone(),
                                statement.evidence.clone(),
                                Arc::from(vec![parameter_type.clone()]),
                            );
                            let mut call = call;
                            if let SemanticExpressionKind::Call {
                                inlined_accessor,
                                inlined_field,
                                ..
                            } = &mut Arc::make_mut(&mut call).kind
                            {
                                *inlined_accessor = InlinedAccessorKind::Setter;
                                *inlined_field = Some(key.clone());
                            }
                            return SemanticStatement {
                                kind: SemanticStatementKind::Expression { value: call },
                                evidence: statement.evidence.clone(),
                            };
                        }
                    }
                    statement.clone()
                }),
            );
            // NOTE(port): C# 引用等值字典在此为结构相等匹配（见文件头）。trace 块（IL2CPP_TRACE_NAMEDGETTER）
            // 依赖同一结构化体面，缺口同上，略。
            let _ = property;
            return Some(mapped);
        }
        None
    }

    fn is_uninitialized_call(value: &Arc<SemanticExpression>) -> bool {
        match &value.kind {
            SemanticExpressionKind::Call { method, .. } => method
                .as_ref()
                .is_some_and(|m| m.name.as_ref() == UNINITIALIZED_NAME),
            _ => false,
        }
    }

    fn matches_initializer(
        candidate: &Arc<SemanticExpression>,
        target: &Arc<SemanticExpression>,
    ) -> bool {
        let (candidate_members, target_members) = match (&candidate.kind, &target.kind) {
            (
                SemanticExpressionKind::NewObject { members: left, .. },
                SemanticExpressionKind::NewObject { members: right, .. },
            ) => (left, right),
            _ => return false,
        };
        !candidate_members.is_empty()
            && !target_members.is_empty()
            && candidate_members.len() == target_members.len()
            && candidate_members
                .iter()
                .zip(target_members.iter())
                .all(|(a, b)| a == b)
            && StructuralEquality::equal_expression(candidate, target)
    }

    fn try_peel_join_expression(
        pattern: &Arc<SemanticExpression>,
        param_index: i32,
        value: &Arc<SemanticExpression>,
        facts: &dyn ICalleeOutliningFacts,
        peeled: &mut Arc<SemanticExpression>,
        peeled_type: &mut Option<TypeConstraint>,
    ) -> bool {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: intrinsic_name,
            arguments: intrinsic_arguments,
            ..
        } = &value.kind
        {
            if SemanticSubstitution::is_select(&**intrinsic_name) && intrinsic_arguments.len() == 3
            {
                let mut when_true = intrinsic_arguments[1].clone();
                let mut when_true_type: Option<TypeConstraint> = None;
                let mut when_false = intrinsic_arguments[2].clone();
                let mut when_false_type: Option<TypeConstraint> = None;
                let mut when_true_arc = Arc::new(when_true.clone());
                let mut when_false_arc = Arc::new(when_false.clone());
                if Self::try_peel_join_expression(
                    pattern,
                    param_index,
                    &Arc::new(intrinsic_arguments[1].clone()),
                    facts,
                    &mut when_true_arc,
                    &mut when_true_type,
                ) && Self::try_peel_join_expression(
                    pattern,
                    param_index,
                    &Arc::new(intrinsic_arguments[2].clone()),
                    facts,
                    &mut when_false_arc,
                    &mut when_false_type,
                ) {
                    when_true = (*when_true_arc).clone();
                    when_false = (*when_false_arc).clone();
                    let ty = when_true_type.clone().unwrap_or_else(|| value.ty.clone());
                    let mut result = value.clone();
                    let expr = Arc::make_mut(&mut result);
                    expr.ty = ty;
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        arguments: slot, ..
                    } = &mut expr.kind
                    {
                        *slot = Arc::from(vec![
                            intrinsic_arguments[0].clone(),
                            when_true.clone(),
                            when_false.clone(),
                        ]);
                    }
                    *peeled = result;
                    return true;
                }
            }
        }
        let mut bound: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        if !Self::unify(pattern, value, &mut bound, facts, 0) || !bound.contains_key(&param_index) {
            *peeled = value.clone();
            return false;
        }
        let argument = bound[&param_index].clone();
        if peeled_type.is_none() {
            *peeled_type = Some(argument.ty.clone());
        }
        *peeled = argument;
        true
    }

    fn constructor_through_join(
        body: &StructuredStatement,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<StructuredStatement> {
        let semantics = StructuredExpressionWalk::semantics(body);
        let mut assignments: HashMap<i32, Vec<SemanticStatement>> = HashMap::new();
        for statement in &semantics {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let Some(id) = local_id(target) {
                    assignments.entry(id).or_default().push(statement.clone());
                }
            }
        }
        let mut all_reads: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(body) {
            if let Some(id) = local_id(&node) {
                *all_reads.entry(id).or_insert(0) += 1;
            }
        }
        for initializer_statement in &semantics {
            let initializer = match &initializer_statement.kind {
                SemanticStatementKind::Assign { value, .. } => value.clone(),
                _ => continue,
            };
            let object_type = match &initializer.kind {
                SemanticExpressionKind::NewObject {
                    object_type,
                    members,
                    ..
                } if !members.is_empty() => object_type.clone(),
                _ => continue,
            };
            let (arguments, members) = match &initializer.kind {
                SemanticExpressionKind::NewObject {
                    arguments, members, ..
                } => (arguments.clone(), members.clone()),
                _ => continue,
            };
            let mut written: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
            let mut inaccessible = false;
            let mut join_valid = true;
            for (member, value) in members.iter().zip(arguments.iter()) {
                let field = match facts.resolve_field(member) {
                    Some(field) => field,
                    None => {
                        join_valid = false;
                        break;
                    }
                };
                if written.contains_key(&field.identity()) {
                    join_valid = false;
                    break;
                }
                written.insert(field.identity(), Arc::new(value.clone()));
                inaccessible |= facts.is_writable(caller, &field) == Some(false);
            }
            if !join_valid || !inaccessible {
                continue;
            }
            let mut init_local_uses: HashMap<i32, i32> = HashMap::new();
            for node in CoreWalk::all(Some(&initializer)) {
                if let Some(id) = local_id(&node) {
                    *init_local_uses.entry(id).or_insert(0) += 1;
                }
            }
            for candidate in facts.constructors(caller, &object_type) {
                let Some(ctor_body) = facts.body(&candidate) else {
                    continue;
                };
                let mut flattened: Vec<(String, Arc<SemanticExpression>)> = Vec::new();
                if !Self::flatten(
                    &ctor_body,
                    None,
                    &mut flattened,
                    facts,
                    0,
                    None,
                    None,
                    false,
                ) && !Self::structured_line(&candidate, facts).is_some_and(|line| {
                    Self::flatten(
                        &ctor_body,
                        None,
                        &mut flattened,
                        facts,
                        0,
                        Some(&line),
                        None,
                        false,
                    )
                }) {
                    continue;
                }
                if flattened.len() < written.len() {
                    continue;
                }
                let parameters = ordered_parameters(&ctor_body);
                for (field_id, pattern) in flattened.clone() {
                    let field_value = match written.get(&field_id) {
                        Some(value) => value.clone(),
                        None => continue,
                    };
                    let carried_id = match local_id(&field_value) {
                        Some(id) => id,
                        None => continue,
                    };
                    let definitions = match assignments.get(&carried_id) {
                        Some(definitions) => definitions.clone(),
                        None => continue,
                    };
                    let expected_reads = definitions.len() as i32
                        + init_local_uses.get(&carried_id).copied().unwrap_or(0);
                    if all_reads.get(&carried_id).copied().unwrap_or(0) != expected_reads {
                        continue;
                    }
                    if matches!(pattern.kind, SemanticExpressionKind::Parameter { .. }) {
                        continue;
                    }
                    if CoreWalk::all(Some(&pattern))
                        .iter()
                        .any(|node| param_index(node) == -1)
                    {
                        continue;
                    }
                    if !Self::pure_template(&pattern) {
                        continue;
                    }
                    let mut pattern_params: Vec<i32> = Vec::new();
                    for node in CoreWalk::all(Some(&pattern)) {
                        if let SemanticExpressionKind::Parameter { index, .. } = &node.kind {
                            if !pattern_params.contains(index) {
                                pattern_params.push(*index);
                            }
                        }
                    }
                    if pattern_params.len() != 1 {
                        continue;
                    }
                    let pattern_param = pattern_params[0];
                    let mut rewritten_defs: Vec<(SemanticStatement, Arc<SemanticExpression>)> =
                        Vec::new();
                    let mut placeholders: i32 = 0;
                    let mut peeled_type: Option<TypeConstraint> = None;
                    let mut leaves_ok = true;
                    for definition in &definitions {
                        let value = match &definition.kind {
                            SemanticStatementKind::Assign { value, .. } => value.clone(),
                            _ => continue,
                        };
                        if Self::is_uninitialized_call(&value) {
                            placeholders += 1;
                            continue;
                        }
                        let mut peeled = value.clone();
                        if !Self::try_peel_join_expression(
                            &pattern,
                            pattern_param,
                            &value,
                            facts,
                            &mut peeled,
                            &mut peeled_type,
                        ) {
                            leaves_ok = false;
                            break;
                        }
                        rewritten_defs.push((definition.clone(), peeled));
                    }
                    if !leaves_ok
                        || rewritten_defs.is_empty()
                        || rewritten_defs.len() as i32 + placeholders != definitions.len() as i32
                        || peeled_type.is_none()
                    {
                        continue;
                    }
                    let peeled_type = peeled_type.expect("peeled type");
                    let mut local = field_value.clone();
                    Arc::make_mut(&mut local).ty = peeled_type;
                    let local_arc = local.clone();
                    let param_node =
                        match parameters.iter().find(|p| param_index(p) == pattern_param) {
                            Some(param) => Arc::new(param.clone()),
                            None => continue,
                        };
                    let mut bound: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
                    bound.insert(pattern_param, local_arc.clone());
                    let mut covered: i32 = 0;
                    let mut matches = true;
                    for (other_field, other_pattern) in &flattened {
                        if let Some(other_value) = written.get(other_field) {
                            covered += 1;
                            if *other_field == field_id {
                                continue;
                            }
                            let substituted = CoreMap::map(
                                other_pattern.clone(),
                                &|node: Arc<SemanticExpression>| {
                                    if StructuralEquality::equal_expression(&node, &pattern) {
                                        param_node.clone()
                                    } else {
                                        node
                                    }
                                },
                            );
                            let ok = Self::unify(&substituted, other_value, &mut bound, facts, 0);
                            matches &= ok;
                        } else {
                            let ok = match &other_pattern.kind {
                                SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => {
                                    if bound.contains_key(index) {
                                        false
                                    } else {
                                        bound.insert(
                                            *index,
                                            constant_zero(
                                                other_pattern.ty.clone(),
                                                initializer.evidence.clone(),
                                            ),
                                        );
                                        true
                                    }
                                }
                                SemanticExpressionKind::Constant { .. } => {
                                    SemanticConstants::try_int64(other_pattern) == Some(0)
                                }
                                _ => false,
                            };
                            matches &= ok;
                        }
                    }
                    if !matches || covered != written.len() as i32 {
                        continue;
                    }
                    if parameters
                        .iter()
                        .any(|p| !bound.contains_key(&param_index(p)))
                    {
                        continue;
                    }
                    if candidate.has_same_arity_overload {
                        let bound_values: Vec<SemanticExpression> = parameters
                            .iter()
                            .map(|p| (*bound[&param_index(p)]).clone())
                            .collect();
                        if !CalleeOutliningFolding::binds_by_exact_types(&bound_values, &ctor_body)
                        {
                            continue;
                        }
                    }
                    let constructed_arguments: Vec<SemanticExpression> = parameters
                        .iter()
                        .map(|p| (*bound[&param_index(p)]).clone())
                        .collect();
                    let constructed_types: Arc<[TypeConstraint]> = Arc::from(
                        parameters
                            .iter()
                            .map(|p| p.ty.clone())
                            .collect::<Vec<TypeConstraint>>(),
                    );
                    let constructed = new_object_new(
                        &object_type,
                        constructed_arguments,
                        initializer.ty.clone(),
                        initializer.evidence.clone(),
                        constructed_types,
                        Arc::from(Vec::<FieldKey>::new()),
                    );
                    let initializer_arc = initializer.clone();
                    let rewritten_map = rewritten_defs.clone();
                    let mapped = StructuredExpressionMap::map(
                        body,
                        &|node: Arc<SemanticExpression>| {
                            if Self::matches_initializer(&node, &initializer_arc) {
                                constructed.clone()
                            } else {
                                node
                            }
                        },
                        Some(&|statement: &SemanticStatement| {
                            let updated =
                                if matches!(statement.kind, SemanticStatementKind::Assign { .. }) {
                                    match rewritten_map.iter().find(|(def, _)| def == statement) {
                                        Some((_, peeled)) => SemanticStatement {
                                            kind: SemanticStatementKind::Assign {
                                                target: local_arc.clone(),
                                                value: peeled.clone(),
                                            },
                                            evidence: statement.evidence.clone(),
                                        },
                                        None => statement.clone(),
                                    }
                                } else {
                                    statement.clone()
                                };
                            CoreMap::map_statement(&updated, &|node: Arc<SemanticExpression>| {
                                if Self::matches_initializer(&node, &initializer_arc) {
                                    constructed.clone()
                                } else {
                                    node
                                }
                            })
                        }),
                    );
                    return Some(mapped);
                }
            }
        }
        None
    }

    /// 按结构化体的大小限（机器码常因内联的取值器变长：`Ray.set_direction` 内联了
    /// `normalized`，228 字节，结构化体只有一句）。
    fn setter_value(
        candidate: &OutliningCandidate,
        facts: &dyn ICalleeOutliningFacts,
        field_name: &str,
    ) -> Option<Arc<SemanticExpression>> {
        let body = facts.structured_body(candidate)?;
        let StructuredStatement::Block { statements, .. } = body.as_ref() else {
            return None;
        };
        if statements.len() > 4 {
            return None;
        }

        fn substitute(
            expression: &Arc<SemanticExpression>,
            definitions: &HashMap<i32, Arc<SemanticExpression>>,
            stored: Option<&Arc<SemanticExpression>>,
            field_name: &str,
        ) -> Arc<SemanticExpression> {
            CoreMap::map(expression.clone(), &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    if let Some(value) = definitions.get(id) {
                        return value.clone();
                    }
                }
                if let Some(stored) = stored {
                    if let SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(receiver),
                        key,
                    } = &node.kind
                    {
                        if matches!(
                            receiver.kind,
                            SemanticExpressionKind::Parameter { index: -1, .. }
                        ) && key.name.as_ref() == field_name
                        {
                            return stored.clone();
                        }
                    }
                }
                node
            })
        }

        let mut definitions: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut stored: Option<Arc<SemanticExpression>> = None;
        for statement in statements.iter() {
            let StructuredStatement::Semantic { statement, .. } = statement else {
                return None;
            };
            match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        if !definitions.contains_key(id) {
                            let substituted =
                                substitute(value, &definitions, stored.as_ref(), field_name);
                            definitions.insert(*id, substituted);
                            continue;
                        }
                        return None;
                    }
                    if let SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(receiver),
                        key,
                    } = &target.kind
                    {
                        if matches!(
                            receiver.kind,
                            SemanticExpressionKind::Parameter { index: -1, .. }
                        ) && key.name.as_ref() == field_name
                        {
                            stored = Some(substitute(
                                value,
                                &definitions,
                                stored.as_ref(),
                                field_name,
                            ));
                            continue;
                        }
                    }
                    return None;
                }
                SemanticStatementKind::Return { value: None } => continue,
                _ => return None,
            }
        }

        stored
    }

    fn pure_template(template: &Arc<SemanticExpression>) -> bool {
        CoreWalk::all(Some(template))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. } => true,
                SemanticExpressionKind::Field {
                    is_static: true, ..
                } => {
                    matches!(node.ty, TypeConstraint::ManagedValue { .. })
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                    && matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    true
                }
                SemanticExpressionKind::Call { .. } => Self::is_pure_call(node),
                SemanticExpressionKind::NewObject { .. } => {
                    KnownPureCalls::is_pure_new_object(node)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: intrinsic_name,
                    arguments: _intrinsic_arguments,
                    ..
                } => SemanticSubstitution::is_select(&**intrinsic_name),
                _ => false,
            })
    }

    fn is_pure_call(node: &SemanticExpression) -> bool {
        KnownPureCalls::is_pure(node)
            || KnownPureCalls::is_pure_value_getter(node)
            || InlinedAccessorPurity::is_pure_load(node)
    }

    fn without_effect(node: &SemanticExpression) -> bool {
        match &node.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. }
            | SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::Call { .. } => Self::is_pure_call(node),
            SemanticExpressionKind::NewObject { .. } => KnownPureCalls::is_pure_new_object(node),
            SemanticExpressionKind::RuntimeIntrinsic {
                name: intrinsic_name,
                arguments: _intrinsic_arguments,
                ..
            } => SemanticSubstitution::is_select(&**intrinsic_name),
            _ => false,
        }
    }

    fn local_read_counts(body: &StructuredStatement) -> HashMap<i32, i32> {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *counts.entry(*id).or_insert(0) += 1;
            }
        }
        for statement in StructuredExpressionWalk::semantics(body) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let Some(id) = local_id(target) {
                    if let Some(count) = counts.get_mut(&id) {
                        *count -= 1;
                    }
                }
            }
        }
        counts
    }

    fn absorbed_fold(
        statement: &SemanticStatement,
        absorbable: &HashMap<i32, Arc<SemanticExpression>>,
        read_counts: &HashMap<i32, i32>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<SemanticStatement> {
        fn expanded(
            node: &Arc<SemanticExpression>,
            absorbable: &HashMap<i32, Arc<SemanticExpression>>,
        ) -> Option<Arc<SemanticExpression>> {
            let changed = Cell::new(false);
            let mapped = CoreMap::map(node.clone(), &|inner: Arc<SemanticExpression>| {
                if let Some(id) = local_id(&inner) {
                    if let Some(definition) = absorbable.get(&id) {
                        changed.set(true);
                        return definition.clone();
                    }
                }
                inner
            });
            if changed.get() { Some(mapped) } else { None }
        }
        fn visit(
            node: &Arc<SemanticExpression>,
            absorbable: &HashMap<i32, Arc<SemanticExpression>>,
            read_counts: &HashMap<i32, i32>,
            caller: &MethodKey,
            facts: &dyn ICalleeOutliningFacts,
            effect: &Cell<bool>,
            found: &RefCell<Option<Arc<SemanticExpression>>>,
            replacement: &RefCell<Option<Arc<SemanticExpression>>>,
        ) -> bool {
            let is_fold_node = match &node.kind {
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: intrinsic_name,
                    arguments: _intrinsic_arguments,
                    ..
                } => intrinsic_name.as_ref() == "ssa.select",
                _ => false,
            };
            if !effect.get() && is_fold_node {
                if let Some(expanded) = expanded(node, absorbable) {
                    if let Some(call) = StructuredInlinedValueMethodPass::folded(
                        &expanded, caller, facts,
                    )
                    .or_else(|| {
                        StructuredInlinedValueMethodPass::folded_negation(&expanded, caller, facts)
                    }) {
                        let mut groups: HashMap<i32, i32> = HashMap::new();
                        for inner in CoreWalk::all(Some(node)) {
                            if let Some(id) = local_id(&inner) {
                                if absorbable.contains_key(&id) {
                                    *groups.entry(id).or_insert(0) += 1;
                                }
                            }
                        }
                        if groups
                            .iter()
                            .all(|(id, count)| read_counts.get(id).copied().unwrap_or(0) == *count)
                        {
                            *found.borrow_mut() = Some(node.clone());
                            *replacement.borrow_mut() = Some(call);
                            return true;
                        }
                    }
                }
            }
            if !matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                for child in CoreWalk::children(node) {
                    if visit(
                        &child,
                        absorbable,
                        read_counts,
                        caller,
                        facts,
                        effect,
                        found,
                        replacement,
                    ) {
                        return true;
                    }
                }
            }
            effect.set(effect.get() || !StructuredInlinedValueMethodPass::without_effect(node));
            false
        }
        if !CoreWalk::all_statement(statement)
            .iter()
            .any(|node| local_id(node).is_some_and(|id| absorbable.contains_key(&id)))
        {
            return None;
        }
        let effect = Cell::new(false);
        let found: RefCell<Option<Arc<SemanticExpression>>> = RefCell::new(None);
        let replacement: RefCell<Option<Arc<SemanticExpression>>> = RefCell::new(None);
        let hit = if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            CoreWalk::children(target).iter().any(|c| {
                visit(
                    c,
                    absorbable,
                    read_counts,
                    caller,
                    facts,
                    &effect,
                    &found,
                    &replacement,
                )
            }) || visit(
                value,
                absorbable,
                read_counts,
                caller,
                facts,
                &effect,
                &found,
                &replacement,
            )
        } else {
            CoreWalk::roots(statement).iter().any(|r| {
                visit(
                    r,
                    absorbable,
                    read_counts,
                    caller,
                    facts,
                    &effect,
                    &found,
                    &replacement,
                )
            })
        };
        if !hit {
            return None;
        }
        let found = found.borrow().clone()?;
        let replacement = replacement.borrow().clone()?;
        Some(CoreMap::map_reads_without_written(
            statement,
            &|node: Arc<SemanticExpression>| {
                if StructuralEquality::equal_expression(&node, &found) {
                    replacement.clone()
                } else {
                    node
                }
            },
        ))
    }

    fn setter_writes_only(
        setter: &MethodKey,
        key: &FieldKey,
        receiver: Option<&Arc<SemanticExpression>>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> bool {
        let verdict = facts.resolve_field(key).is_some_and(|field| {
            let found = facts
                .candidates(caller, &field, receiver.map(|r| r.as_ref()))
                .into_iter()
                .find(|candidate| candidate.member.name == setter.name) // NOTE(port): MethodKey 无 identity()，以名等价（candidates 已按触发字段+接收者过滤）
                .filter(|candidate| !candidate.is_static && !candidate.is_overridable);
            match found {
                Some(candidate) => facts.body(&candidate).is_some_and(|body| {
                    InlinedAccessorBodies::is_trivial_setter(&body, &field.name)
                }),
                None => false,
            }
        });
        if trace_named_getter_enabled() {
            eprintln!(
                "[setter-writes] {} {} -> {}",
                caller,
                key.name,
                if verdict { "True" } else { "False" }
            );
        }
        verdict
    }

    fn named_getter_body(
        getter: &MethodKey,
        field: &OutliningMember,
        key: &FieldKey,
        owner: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> (Option<bool>, Option<TypeConstraint>) {
        let (verdict, returned) = {
            let bodied = facts
                .returning_methods(caller, field, Some(owner.as_ref()))
                .into_iter()
                .find(|candidate| candidate.method.name == getter.name && !candidate.is_static);
            match bodied {
                Some(bodied) => match facts.body(&bodied) {
                    Some(body) => {
                        let verdict = Self::template(&body).map(|template| {
                            let node = Self::unconverted(&template);
                            matches!(&node.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), key: read }
                                if param_index(receiver) == -1 && facts.resolve_field(read).is_some_and(|f| f.identity() == field.identity()))
                        });
                        let returned = if verdict == Some(true) {
                            CalleeOutliningFolding::declared_return(&bodied, &body)
                        } else {
                            None
                        };
                        (verdict, returned)
                    }
                    None => (None, None),
                },
                None => (None, None),
            }
        };
        if trace_named_getter_enabled() {
            let verdict_text = match verdict {
                Some(v) => {
                    if v {
                        "True"
                    } else {
                        "False"
                    }
                }
                None => "null",
            };
            eprintln!(
                "[named-getter] {}.{} getter={} field={} verdict={} returnedtype={}",
                key.declaring_type.name,
                key.name,
                getter.name,
                field.identity(),
                verdict_text,
                returned
                    .as_ref()
                    .map(type_render_name)
                    .unwrap_or_else(|| "null".to_string())
            );
        }
        (verdict, returned)
    }

    fn fields_of_ctorless_value(
        expression: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let (object_type, arguments) = match &expression.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                collection_items,
                ..
            } if members.is_empty() && !arguments.is_empty() && collection_items.is_empty() => {
                (object_type.clone(), arguments.clone())
            }
            _ => return None,
        };
        if !matches!(expression.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        let lookup = lookup?;
        let mut layout = lookup
            .value_type_instance_fields(&object_type, Some(&caller.declaring_type))
            .map(|arc| arc.iter().cloned().collect::<Vec<ValueTypeField>>())
            .unwrap_or_default();
        if layout.iter().any(|f| f.key.name.as_ref() == "value__") {
            return None;
        }
        if lookup.is_value_type(&object_type, Some(&caller.declaring_type)) != Some(true) {
            return None;
        }
        let declared = facts.declared_constructor_parameters(caller, &object_type);
        if declared.iter().any(|names| names.len() == arguments.len())
            || (declared.is_empty() && !facts.constructors(caller, &object_type).is_empty())
        {
            return None;
        }
        layout.sort_by_key(|f| f.offset);
        let values: Vec<SemanticExpression> = if layout.len() != arguments.len() {
            let mut next: usize = 0;
            let mut grouped: Vec<SemanticExpression> = Vec::new();
            for field in &layout {
                grouped.push(
                    (*Self::grouped(&field.ty, &arguments, &mut next, caller, lookup, 0)?).clone(),
                );
            }
            if next != arguments.len() {
                return None;
            }
            grouped
        } else {
            arguments.iter().cloned().collect()
        };
        let parameter_types: Arc<[TypeConstraint]> =
            Arc::from(layout.iter().map(|f| f.ty.clone()).collect::<Vec<_>>());
        let members: Arc<[FieldKey]> =
            Arc::from(layout.iter().map(|f| f.key.clone()).collect::<Vec<_>>());
        let mut result = expression.clone();
        if let SemanticExpressionKind::NewObject {
            arguments: slot_args,
            parameter_types: slot_types,
            members: slot_members,
            ..
        } = &mut Arc::make_mut(&mut result).kind
        {
            *slot_args = Arc::from(values);
            *slot_types = parameter_types;
            *slot_members = members;
        }
        Some(result)
    }

    fn grouped(
        ty: &TypeConstraint,
        arguments: &Arc<[SemanticExpression]>,
        next: &mut usize,
        caller: &MethodKey,
        lookup: &dyn IInstanceFieldLookup,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let nested = match ty {
            TypeConstraint::ManagedValue { ty: nested, .. } => nested.clone(),
            _ => {
                return Self::grouped_leaf(arguments, next);
            }
        };
        let mut inner = lookup
            .value_type_instance_fields(&nested, Some(&caller.declaring_type))
            .map(|arc| arc.iter().cloned().collect::<Vec<ValueTypeField>>())
            .unwrap_or_default();
        if inner.is_empty() || inner.iter().any(|f| f.key.name.as_ref() == "value__") {
            return Self::grouped_leaf(arguments, next);
        }
        if depth > 3 {
            return None;
        }
        inner.sort_by_key(|f| f.offset);
        let mut parts: Vec<Arc<SemanticExpression>> = Vec::new();
        for field in &inner {
            parts.push(Self::grouped(
                &field.ty,
                arguments,
                next,
                caller,
                lookup,
                depth + 1,
            )?);
        }
        if let Some(first) = parts.first() {
            if let SemanticExpressionKind::Field {
                receiver: Some(shared),
                key: first_key,
                is_static: false,
            } = &first.kind
            {
                let shared = shared.clone();
                if matches!(&shared.ty, TypeConstraint::ManagedValue { ty: whole, .. } if TypeKey::same_definition(whole, &nested))
                    && FlowEquivalence::is_pure(&shared)
                    && first_key.name == inner[0].key.name
                    && parts
                        .iter()
                        .enumerate()
                        .all(|(index, part)| match &part.kind {
                            SemanticExpressionKind::Field {
                                receiver: Some(other),
                                key: part_key,
                                is_static: false,
                            } => {
                                part_key.name == inner[index].key.name
                                    && StructuralEquality::equal_expression(other, &shared)
                            }
                            _ => false,
                        })
                {
                    return Some(shared);
                }
            }
        }
        let parameter_types: Arc<[TypeConstraint]> =
            Arc::from(inner.iter().map(|f| f.ty.clone()).collect::<Vec<_>>());
        let members: Arc<[FieldKey]> =
            Arc::from(inner.iter().map(|f| f.key.clone()).collect::<Vec<_>>());
        Some(new_object_new(
            &nested,
            parts.iter().map(|p| (**p).clone()).collect(),
            ty.clone(),
            parts
                .first()
                .map(|p| p.evidence.clone())
                .unwrap_or_else(EvidenceSet::empty),
            parameter_types,
            members,
        ))
    }

    fn grouped_leaf(
        arguments: &Arc<[SemanticExpression]>,
        next: &mut usize,
    ) -> Option<Arc<SemanticExpression>> {
        let value = arguments.get(*next)?;
        if matches!(value.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        *next += 1;
        Some(Arc::new(value.clone()))
    }

    fn semantic_of(statement: &StructuredStatement) -> Option<&SemanticStatement> {
        match statement {
            StructuredStatement::Semantic { statement, .. } => Some(statement),
            _ => None,
        }
    }

    fn block_children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        if let StructuredStatement::Block { statements, .. } = statement {
            statements
                .iter()
                .flat_map(StructuredBlocks::children)
                .collect()
        } else {
            StructuredBlocks::children(statement)
        }
    }

    fn absorbable(body: &StructuredStatement) -> HashMap<i32, Arc<SemanticExpression>> {
        fn walk(
            statement: &StructuredStatement,
            body: &StructuredStatement,
            counts: &HashMap<i32, i32>,
            captured: &HashSet<i32>,
            result: &mut HashMap<i32, Arc<SemanticExpression>>,
        ) {
            if let StructuredStatement::Block { statements, .. } = statement {
                let length = statements.len();
                let mut start: usize = 0;
                while start < length {
                    let mut end = start;
                    while end < length {
                        let pure_assign =
                            match StructuredInlinedValueMethodPass::semantic_of(&statements[end]) {
                                Some(semantic) => match &semantic.kind {
                                    SemanticStatementKind::Assign { target, value }
                                        if local_id(target).is_some() =>
                                    {
                                        StructuredInlinedValueMethodPass::pure_value(value)
                                    }
                                    _ => false,
                                },
                                None => false,
                            };
                        if !pure_assign {
                            break;
                        }
                        end += 1;
                    }
                    if end == start || end >= length {
                        start += 1;
                        continue;
                    }
                    let user = match StructuredInlinedValueMethodPass::semantic_of(&statements[end])
                    {
                        Some(semantic) => semantic.clone(),
                        None => {
                            start += 1;
                            continue;
                        }
                    };
                    let mut in_user: HashMap<i32, i32> = HashMap::new();
                    for node in CoreWalk::all_statement(&user) {
                        if let Some(id) = local_id(&node) {
                            *in_user.entry(id).or_insert(0) += 1;
                        }
                    }
                    for index in start..end {
                        let (id, value) =
                            match StructuredInlinedValueMethodPass::semantic_of(&statements[index])
                            {
                                Some(semantic) => match &semantic.kind {
                                    SemanticStatementKind::Assign { target, value } => {
                                        (local_id(target).unwrap(), value.clone())
                                    }
                                    _ => continue,
                                },
                                None => continue,
                            };
                        let mut later: i32 = 0;
                        for other in index + 1..end {
                            if let Some(semantic) =
                                StructuredInlinedValueMethodPass::semantic_of(&statements[other])
                            {
                                if let SemanticStatementKind::Assign {
                                    value: other_value, ..
                                } = &semantic.kind
                                {
                                    for node in CoreWalk::all(Some(other_value)) {
                                        if local_id(&node) == Some(id) {
                                            later += 1;
                                        }
                                    }
                                }
                            }
                        }
                        let mut operands: HashSet<i32> = HashSet::new();
                        for node in CoreWalk::all(Some(&value)) {
                            if let Some(operand) = local_id(&node) {
                                operands.insert(operand);
                            }
                        }
                        let reassigned = !operands.is_empty()
                            && (index + 1..end).any(|other| {
                                if let Some(semantic) =
                                    StructuredInlinedValueMethodPass::semantic_of(
                                        &statements[other],
                                    )
                                {
                                    if let SemanticStatementKind::Assign { target, .. } =
                                        &semantic.kind
                                    {
                                        return local_id(target)
                                            .is_some_and(|t| operands.contains(&t));
                                    }
                                }
                                false
                            });
                        let in_user_count = in_user.get(&id).copied().unwrap_or(0);
                        if in_user_count > 0
                            && !reassigned
                            && counts.get(&id).copied().unwrap_or(0) == 1 + in_user_count + later
                            && !captured.contains(&id)
                            && !CoreWalk::all(Some(&value))
                                .iter()
                                .any(|node| local_id(node) == Some(id))
                            && !StructuredInlinedValueMethodPass::writes_through(&user, id)
                            && ScalarizedValueMerge::writes(body, id)
                                - ScalarizedValueMerge::writes(&statements[end], id)
                                == 1
                        {
                            result.insert(id, value.clone());
                        }
                    }
                    start = end + 1;
                }
            }
            let children = StructuredInlinedValueMethodPass::block_children(statement);
            for child in &children {
                walk(child, body, counts, captured, result);
            }
        }
        let mut counts: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *counts.entry(*id).or_insert(0) += 1;
            }
        }
        let mut captured: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Lambda {
                body: lambda_body, ..
            } = &node.kind
            {
                walk_lambda_captures(lambda_body, &mut captured);
            }
        }
        let mut result: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        walk(body, body, &counts, &captured, &mut result);
        result
    }

    fn pure_value(value: &Arc<SemanticExpression>) -> bool {
        CoreWalk::all(Some(value))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. } => true,
                SemanticExpressionKind::Field {
                    is_static: true, ..
                } => {
                    matches!(node.ty, TypeConstraint::ManagedValue { .. })
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                    && matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    true
                }
                SemanticExpressionKind::Call { .. } => Self::is_pure_call(node),
                SemanticExpressionKind::NewObject { .. } => {
                    KnownPureCalls::is_pure_new_object(node)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: intrinsic_name,
                    arguments: _intrinsic_arguments,
                    ..
                } => SemanticSubstitution::is_select(&**intrinsic_name),
                _ => false,
            })
    }

    fn writes_through(statement: &SemanticStatement, id: i32) -> bool {
        let rooted = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => {
                StructuredLocalWrites::is_rooted_at(target, id)
            }
            _ => false,
        };
        rooted
            || CoreWalk::all_statement(statement)
                .iter()
                .any(|node| match &node.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        if Self::is_pure_call(node) {
                            return false;
                        }
                        let receiver_through = receiver.as_ref().is_some_and(|r| {
                            is_local(r, id) && matches!(r.ty, TypeConstraint::ManagedValue { .. })
                        });
                        receiver_through
                            || arguments.iter().enumerate().any(|(index, argument)| {
                                is_local(argument, id)
                                    && (parameter_types.is_empty()
                                        || index >= parameter_types.len()
                                        || matches!(
                                            parameter_types[index],
                                            TypeConstraint::ManagedByRef { .. }
                                                | TypeConstraint::Unknown { .. }
                                        ))
                            })
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name: intrinsic_name,
                        arguments: intrinsic_arguments,
                        ..
                    } => {
                        !SemanticSubstitution::is_select(&**intrinsic_name)
                            && intrinsic_arguments
                                .iter()
                                .any(|argument| is_local(argument, id))
                    }
                    _ => false,
                })
    }

    #[allow(dead_code)]
    fn merged_reads(body: &StructuredStatement) -> HashMap<i32, Arc<SemanticExpression>> {
        fn walk(
            statement: &StructuredStatement,
            reads: &HashMap<i32, i32>,
            captured: &HashSet<i32>,
            writes: &HashMap<i32, i32>,
            result: &mut HashMap<i32, Arc<SemanticExpression>>,
        ) {
            if let StructuredStatement::Block { statements, .. } = statement {
                for item in statements.iter() {
                    if let Some(semantic) = StructuredInlinedValueMethodPass::semantic_of(item) {
                        if let SemanticStatementKind::Assign { target, value } = &semantic.kind {
                            if let Some(id) = local_id(target) {
                                if reads.get(&id).copied().unwrap_or(0) > 1
                                    && !captured.contains(&id)
                                    && writes.get(&id).copied().unwrap_or(0) <= 1
                                    && !matches!(value.kind, SemanticExpressionKind::Local { .. })
                                {
                                    result.insert(id, value.clone());
                                }
                            }
                        }
                    }
                }
            }
            let children = StructuredInlinedValueMethodPass::block_children(statement);
            for child in &children {
                walk(child, reads, captured, writes, result);
            }
        }
        let mut reads: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *reads.entry(*id).or_insert(0) += 1;
            }
        }
        let mut writes: HashMap<i32, i32> = HashMap::new();
        for statement in StructuredExpressionWalk::semantics(body) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let Some(id) = local_id(target) {
                    *writes.entry(id).or_insert(0) += 1;
                }
            }
        }
        let mut captured: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Lambda {
                body: lambda_body, ..
            } = &node.kind
            {
                walk_lambda_captures(lambda_body, &mut captured);
            }
        }
        let mut result: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        walk(body, &reads, &captured, &writes, &mut result);
        result
    }

    fn identity_getter_read(
        expression: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<SemanticExpression>> {
        let (object_type, argument) = match &expression.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                collection_items,
                ..
            } if members.is_empty() && arguments.len() == 1 && collection_items.is_empty() => {
                (object_type.clone(), arguments[0].clone())
            }
            _ => return None,
        };
        let owner = match &argument.ty {
            TypeConstraint::ManagedReference {
                ty: Some(owner), ..
            } => owner.clone(),
            _ => return None,
        };
        if !facts.constructors(caller, &object_type).is_empty() {
            return None;
        }
        let identity = facts.identity_getter(caller, &owner, &object_type)?;
        Some(call_new(
            identity.method.clone(),
            Some(Arc::new(argument)),
            Vec::new(),
            expression.ty.clone(),
            expression.evidence.clone(),
            Arc::from(Vec::<TypeConstraint>::new()),
        ))
    }

    fn block_statements_of(block: &StructuredStatement) -> Vec<StructuredStatement> {
        match block {
            StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
            _ => Vec::new(),
        }
    }

    fn rewrite_block(
        block: &StructuredStatement,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        whole: &StructuredStatement,
    ) -> StructuredStatement {
        let StructuredStatement::Block { .. } = block else {
            return block.clone();
        };
        let mut changed = false;
        let mut block_statements = Self::block_statements_of(block);
        if let Some(transformed) = Self::rewrite_transforming_public_wrappers(
            &block_statements,
            caller,
            facts,
            whole,
            &mut changed,
        ) {
            block_statements = transformed;
        }
        let block_statements = block_statements;
        let mut output: Vec<StructuredStatement> = Vec::new();
        let mut index: usize = 0;
        while index < block_statements.len() {
            let mut statement = Self::nested(&block_statements[index], caller, facts, whole);
            changed |= statement != block_statements[index];
            // 抽象类分配不出来：拿 klass 当实参、结果没人用的那次调用不是 new（线程静态字段取基址的 helper 留下的，字段读已经折好了）。
            let abstract_new = match Self::semantic_of(&statement) {
                Some(semantic) => match &semantic.kind {
                    SemanticStatementKind::Expression { value } => match &value.kind {
                        SemanticExpressionKind::NewObject {
                            arguments,
                            object_type: made,
                            ..
                        } if arguments.is_empty() => Some(made.clone()),
                        _ => None,
                    },
                    _ => None,
                },
                None => None,
            };
            if let Some(made) = abstract_new {
                if facts.is_abstract_type(&made) {
                    changed = true;
                    index += 1;
                    continue;
                }
            }
            // 条件读了两遍同一个成员，clang 先读进寄存器（`length = x._length; if (length >= 1 && length == x._cursor)`）：代回去才是方法体里的式子。这一句后面没人用就是死的，后面的趟会删。
            if let StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } = &statement
            {
                if index > 0 {
                    let previous =
                        Self::semantic_of(&block_statements[index - 1]).and_then(|semantic| {
                            match &semantic.kind {
                                SemanticStatementKind::Assign { target, value }
                                    if matches!(
                                        target.kind,
                                        SemanticExpressionKind::Local { .. }
                                    ) && matches!(
                                        value.kind,
                                        SemanticExpressionKind::Field { .. }
                                    ) =>
                                {
                                    Some((target.clone(), value.clone()))
                                }
                                _ => None,
                            }
                        });
                    if let Some((temporary, read)) = previous {
                        let temporary_id = local_id(&temporary).unwrap();
                        let condition_reads = CoreWalk::all(Some(condition))
                            .iter()
                            .filter(|node| local_id(node) == Some(temporary_id))
                            .count();
                        if condition_reads > 0 {
                            let inlined = CoreMap::map(
                                condition.clone(),
                                &|node: Arc<SemanticExpression>| {
                                    if local_id(&node) == Some(temporary_id) {
                                        read.clone()
                                    } else {
                                        node
                                    }
                                },
                            );
                            if let Some(outlined) = Self::folded(&inlined, caller, facts)
                                .or_else(|| Self::folded_negation(&inlined, caller, facts))
                            {
                                statement = StructuredStatement::If {
                                    condition: outlined,
                                    then: then.clone(),
                                    otherwise: otherwise.clone(),
                                    evidence: statement.evidence().clone(),
                                };
                                changed = true;
                                // 除了这个条件没人读这个临时局部：连同这次读一起去掉（读进局部的这一句不是源码里的）。
                                let whole_reads = StructuredExpressionWalk::all(whole)
                                    .iter()
                                    .filter(|node| local_id(node) == Some(temporary_id))
                                    .count();
                                if whole_reads == condition_reads + 1 && !output.is_empty() {
                                    output.pop();
                                }
                            }
                        }
                    }
                }
            }
            // 分配可能直接赋给字段链（`this.Options = (BsonString)GetUninitializedObject(…)`，随后经同一条链写字段）：拷贝合并、读回字段那两趟把
            // `x = 分配; this.Options = x; x._value = …` 收成了这个样子，构造照样按经它的写认。
            let allocated_match =
                Self::semantic_of(&statement).and_then(|semantic| match &semantic.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. })
                            || Self::is_field_path(target) =>
                    {
                        Some((semantic.clone(), target.clone(), value.clone()))
                    }
                    _ => None,
                });
            let mut handled = false;
            if let Some((semantic_stmt, created, value)) = allocated_match {
                if let Some((type_key, proven)) = Self::allocated(&value) {
                    if let Some((arguments, parameter_types, consumed, end)) = Self::construction(
                        &block_statements,
                        index + 1,
                        &created,
                        &type_key,
                        proven,
                        caller,
                        facts,
                    ) {
                        let evidence = value.evidence.clone();
                        let new_value =
                            if matches!(value.kind, SemanticExpressionKind::NewObject { .. }) {
                                let mut allocation = value.clone();
                                if let SemanticExpressionKind::NewObject {
                                    arguments: slot_args,
                                    parameter_types: slot_types,
                                    ..
                                } = &mut Arc::make_mut(&mut allocation).kind
                                {
                                    *slot_args = Arc::from(arguments);
                                    *slot_types = parameter_types;
                                }
                                allocation
                            } else {
                                let ty = if matches!(
                                    created.ty,
                                    TypeConstraint::ManagedReference { .. }
                                ) {
                                    created.ty.clone()
                                } else {
                                    TypeConstraint::ManagedReference {
                                        ty: Some(type_key.clone()),
                                        evidence: evidence.clone(),
                                    }
                                };
                                new_object_new(
                                    &type_key,
                                    arguments,
                                    ty,
                                    evidence,
                                    parameter_types,
                                    Arc::from(Vec::<FieldKey>::new()),
                                )
                            };
                        output.push(StructuredStatement::Semantic {
                            statement: SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: created.clone(),
                                    value: new_value,
                                },
                                evidence: semantic_stmt.evidence.clone(),
                            },
                            evidence: statement.evidence().clone(),
                        });
                        for kept in index + 1..end {
                            if !consumed.contains(&kept) {
                                output.push(block_statements[kept].clone());
                            }
                        }
                        index = end - 1;
                        changed = true;
                        handled = true;
                    }
                }
            }
            if handled {
                index += 1;
                continue;
            }
            if let Some((replaced, sequence)) =
                Self::statement_sequence(&output, &statement, caller, facts)
            {
                let new_len = output.len().saturating_sub(replaced);
                output.truncate(new_len);
                output.push(sequence);
                changed = true;
                index += 1;
                continue;
            }
            let value_construction_match = Self::semantic_of(&statement).and_then(|first| {
                Self::written_of(first).and_then(|(_, root, _)| {
                    if let TypeConstraint::ManagedValue { ty: owner, .. } = &root.ty {
                        if StructuredRemainderPass::reads_only(&root) {
                            let owner = owner.clone();
                            Some((first.clone(), root, owner))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
            });
            if let Some((first, root, owner)) = value_construction_match {
                if let Some((values, types, taken, last, dropped_def_index, post_readbacks)) =
                    Self::value_construction(
                        &block_statements,
                        index,
                        &root,
                        &owner,
                        caller,
                        facts,
                        &output,
                        whole,
                    )
                {
                    if !output.is_empty() && Self::is_whole_zero(output.last().unwrap(), &root) {
                        output.pop();
                    }
                    if dropped_def_index >= 0 && (dropped_def_index as usize) < output.len() {
                        output.remove(dropped_def_index as usize);
                    }
                    output.push(StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: root.clone(),
                                value: new_object_new(
                                    &owner,
                                    values,
                                    root.ty.clone(),
                                    first.evidence.clone(),
                                    types,
                                    Arc::from(Vec::<FieldKey>::new()),
                                ),
                            },
                            evidence: first.evidence.clone(),
                        },
                        evidence: statement.evidence().clone(),
                    });
                    for readback in &post_readbacks {
                        output.push(StructuredStatement::Semantic {
                            statement: readback.clone(),
                            evidence: readback.evidence.clone(),
                        });
                    }
                    for kept in index + 1..last {
                        if !taken.contains(&kept) {
                            output.push(block_statements[kept].clone());
                        }
                    }
                    index = last - 1;
                    changed = true;
                    index += 1;
                    continue;
                }
            }
            output.push(statement);
            index += 1;
        }
        if changed {
            StructuredStatement::Block {
                statements: Arc::from(output),
                evidence: block.evidence().clone(),
            }
        } else {
            block.clone()
        }
    }

    fn nested(
        statement: &StructuredStatement,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        whole: &StructuredStatement,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => {
                Self::rewrite_block(statement, caller, facts, whole)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then, caller, facts, whole)),
                otherwise: otherwise
                    .as_ref()
                    .map(|e| Box::new(Self::rewrite_block(e, caller, facts, whole))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body, caller, facts, whole)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body, caller, facts, whole)),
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
                body: Box::new(Self::rewrite_block(body, caller, facts, whole)),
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
                body: Box::new(Self::rewrite_block(body, caller, facts, whole)),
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
                body: Box::new(Self::rewrite_block(body, caller, facts, whole)),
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
                                evidence: case_evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body, caller, facts, whole)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<StructuredStatement>>(),
                ),
                default: Box::new(Self::rewrite_block(default, caller, facts, whole)),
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
                body: Box::new(Self::rewrite_block(body, caller, facts, whole)),
                handler: Box::new(Self::rewrite_block(handler, caller, facts, whole)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: Arc::from(
                    catches
                        .iter()
                        .map(|clause| CatchClause {
                            body: Box::new(Self::rewrite_block(&clause.body, caller, facts, whole)),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.clone(),
                        })
                        .collect::<Vec<CatchClause>>(),
                ),
                finally: finally
                    .as_ref()
                    .map(|f| Box::new(Self::rewrite_block(f, caller, facts, whole))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn named_constructor(
        initializer: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<SemanticExpression>> {
        let (object_type, arguments, members) = match &initializer.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } => (object_type.clone(), arguments.clone(), members.clone()),
            _ => return None,
        };
        if !matches!(initializer.ty, TypeConstraint::ManagedValue { .. })
            && !(object_type.namespace.as_ref() == "System"
                && object_type.name.starts_with("Tuple`"))
        {
            return None;
        }
        if members.is_empty() {
            return None;
        }
        let mut matched: Option<Arc<SemanticExpression>> = None;
        for names in facts.declared_constructor_parameters(caller, &members[0].declaring_type) {
            if names.len() != members.len() {
                continue;
            }
            let ordered: Vec<i32> = names
                .iter()
                .map(|name| {
                    members
                        .iter()
                        .position(|member| plain_name(&member.name) == plain_name(name))
                        .map(|p| p as i32)
                        .unwrap_or(-1)
                })
                .collect();
            let mut distinct: HashSet<i32> = HashSet::new();
            let all_present = ordered.iter().all(|at| *at >= 0 && distinct.insert(*at));
            if all_present && distinct.len() == ordered.len() {
                if matched.is_some() {
                    return None;
                }
                let mut result = initializer.clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: slot_args,
                    parameter_types: slot_types,
                    members: slot_members,
                    ..
                } = &mut Arc::make_mut(&mut result).kind
                {
                    *slot_args = Arc::from(
                        ordered
                            .iter()
                            .map(|at| arguments[*at as usize].clone())
                            .collect::<Vec<SemanticExpression>>(),
                    );
                    *slot_types = Arc::from(Vec::<TypeConstraint>::new());
                    *slot_members = Arc::from(Vec::<FieldKey>::new());
                }
                matched = Some(result);
            }
        }
        matched
    }

    fn trace_initializer(initializer: &Arc<SemanticExpression>, why: &str) {
        if trace_initializer_enabled() {
            if let SemanticExpressionKind::NewObject {
                object_type,
                members,
                ..
            } = &initializer.kind
            {
                let names: Vec<&str> = members.iter().map(|m| m.name.as_ref()).collect();
                eprintln!(
                    "[init-ctor] new {} {{ {} }}：{}",
                    object_type.full_name(),
                    names.join(", "),
                    why
                );
            }
        }
    }

    fn initializer_constructor(
        initializer: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<SemanticExpression>> {
        let (object_type, arguments, members) = match &initializer.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } => (object_type.clone(), arguments.clone(), members.clone()),
            _ => return None,
        };
        let mut written: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
        let mut inaccessible = false;
        for (member, value) in members.iter().zip(arguments.iter()) {
            let field = match facts.resolve_field(member) {
                Some(field) => field,
                None => return Self::named_constructor(initializer, caller, facts),
            };
            if written.contains_key(&field.identity()) {
                return None;
            }
            written.insert(field.identity(), Arc::new(value.clone()));
            inaccessible |= facts.is_writable(caller, &field) == Some(false);
        }
        if !inaccessible {
            return None;
        }
        let candidates = facts.constructors(caller, &object_type);
        for candidate in &candidates {
            let Some(body) = facts.body(candidate) else {
                Self::trace_initializer(initializer, &format!("{} 没有体", candidate.method));
                continue;
            };
            let mut flattened: Vec<(String, Arc<SemanticExpression>)> = Vec::new();
            if !Self::flatten(&body, None, &mut flattened, facts, 0, None, None, false)
                || flattened.len() < written.len()
            {
                Self::trace_initializer(
                    initializer,
                    &format!(
                        "{} 的体摊不成字段写（{} / {}）",
                        candidate.method,
                        flattened.len(),
                        written.len()
                    ),
                );
                continue;
            }
            let parameters = ordered_parameters(&body);
            let mut bound: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
            let mut covered: i32 = 0;
            let mut matches = true;
            for (field, pattern) in &flattened {
                if let Some(value) = written.get(field) {
                    covered += 1;
                    let ok = Self::unify(pattern, value, &mut bound, facts, 0);
                    matches &= ok;
                } else {
                    // 初始化器里没有的字段是零：形参取零，常量零不用绑。
                    let ok = match &pattern.kind {
                        SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => {
                            if bound.contains_key(index) {
                                false
                            } else {
                                bound.insert(
                                    *index,
                                    constant_zero(pattern.ty.clone(), initializer.evidence.clone()),
                                );
                                true
                            }
                        }
                        SemanticExpressionKind::Constant { .. } => {
                            SemanticConstants::try_int64(pattern) == Some(0)
                        }
                        _ => false,
                    };
                    matches &= ok;
                }
            }
            if !matches
                || covered != written.len() as i32
                || parameters
                    .iter()
                    .any(|p| !bound.contains_key(&param_index(p)))
            {
                Self::trace_initializer(
                    initializer,
                    &format!(
                        "{} 对不上（matches={} covered={}/{} 形参 {} 绑了 {}）",
                        candidate.method,
                        if matches { "True" } else { "False" },
                        covered,
                        written.len(),
                        parameters.len(),
                        bound.len()
                    ),
                );
                continue;
            }
            if candidate.has_same_arity_overload {
                let bound_values: Vec<SemanticExpression> = parameters
                    .iter()
                    .map(|p| (*bound[&param_index(p)]).clone())
                    .collect();
                if !CalleeOutliningFolding::binds_by_exact_types(&bound_values, &body) {
                    Self::trace_initializer(
                        initializer,
                        &format!(
                            "{} 对不上（matches={} covered={}/{} 形参 {} 绑了 {}）",
                            candidate.method,
                            if matches { "True" } else { "False" },
                            covered,
                            written.len(),
                            parameters.len(),
                            bound.len()
                        ),
                    );
                    continue;
                }
            }
            let result_arguments: Vec<SemanticExpression> = parameters
                .iter()
                .map(|p| (*bound[&param_index(p)]).clone())
                .collect();
            let result_types: Arc<[TypeConstraint]> = Arc::from(
                parameters
                    .iter()
                    .map(|p| p.ty.clone())
                    .collect::<Vec<TypeConstraint>>(),
            );
            let mut result = initializer.clone();
            if let SemanticExpressionKind::NewObject {
                arguments: slot_args,
                parameter_types: slot_types,
                members: slot_members,
                ..
            } = &mut Arc::make_mut(&mut result).kind
            {
                *slot_args = Arc::from(result_arguments);
                *slot_types = result_types;
                *slot_members = Arc::from(Vec::<FieldKey>::new());
            }
            return Some(result);
        }
        Self::trace_initializer(
            initializer,
            &format!("没有体对得上的构造（候选 {} 个）", candidates.len()),
        );
        // 没有这样的构造，有返回这个值的静态方法（转换运算符）体就是这个初始化器：LayerMask 只能经 implicit 转换写 m_Mask（`new LayerMask { m_Mask = -1 }` 是 `(LayerMask)(-1)`）。
        for candidate in facts.static_functions(caller, &object_type) {
            if !facts.matches_metadata_return_type(&candidate, &object_type) {
                continue;
            }
            let Some(body) = facts.body(&candidate) else {
                continue;
            };
            let returned_ok = match &body.return_type {
                TypeConstraint::ManagedValue { ty: returned, .. } => {
                    TypeKey::same_definition(returned, &object_type)
                }
                _ => false,
            };
            if !returned_ok {
                continue;
            }
            let parameters = ordered_parameters(&body);
            let mut bound: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
            let matched = match Self::template(&body) {
                Some(template) => match &template.kind {
                    SemanticExpressionKind::NewObject {
                        members: template_members,
                        arguments: template_arguments,
                        ..
                    } if !template_members.is_empty() => {
                        template_members.as_ref() == members.as_ref()
                            && template_arguments.iter().zip(arguments.iter()).all(
                                |(pattern, value)| {
                                    Self::unify(
                                        &Arc::new(pattern.clone()),
                                        &Arc::new(value.clone()),
                                        &mut bound,
                                        facts,
                                        0,
                                    )
                                },
                            )
                    }
                    SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => {
                        arguments.len() == 1
                            && Self::unify(
                                &template,
                                &Arc::new(arguments[0].clone()),
                                &mut bound,
                                facts,
                                0,
                            )
                    }
                    _ => false,
                },
                None => false,
            };
            if matched
                && parameters
                    .iter()
                    .all(|p| bound.contains_key(&param_index(p)))
            {
                let call_arguments: Vec<SemanticExpression> = parameters
                    .iter()
                    .map(|p| (*bound[&param_index(p)]).clone())
                    .collect();
                let call_types: Arc<[TypeConstraint]> = Arc::from(
                    parameters
                        .iter()
                        .map(|p| p.ty.clone())
                        .collect::<Vec<TypeConstraint>>(),
                );
                return Some(call_new(
                    candidate.method.clone(),
                    None,
                    call_arguments,
                    initializer.ty.clone(),
                    initializer.evidence.clone(),
                    call_types,
                ));
            }
        }
        Self::named_constructor(initializer, caller, facts)
    }

    fn uncast(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind {
            if operator.as_ref() != "cast" {
                break;
            }
            current = operand.clone();
        }
        current
    }

    fn value_construction(
        block_statements: &[StructuredStatement],
        start: usize,
        root: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        preceding: &[StructuredStatement],
        whole: &StructuredStatement,
    ) -> Option<(
        Vec<SemanticExpression>,
        Arc<[TypeConstraint]>,
        HashSet<usize>,
        usize,
        i32,
        Vec<SemanticStatement>,
    )> {
        let mut writes: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
        let mut written: HashMap<String, usize> = HashMap::new();
        let mut field_keys: HashMap<String, FieldKey> = HashMap::new();
        let mut inaccessible: HashSet<String> = HashSet::new();
        let mut end = start;
        while end < block_statements.len() {
            let statement = match Self::semantic_of(&block_statements[end]) {
                Some(statement) => statement.clone(),
                None => break,
            };
            let written_tuple = Self::written_of(&statement)
                .or_else(|| Self::trivial_setter_write(&statement, root, caller, facts));
            let (key, receiver, written0) = match written_tuple {
                Some(tuple) => tuple,
                None => break,
            };
            if !StructuralEquality::equal_expression(&receiver, root) {
                break;
            }
            // 读的是这几句里已经写过的字段（`ray.m_Direction` 写完再按 `plane.normal` 读回 m_Normal）：就是写进去的那个值，与构造体里读 this.f 一样代回去比。
            let value = Self::reads_of_written(&written0, root, &writes, facts);
            if CoreWalk::all(Some(&value))
                .iter()
                .any(|node| StructuralEquality::equal_expression(node, root))
            {
                break;
            }
            let member = match facts.resolve_field(&key) {
                Some(member) => member,
                None => break,
            };
            if writes.contains_key(&member.identity()) {
                break;
            }
            writes.insert(member.identity(), value);
            written.insert(member.identity(), end);
            field_keys.insert(member.identity(), key);
            if facts.is_writable(caller, &member) == Some(false) {
                inaccessible.insert(member.identity());
            }
            end += 1;
        }
        if inaccessible.is_empty() {
            return None;
        }
        let zeroed = start > 0 && Self::is_whole_zero(&block_statements[start - 1], root);
        for candidate in facts.constructors(caller, type_key) {
            let Some(body) = facts.body(&candidate) else {
                continue;
            };
            if body.parameters.iter().all(|p| param_index(p) < 0) {
                continue;
            }
            let bound = match Self::bind_constructor_with_line(
                &body, &candidate, &writes, facts, zeroed, None, None, false,
            ) {
                Some(bound) => bound,
                None => continue,
            };
            if !inaccessible
                .iter()
                .all(|field| bound.fields.contains(field))
            {
                continue;
            }
            let parameters = ordered_parameters(&body);
            if parameters
                .iter()
                .any(|p| !bound.values.contains_key(&param_index(p)))
            {
                continue;
            }
            if candidate.has_same_arity_overload {
                let bound_values: Vec<SemanticExpression> = parameters
                    .iter()
                    .map(|p| (*bound.values[&param_index(p)]).clone())
                    .collect();
                if !CalleeOutliningFolding::binds_by_exact_types(&bound_values, &body) {
                    continue;
                }
            }
            let arguments: Vec<SemanticExpression> = parameters
                .iter()
                .map(|p| (*bound.values[&param_index(p)]).clone())
                .collect();
            let types: Arc<[TypeConstraint]> = Arc::from(
                parameters
                    .iter()
                    .map(|p| p.ty.clone())
                    .collect::<Vec<TypeConstraint>>(),
            );
            let consumed: HashSet<usize> = bound.fields.iter().map(|f| written[f]).collect();
            return Some((arguments, types, consumed, end, -1, Vec::new()));
        }
        // clang 常把构造体里计算并写入私有字段的纯表达式（例如 `direction = Vector3.forward.normalized; ray.m_Direction = direction;`）
        // 复用给后续读 `ray.direction` 的位置（CSE）。若该单赋值纯局部 `L` 在其定义与构造之间没有被读过，
        // 且对应字段有经体核实的公开属性取值器（`Ray.get_direction`），展开 `L` 的定义去匹配构造函数，
        // 匹配成功后改为 `ray = new Ray(...); direction = ray.direction;`（完全等价、无多余计算、无 CS0122）。
        let mut local_write_counts: HashMap<i32, i32> = HashMap::new();
        for statement in StructuredExpressionWalk::semantics(whole) {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let Some(id) = local_id(target) {
                    *local_write_counts.entry(id).or_insert(0) += 1;
                }
            }
        }
        for member_id in inaccessible.clone() {
            let cse_local = match writes.get(&member_id) {
                Some(value) if matches!(value.kind, SemanticExpressionKind::Local { .. }) => {
                    value.clone()
                }
                _ => continue,
            };
            let cse_id = local_id(&cse_local).unwrap();
            if local_write_counts.get(&cse_id).copied().unwrap_or(0) != 1 {
                continue;
            }
            let field_key = match field_keys.get(&member_id) {
                Some(key) => key.clone(),
                None => continue,
            };
            let resolved_field = match facts.resolve_field(&field_key) {
                Some(field) => field,
                None => continue,
            };
            let getter_key =
                match facts.named_getter(caller, &resolved_field, &field_key.declaring_type) {
                    Some(getter) => getter,
                    None => continue,
                };
            let (verdict, getter_type) = Self::named_getter_body(
                &getter_key,
                &resolved_field,
                &field_key,
                root,
                caller,
                facts,
            );
            if verdict != Some(true) {
                continue;
            }
            let mut def_index: i32 = -1;
            let mut def_value: Option<Arc<SemanticExpression>> = None;
            for p in (0..preceding.len()).rev() {
                let matched =
                    Self::semantic_of(&preceding[p]).and_then(|semantic| match &semantic.kind {
                        SemanticStatementKind::Assign { target, value }
                            if local_id(target) == Some(cse_id) =>
                        {
                            Some(value.clone())
                        }
                        _ => None,
                    });
                if let Some(rhs) = matched {
                    def_index = p as i32;
                    def_value = Some(rhs);
                    break;
                }
                if StructuredExpressionWalk::all(&preceding[p])
                    .iter()
                    .any(|node| local_id(node) == Some(cse_id))
                {
                    break;
                }
            }
            let def_value = match def_value {
                Some(value) if def_index >= 0 && Self::pure_template(&value) => value,
                _ => continue,
            };
            let mut expanded_writes = writes.clone();
            expanded_writes.insert(member_id.clone(), def_value);
            for candidate in facts.constructors(caller, type_key) {
                let Some(body) = facts.body(&candidate) else {
                    continue;
                };
                if body.parameters.iter().all(|p| param_index(p) < 0) {
                    continue;
                }
                let bound = match Self::bind_constructor_with_line(
                    &body,
                    &candidate,
                    &expanded_writes,
                    facts,
                    zeroed,
                    None,
                    None,
                    false,
                ) {
                    Some(bound) => bound,
                    None => continue,
                };
                if !inaccessible
                    .iter()
                    .all(|field| bound.fields.contains(field))
                {
                    continue;
                }
                let parameters = ordered_parameters(&body);
                if parameters
                    .iter()
                    .any(|p| !bound.values.contains_key(&param_index(p)))
                {
                    continue;
                }
                if candidate.has_same_arity_overload {
                    let bound_values: Vec<SemanticExpression> = parameters
                        .iter()
                        .map(|p| (*bound.values[&param_index(p)]).clone())
                        .collect();
                    if !CalleeOutliningFolding::binds_by_exact_types(&bound_values, &body) {
                        continue;
                    }
                }
                let arguments: Vec<SemanticExpression> = parameters
                    .iter()
                    .map(|p| (*bound.values[&param_index(p)]).clone())
                    .collect();
                let types: Arc<[TypeConstraint]> = Arc::from(
                    parameters
                        .iter()
                        .map(|p| p.ty.clone())
                        .collect::<Vec<TypeConstraint>>(),
                );
                let consumed: HashSet<usize> = bound.fields.iter().map(|f| written[f]).collect();
                let readback_call = call_new_accessor(
                    getter_key.clone(),
                    Some(root.clone()),
                    Vec::new(),
                    getter_type.clone().unwrap_or_else(|| cse_local.ty.clone()),
                    cse_local.evidence.clone(),
                    Arc::from(Vec::<TypeConstraint>::new()),
                    InlinedAccessorKind::Getter,
                    Some(field_key.clone()),
                );
                let readback = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: cse_local.clone(),
                        value: readback_call,
                    },
                    evidence: cse_local.evidence.clone(),
                };
                return Some((arguments, types, consumed, end, def_index, vec![readback]));
            }
        }
        None
    }

    /// 值里对 `root` 已写过的字段的读（字段本身，或后备字段是它的内联取值器）换成写进去的值；没有这种读时原样。
    fn reads_of_written(
        value: &Arc<SemanticExpression>,
        root: &Arc<SemanticExpression>,
        writes: &HashMap<String, Arc<SemanticExpression>>,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Arc<SemanticExpression> {
        if writes.is_empty() {
            return value.clone();
        }
        CoreMap::map(value.clone(), &|node: Arc<SemanticExpression>| {
            let read_key: Option<FieldKey> = match &node.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(owner),
                    key,
                } => {
                    if StructuralEquality::equal_expression(owner, root) {
                        Some(key.clone())
                    } else {
                        None
                    }
                }
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(backing),
                    receiver: Some(owner),
                    arguments,
                    ..
                } if arguments.is_empty() => {
                    if StructuralEquality::equal_expression(owner, root) {
                        Some(backing.clone())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(read) = read_key {
                if let Some(field) = facts.resolve_field(&read) {
                    if let Some(stored) = writes.get(&field.identity()) {
                        return stored.clone();
                    }
                }
            }
            node
        })
    }

    /// 还没带实参的分配：`new T()`，或 `(T)GetUninitializedObject(typeof(T))`（T 没有无参构造，`LeftoverAllocationFolding` 留下的）——后者本身就证明构造被内联了。
    fn allocated(value: &Arc<SemanticExpression>) -> Option<(TypeKey, bool)> {
        if let SemanticExpressionKind::NewObject {
            arguments,
            members,
            object_type: created,
            ..
        } = &value.kind
        {
            if matches!(value.ty, TypeConstraint::ManagedReference { .. })
                && arguments.is_empty()
                && members.is_empty()
            {
                return Some((created.clone(), false));
            }
        }
        let target: Option<TypeKey> = match &value.kind {
            SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "cast" => {
                match &value.ty {
                    TypeConstraint::ManagedReference { ty: Some(cast), .. } => Some(cast.clone()),
                    _ => None,
                }
            }
            _ => None,
        };
        let mut current = value.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "cast" =>
                {
                    current = operand.clone();
                }
                _ => break,
            }
        }
        if let SemanticExpressionKind::Call {
            display_name,
            receiver,
            arguments,
            ..
        } = &current.kind
        {
            if display_name.as_ref() == UNINITIALIZED_NAME
                && receiver.is_none()
                && arguments.len() == 1
            {
                let klass = &arguments[0];
                let probe = intrinsic_new(
                    "object_new",
                    vec![klass.clone()],
                    klass.ty.clone(),
                    klass.evidence.clone(),
                );
                if let Some(literal) = AllocationCtorFolding::type_of_unknown_new(
                    &probe,
                    &indexmap::IndexMap::new(),
                    false,
                ) {
                    let chosen = match &target {
                        Some(shaped) if TypeKey::same_definition(shaped, &literal) => {
                            shaped.clone()
                        }
                        _ => literal,
                    };
                    return Some((chosen, true));
                }
            }
        }
        None
    }

    fn creation_is_created(
        created: &Arc<SemanticExpression>,
        expression: &Arc<SemanticExpression>,
    ) -> bool {
        if let Some(id) = local_id(created) {
            is_local(&Self::uncast(expression), id)
        } else {
            StructuralEquality::equal_expression(&Self::uncast(expression), created)
        }
    }

    fn creation_mentions(
        created: &Arc<SemanticExpression>,
        expression: &Arc<SemanticExpression>,
    ) -> bool {
        CoreWalk::all(Some(expression)).iter().any(|node| {
            if let Some(id) = local_id(created) {
                local_id(node) == Some(id)
            } else {
                StructuralEquality::equal_expression(node, created)
            }
        })
    }

    fn creation_calls(expression: &Arc<SemanticExpression>) -> bool {
        CoreWalk::all(Some(expression)).iter().any(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::RuntimeIntrinsic { .. }
            )
        })
    }

    /// 紧跟分配的几句写和 T 的某个带参构造对得上时：实参、形参类型、吃掉的语句（其余的写是构造之后用户自己写的）、这段写的尾。
    fn construction(
        block_statements: &[StructuredStatement],
        start: usize,
        created: &Arc<SemanticExpression>,
        type_key: &TypeKey,
        proven: bool,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<(
        Vec<SemanticExpression>,
        Arc<[TypeConstraint]>,
        HashSet<usize>,
        usize,
    )> {
        // 新对象在局部里，或者已经直接存进了字段链：经字段链写的话链每次都重读，中间不许有调用（被调方可能改了那个字段）。
        let path = !matches!(created.kind, SemanticExpressionKind::Local { .. });
        let mut writes: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
        let mut written: HashMap<String, usize> = HashMap::new();
        let mut inaccessible: HashSet<String> = HashSet::new();
        let mut constructor_calls: HashSet<usize> = HashSet::new();
        // 对新对象的方法调用也收着；每次写记下它前面有几次这样的调用（段号），候选构造体里的调用要按先后对上。
        let mut call_sites: Vec<(usize, Arc<SemanticExpression>)> = Vec::new();
        let mut segment: HashMap<String, i32> = HashMap::new();
        // 新对象已经存了出去，构造体剩下的写排在后面。中间没有调用、写的值不读那个位置，这次存留在原处就排在构造之后。
        let mut escapes: Vec<Arc<SemanticExpression>> = Vec::new();
        let reads_escape = |value: &Arc<SemanticExpression>,
                            escapes: &[Arc<SemanticExpression>]| {
            CoreWalk::all(Some(value)).iter().any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                ) || escapes
                    .iter()
                    .any(|target| StructuralEquality::equal_expression(node, target))
            })
        };
        let mut end = start;
        while end < block_statements.len() {
            let statement = match Self::semantic_of(&block_statements[end]) {
                Some(statement) => statement.clone(),
                None => break,
            };
            // 零实参的构造调用。
            let empty_ctor = match &statement.kind {
                SemanticStatementKind::Expression { value } => match &value.kind {
                    SemanticExpressionKind::Call {
                        method: Some(m),
                        arguments,
                        receiver: Some(constructed),
                        ..
                    } if m.name.as_ref() == ".ctor" && arguments.is_empty() => {
                        Some(constructed.clone())
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(constructed) = empty_ctor {
                if Self::creation_is_created(created, &constructed) && !path && escapes.is_empty() {
                    constructor_calls.insert(end);
                    end += 1;
                    continue;
                }
            }
            // 带实参的构造调用：派生构造只转调基类构造、整段内联进来。
            let base_ctor = match &statement.kind {
                SemanticStatementKind::Expression { value } => match &value.kind {
                    SemanticExpressionKind::Call {
                        method: Some(m),
                        arguments,
                        receiver: Some(based),
                        ..
                    } if m.name.as_ref() == ".ctor" && !arguments.is_empty() => {
                        Some((based.clone(), value.clone()))
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((based, invoked)) = base_ctor {
                if Self::creation_is_created(created, &based) && !path && escapes.is_empty() {
                    call_sites.push((end, invoked));
                    end += 1;
                    continue;
                }
            }
            // 折回属性的内联 setter 在机器码里就是一次字段写，按写认（下面的 Written），不算调用。
            let method_call = match &statement.kind {
                SemanticStatementKind::Expression { value } => match &value.kind {
                    SemanticExpressionKind::Call {
                        method: Some(m),
                        inlined_accessor,
                        receiver: Some(callee),
                        ..
                    } if m.name.as_ref() != ".ctor"
                        && *inlined_accessor != InlinedAccessorKind::Setter =>
                    {
                        Some((callee.clone(), value.clone()))
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((callee, invoked)) = method_call {
                if Self::creation_is_created(created, &callee) && !path && escapes.is_empty() {
                    call_sites.push((end, invoked));
                    end += 1;
                    continue;
                }
            }
            // 存出去（新对象已存进字段链/局部之外的位置）。
            let escape_match = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(
                        target.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                            | SemanticExpressionKind::Local { .. }
                    ) =>
                {
                    Some((target.clone(), value.clone()))
                }
                _ => None,
            };
            if let Some((escape_target, escaped)) = escape_match {
                if Self::creation_is_created(created, &escaped)
                    && !Self::creation_calls(&escape_target)
                    && !Self::creation_mentions(created, &escape_target)
                {
                    escapes.push(escape_target);
                    end += 1;
                    continue;
                }
            }
            let written_tuple = Self::written_of(&statement);
            let (key, receiver, value) = match written_tuple {
                Some(tuple) => tuple,
                None => break,
            };
            if !Self::creation_is_created(created, &receiver)
                || (!escapes.is_empty() && reads_escape(&value, &escapes))
                || (path && Self::creation_calls(&value))
                || Self::creation_mentions(created, &value)
            {
                break;
            }
            let member = match facts.resolve_field(&key) {
                Some(member) => member,
                None => break,
            };
            if writes.contains_key(&member.identity()) {
                break;
            }
            writes.insert(member.identity(), value);
            written.insert(member.identity(), end);
            segment.insert(member.identity(), call_sites.len() as i32);
            if facts.is_writable(caller, &member) == Some(false) {
                inaccessible.insert(member.identity());
            }
            end += 1;
        }
        if inaccessible.is_empty() && !proven {
            return None;
        }
        let mut best: Option<(
            Vec<SemanticExpression>,
            Arc<[TypeConstraint]>,
            HashSet<usize>,
            usize,
        )> = None;
        let mut best_stores: i32 = 0;
        let base_call_sites: i32 = call_sites
            .iter()
            .filter(|(_, call)| match &call.kind {
                SemanticExpressionKind::Call {
                    method: Some(m), ..
                } => m.name.as_ref() == ".ctor",
                _ => false,
            })
            .count() as i32;
        let tracing = trace_inlined_ctor_enabled();
        let ctor_candidates = facts.constructors(caller, type_key);
        if tracing {
            eprintln!(
                "[inlined-ctor] {} 写 [{}] 调用 {}（基类构造 {}） 候选 {}",
                type_key.full_name(),
                writes.keys().cloned().collect::<Vec<String>>().join(","),
                call_sites.len(),
                base_call_sites,
                ctor_candidates.len()
            );
        }
        for candidate in &ctor_candidates {
            let mut template_calls: Vec<(i32, Arc<SemanticExpression>)> = Vec::new();
            if tracing {
                let mut trace_calls: Vec<(i32, Arc<SemanticExpression>)> = Vec::new();
                let trace_body = facts.body(candidate);
                let trace_bound = trace_body.as_ref().and_then(|body| {
                    Self::bind_constructor(
                        body,
                        &writes,
                        facts,
                        false,
                        None,
                        Some(&mut trace_calls),
                        base_call_sites > 0,
                    )
                });
                let bound_text = match &trace_bound {
                    None => "失败".to_string(),
                    Some(bound) => format!(
                        "字段 {} 调用 {} 对上 {}",
                        bound.fields.len(),
                        trace_calls.len(),
                        if Self::calls_line_up(
                            &trace_calls,
                            &call_sites,
                            &mut bound.values.clone(),
                            &bound.fields,
                            &bound.positions,
                            &segment,
                            facts
                        ) {
                            "True"
                        } else {
                            "False"
                        }
                    ),
                };
                let template_text: Vec<String> = trace_calls
                    .iter()
                    .map(|(_, call)| crate::semantics::semantic_dump::expression(call))
                    .collect();
                let sites_text: Vec<String> = call_sites
                    .iter()
                    .map(|(_, call)| crate::semantics::semantic_dump::expression(call))
                    .collect();
                eprintln!(
                    "[inlined-ctor]   {} 体 {} 绑定 {} 模板调用 [{}] 调用方 [{}]",
                    candidate.method,
                    if trace_body.is_some() { "有" } else { "无" },
                    bound_text,
                    template_text.join(" | "),
                    sites_text.join(" | ")
                );
            }
            let Some(body) = facts.body(candidate) else {
                continue;
            };
            let mut bound = match Self::bind_constructor(
                &body,
                &writes,
                facts,
                false,
                None,
                Some(&mut template_calls),
                base_call_sites > 0,
            ) {
                Some(bound) => bound,
                None => continue,
            };
            if !Self::calls_line_up(
                &template_calls,
                &call_sites,
                &mut bound.values,
                &bound.fields,
                &bound.positions,
                &segment,
                facts,
            ) {
                continue;
            }
            // 调用方的基类构造调用必须由模板吃掉：留在 `new T(…)` 之后就是对造好的对象再构造一次。
            let taken_base = call_sites
                .iter()
                .take(template_calls.len())
                .filter(|(_, call)| match &call.kind {
                    SemanticExpressionKind::Call {
                        method: Some(m), ..
                    } => m.name.as_ref() == ".ctor",
                    _ => false,
                })
                .count() as i32;
            if taken_base != base_call_sites {
                continue;
            }
            if !inaccessible
                .iter()
                .filter(|field| {
                    segment.get(*field).copied().unwrap_or(i32::MAX) <= template_calls.len() as i32
                })
                .all(|field| bound.fields.contains(field))
            {
                continue;
            }
            // 对上的写和调用都算：只转调基类构造的派生构造（`: base(rawJson, JTokenType.Raw)`）一个字段都不写，只对上那次调用。
            if bound.fields.len() as i32 + template_calls.len() as i32 <= best_stores {
                continue;
            }
            let parameters = ordered_parameters(&body);
            if parameters
                .iter()
                .any(|p| !bound.values.contains_key(&param_index(p)))
            {
                continue;
            }
            // 有同元数的重载、实参的静态类型又不正好是形参类型：转成形参类型。
            let bound_values: Vec<SemanticExpression> = parameters
                .iter()
                .map(|p| (*bound.values[&param_index(p)]).clone())
                .collect();
            let exact = !candidate.has_same_arity_overload
                || CalleeOutliningFolding::binds_by_exact_types(&bound_values, &body);
            let declared: Arc<[TypeConstraint]> = Arc::from(
                parameters
                    .iter()
                    .map(|p| p.ty.clone())
                    .collect::<Vec<TypeConstraint>>(),
            );
            if tracing {
                let names: Vec<String> = declared.iter().map(type_render_name).collect();
                eprintln!(
                    "[inlined-ctor]   选 {} exact={} 形参=[{}]",
                    candidate.method,
                    if exact { "True" } else { "False" },
                    names.join(",")
                );
            }
            best_stores = bound.fields.len() as i32 + template_calls.len() as i32;
            let arguments: Vec<SemanticExpression> = parameters
                .iter()
                .enumerate()
                .map(|(position, p)| {
                    let value = bound.values[&param_index(p)].clone();
                    if exact {
                        (*value).clone()
                    } else {
                        (*Self::as_parameter(&value, &declared[position])).clone()
                    }
                })
                .collect();
            let mut consumed: HashSet<usize> = constructor_calls.clone();
            for field in &bound.fields {
                consumed.insert(written[field]);
            }
            for (site_index, _) in call_sites.iter().take(template_calls.len()) {
                consumed.insert(*site_index);
            }
            best = Some((arguments, declared, consumed, end));
        }
        best
    }

    fn calls_line_up(
        template: &[(i32, Arc<SemanticExpression>)],
        sites: &[(usize, Arc<SemanticExpression>)],
        bound_values: &mut HashMap<i32, Arc<SemanticExpression>>,
        bound_fields: &HashSet<String>,
        bound_positions: &HashMap<String, i32>,
        segment: &HashMap<String, i32>,
        facts: &dyn ICalleeOutliningFacts,
    ) -> bool {
        if template.len() > sites.len() {
            return false;
        }
        for index in 0..template.len() {
            if !Self::unify(&template[index].1, &sites[index].1, bound_values, facts, 0) {
                return false;
            }
        }
        bound_fields.iter().all(|field| {
            segment.get(field).copied().unwrap_or(i32::MIN)
                == template
                    .iter()
                    .filter(|(writes_at, _)| *writes_at <= bound_positions[field])
                    .count() as i32
        }) && segment
            .iter()
            .all(|(field, value)| bound_fields.contains(field) || *value >= template.len() as i32)
    }

    /// 未被内联的普通 setter 调用（如 `ray.set_origin(position)`），核实其体就是 `this.f = value` 时按写 `f` 参与构造匹配。
    fn trivial_setter_write(
        statement: &SemanticStatement,
        root: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<(FieldKey, Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let (setter_method, receiver, value) = match &statement.kind {
            SemanticStatementKind::Expression { value: call } => match &call.kind {
                SemanticExpressionKind::Call {
                    method: Some(m),
                    receiver: Some(receiver),
                    arguments,
                    ..
                } if m.name.starts_with("set_") && arguments.len() == 1 => {
                    (m.clone(), receiver.clone(), Arc::new(arguments[0].clone()))
                }
                _ => return None,
            },
            _ => return None,
        };
        if !StructuralEquality::equal_expression(&receiver, root) {
            return None;
        }
        let property = &setter_method.name[4..];
        let getter_key = MethodKey::new(
            setter_method.declaring_type.clone(),
            Arc::from(format!("get_{property}")),
        );
        if facts.resolve_method(&getter_key).is_none() {
            return None;
        }
        let setter_member = facts.resolve_method(&setter_method)?;
        let candidate = facts
            .returning_methods(caller, &setter_member, Some(receiver.as_ref()))
            .into_iter()
            .chain(facts.candidates(caller, &setter_member, Some(receiver.as_ref())))
            .find(|item| {
                !item.is_static
                    && !item.is_overridable
                    && item.member.identity() == setter_member.identity()
            });
        let candidate = candidate?;
        let body = facts.body(&candidate)?;
        let mut flattened: Vec<(String, Arc<SemanticExpression>)> = Vec::new();
        if !Self::flatten(&body, None, &mut flattened, facts, 0, None, None, false)
            && !Self::structured_line(&candidate, facts).is_some_and(|line| {
                Self::flatten(
                    &body,
                    None,
                    &mut flattened,
                    facts,
                    0,
                    Some(&line),
                    None,
                    false,
                )
            })
        {
            return None;
        }
        // 从 body 里直接取回被写字段的精确 FieldKey。
        let field_identity = match flattened.len() {
            1 => flattened[0].0.clone(),
            _ => return None,
        };
        if !matches!(
            &flattened[0].1.kind,
            SemanticExpressionKind::Parameter { index: 0, .. }
        ) {
            return None;
        }
        let line = Self::straight_line(&body)
            .or_else(|| Self::structured_line(&candidate, facts))
            .unwrap_or_default();
        for stmt in &line {
            if let Some((key, receiver_node, _)) = Self::written_of(stmt) {
                if matches!(
                    &receiver_node.kind,
                    SemanticExpressionKind::Parameter { .. }
                ) && param_index(&receiver_node) < 0
                    && facts
                        .resolve_field(&key)
                        .is_some_and(|f| f.identity() == field_identity)
                {
                    return Some((key, receiver.clone(), value.clone()));
                }
            }
        }
        None
    }

    /// 这句写的是哪个实例字段、写的什么：字段赋值，或折回去的内联 setter（`x.set_P(v)`）。
    fn written_of(
        statement: &SemanticStatement,
    ) -> Option<(FieldKey, Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let (key, receiver) = Self::written_field(target)?;
                Some((key, receiver, value.clone()))
            }
            SemanticStatementKind::Expression { value } => match &value.kind {
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Setter,
                    inlined_field: Some(field),
                    receiver: Some(instance),
                    arguments,
                    ..
                } if arguments.len() == 1 => Some((
                    field.clone(),
                    instance.clone(),
                    Arc::new(arguments[0].clone()),
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// 写的是哪个实例字段。自动属性的后备字段已写成 getter 形（`x.get_P() = v`）。
    fn written_field(
        target: &Arc<SemanticExpression>,
    ) -> Option<(FieldKey, Arc<SemanticExpression>)> {
        match &target.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                key,
                receiver: Some(receiver),
            } => Some((key.clone(), receiver.clone())),
            SemanticExpressionKind::Call {
                method: Some(m),
                receiver: Some(receiver),
                arguments,
                ..
            } if m.name.starts_with("get_") && arguments.is_empty() => {
                let backing = FieldKey::new(
                    m.declaring_type.clone(),
                    Arc::from(format!("<{}>k__BackingField", &m.name[4..])),
                );
                Some((backing, receiver.clone()))
            }
            _ => None,
        }
    }

    /// 实参转成形参的类型（静态类型已经是它时原样）。
    fn as_parameter(
        argument: &Arc<SemanticExpression>,
        parameter: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        let same = match (&argument.ty, parameter) {
            (
                TypeConstraint::ManagedReference {
                    ty: Some(actual), ..
                },
                TypeConstraint::ManagedReference {
                    ty: Some(declared), ..
                },
            ) => TypeKey::same_definition(actual, declared),
            (
                TypeConstraint::ManagedValue { ty: actual, .. },
                TypeConstraint::ManagedValue { ty: declared, .. },
            ) => TypeKey::same_definition(actual, declared),
            _ => false,
        };
        if same {
            return argument.clone();
        }
        if matches!(
            parameter,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
        ) {
            return unary_new(
                "cast",
                argument,
                parameter.clone(),
                argument.evidence.clone(),
            );
        }
        argument.clone()
    }

    /// 字段链：根是局部 / 形参 / 静态字段，中间没有调用、下标、运算。
    fn is_field_path(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(r)
                    if matches!(
                        r.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) =>
                {
                    true
                }
                Some(inner) if matches!(inner.kind, SemanticExpressionKind::Field { .. }) => {
                    Self::is_field_path(inner)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn is_whole_zero(statement: &StructuredStatement, root: &Arc<SemanticExpression>) -> bool {
        match Self::semantic_of(statement) {
            Some(semantic) => match &semantic.kind {
                SemanticStatementKind::Assign { target, value } => {
                    Self::is_zero(value) && StructuralEquality::equal_expression(target, root)
                }
                _ => false,
            },
            None => false,
        }
    }

    fn is_zero(value: &Arc<SemanticExpression>) -> bool {
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name: intrinsic_name,
                arguments: intrinsic_arguments,
                ..
            } if intrinsic_name.as_ref() == "Default" => true,
            SemanticExpressionKind::NewObject {
                arguments, members, ..
            } => {
                matches!(value.ty, TypeConstraint::ManagedValue { .. })
                    && arguments.is_empty()
                    && members.is_empty()
            }
            SemanticExpressionKind::Constant { value: raw, .. } => {
                SemanticConstants::try_int64_value(raw) == Some(0)
            }
            _ => false,
        }
    }

    fn bind_constructor_with_line(
        body: &SemanticMethod,
        candidate: &OutliningCandidate,
        writes: &HashMap<String, Arc<SemanticExpression>>,
        facts: &dyn ICalleeOutliningFacts,
        zeroed: bool,
        line: Option<&[SemanticStatement]>,
        mut calls: Option<&mut Vec<(i32, Arc<SemanticExpression>)>>,
        keep_base_calls: bool,
    ) -> Option<BoundConstructor> {
        Self::bind_constructor(
            body,
            writes,
            facts,
            zeroed,
            line,
            calls.as_deref_mut(),
            keep_base_calls,
        )
        .or_else(|| {
            let structured = Self::structured_line(candidate, facts)?;
            Self::bind_constructor(
                body,
                writes,
                facts,
                zeroed,
                Some(&structured),
                calls,
                keep_base_calls,
            )
        })
    }

    /// 构造体是直线的 this 字段写：逐句在 `writes` 里找同一字段，形参绑定到写的值。
    fn bind_constructor(
        body: &SemanticMethod,
        writes: &HashMap<String, Arc<SemanticExpression>>,
        facts: &dyn ICalleeOutliningFacts,
        zeroed: bool,
        line: Option<&[SemanticStatement]>,
        calls: Option<&mut Vec<(i32, Arc<SemanticExpression>)>>,
        keep_base_calls: bool,
    ) -> Option<BoundConstructor> {
        let mut flattened: Vec<(String, Arc<SemanticExpression>)> = Vec::new();
        let calls_nonempty;
        {
            let mut calls = calls;
            if !Self::flatten(
                body,
                None,
                &mut flattened,
                facts,
                0,
                line,
                calls.as_deref_mut(),
                keep_base_calls,
            ) {
                return None;
            }
            calls_nonempty = calls.as_deref().is_some_and(|c| !c.is_empty());
        }
        let mut bound: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (field, value) in &flattened {
            match writes.get(field) {
                Some(written) => {
                    if !Self::unify(value, written, &mut bound, facts, 0) {
                        return None;
                    }
                }
                None => {
                    if !(zeroed && Self::is_zero(value)) {
                        return None;
                    }
                }
            }
        }
        let mut positions: HashMap<String, i32> = HashMap::new();
        for (position, (field, _)) in flattened.iter().enumerate() {
            positions.entry(field.clone()).or_insert(position as i32);
        }
        // 一个字段都不写、只有调用（只转调基类构造的派生构造）的模板也算：由调用去对。
        if flattened.is_empty() && !calls_nonempty {
            return None;
        }
        let fields: HashSet<String> = flattened
            .iter()
            .map(|(field, _)| field.clone())
            .filter(|field| writes.contains_key(field))
            .collect();
        Some(BoundConstructor {
            values: bound,
            fields,
            positions,
        })
    }

    fn flatten_substitute(
        value: &Arc<SemanticExpression>,
        substitution: Option<&HashMap<i32, Arc<SemanticExpression>>>,
        temporaries: &HashMap<i32, Arc<SemanticExpression>>,
        written_fields: &HashMap<String, Arc<SemanticExpression>>,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Arc<SemanticExpression> {
        CoreMap::map(value.clone(), &|node: Arc<SemanticExpression>| {
            if let SemanticExpressionKind::Parameter { index, .. } = &node.kind {
                if *index >= 0 {
                    if let Some(argument) = substitution.and_then(|map| map.get(index)) {
                        return argument.clone();
                    }
                }
            }
            if let Some(id) = local_id(&node) {
                if let Some(temporary) = temporaries.get(&id) {
                    return temporary.clone();
                }
            }
            if let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                key,
            } = &node.kind
            {
                if matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                    && param_index(receiver) < 0
                {
                    if let Some(field) = facts.resolve_field(key) {
                        if let Some(field_val) = written_fields.get(&field.identity()) {
                            return field_val.clone();
                        }
                    }
                }
            }
            node
        })
    }

    fn flatten(
        body: &SemanticMethod,
        substitution: Option<&HashMap<i32, Arc<SemanticExpression>>>,
        flattened: &mut Vec<(String, Arc<SemanticExpression>)>,
        facts: &dyn ICalleeOutliningFacts,
        depth: i32,
        line: Option<&[SemanticStatement]>,
        calls: Option<&mut Vec<(i32, Arc<SemanticExpression>)>>,
        keep_base_calls: bool,
    ) -> bool {
        if depth > 4 {
            return false;
        }
        let owned_line;
        let statements: &[SemanticStatement] = match line {
            Some(line) => line,
            None => match Self::straight_line(body) {
                Some(statements) => {
                    owned_line = statements;
                    &owned_line
                }
                None => return false,
            },
        };
        // 体里的临时量（`v = direction.normalized; this.m_Direction = v;`）与同字段前序写代回去比。
        let mut temporaries: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut written_fields: HashMap<String, Arc<SemanticExpression>> = HashMap::new();
        let mut field_positions: HashMap<String, i32> = HashMap::new();
        let mut calls = calls;
        for statement in statements {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    let id = local_id(target).unwrap();
                    temporaries.insert(
                        id,
                        Self::flatten_substitute(
                            value,
                            substitution,
                            &temporaries,
                            &written_fields,
                            facts,
                        ),
                    );
                }
                SemanticStatementKind::Return { value: None } => {}
                SemanticStatementKind::Expression { value: call } if matches!(&call.kind, SemanticExpressionKind::Call { method: Some(m), arguments, receiver: Some(r), .. } if m.name.as_ref() == ".ctor" && arguments.is_empty() && matches!(r.kind, SemanticExpressionKind::Parameter { .. }) && param_index(r) < 0) =>
                    {}
                SemanticStatementKind::Expression { value: call } if matches!(&call.kind, SemanticExpressionKind::Call { method: Some(m), receiver: Some(r), .. } if m.name.as_ref() == ".ctor" && matches!(r.kind, SemanticExpressionKind::Parameter { .. }) && param_index(r) < 0) =>
                {
                    let (base_type, arguments) = match &call.kind {
                        SemanticExpressionKind::Call {
                            method: Some(m),
                            arguments,
                            ..
                        } => (m.declaring_type.clone(), arguments.clone()),
                        _ => unreachable!(),
                    };
                    // 调用方那边基类构造没内联、是一次调用：模板里也按调用记，和调用方的那次按先后对上。
                    if keep_base_calls && calls.is_some() && depth == 0 {
                        let substituted = Self::flatten_substitute(
                            call,
                            substitution,
                            &temporaries,
                            &written_fields,
                            facts,
                        );
                        calls
                            .as_deref_mut()
                            .unwrap()
                            .push((flattened.len() as i32, substituted));
                        continue;
                    }
                    let next_body = facts
                        .constructors(&body.method, &base_type)
                        .into_iter()
                        .filter_map(|candidate| facts.body(&candidate))
                        .find(|candidate| {
                            candidate
                                .parameters
                                .iter()
                                .filter(|p| param_index(p) >= 0)
                                .count()
                                == arguments.len()
                        });
                    let Some(next_body) = next_body else {
                        return false;
                    };
                    let parameters = ordered_parameters(&next_body);
                    let mut inner: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
                    for (position, parameter) in parameters.iter().enumerate() {
                        inner.insert(
                            param_index(parameter),
                            Self::flatten_substitute(
                                &Arc::new(arguments[position].clone()),
                                substitution,
                                &temporaries,
                                &written_fields,
                                facts,
                            ),
                        );
                    }
                    if !Self::flatten(
                        &next_body,
                        Some(&inner),
                        flattened,
                        facts,
                        depth + 1,
                        None,
                        calls.as_deref_mut(),
                        false,
                    ) {
                        return false;
                    }
                }
                // 构造体里对 this 的方法调用（`Configure(systemGameManager)`）：记下它，和它之前已经展开了几个字段写。
                SemanticStatementKind::Expression { value: call }
                    if calls.is_some()
                        && matches!(&call.kind, SemanticExpressionKind::Call { method: Some(m), inlined_accessor, receiver: Some(r), .. } if m.name.as_ref() != ".ctor" && *inlined_accessor != InlinedAccessorKind::Setter && matches!(r.kind, SemanticExpressionKind::Parameter { .. }) && param_index(r) < 0) =>
                {
                    let substituted = Self::flatten_substitute(
                        call,
                        substitution,
                        &temporaries,
                        &written_fields,
                        facts,
                    );
                    calls
                        .as_deref_mut()
                        .unwrap()
                        .push((flattened.len() as i32, substituted));
                }
                _ => {
                    let write = Self::written_of(statement).filter(|(_, receiver, _)| {
                        matches!(receiver.kind, SemanticExpressionKind::Parameter { .. })
                            && param_index(receiver) < 0
                    });
                    let (key, _, value) = match write {
                        Some(write) => write,
                        None => return false,
                    };
                    let identity = match facts.resolve_field(&key) {
                        Some(field) => field.identity(),
                        None => return false,
                    };
                    let substituted = Self::flatten_substitute(
                        &value,
                        substitution,
                        &temporaries,
                        &written_fields,
                        facts,
                    );
                    written_fields.insert(identity.clone(), substituted.clone());
                    if let Some(existing) = field_positions.get(&identity).copied() {
                        flattened[existing as usize] = (identity, substituted);
                    } else {
                        field_positions.insert(identity.clone(), flattened.len() as i32);
                        flattened.push((identity, substituted));
                    }
                }
            }
        }
        true
    }

    fn structured_line(
        candidate: &OutliningCandidate,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Vec<SemanticStatement>> {
        let body = facts.structured_body(candidate)?;
        let StructuredStatement::Block { statements, .. } = body.as_ref() else {
            return None;
        };
        let mut line = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            let StructuredStatement::Semantic { statement, .. } = statement else {
                return None;
            };
            line.push(statement.clone());
        }
        Some(line)
    }

    fn straight_line(body: &SemanticMethod) -> Option<Vec<SemanticStatement>> {
        let mut blocks: HashMap<i32, &SemanticBlock> = HashMap::new();
        for block in &body.blocks {
            blocks.insert(block.id, block);
        }
        let mut visited: HashSet<i32> = HashSet::new();
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut current = body.entry_block_id;
        loop {
            let block = match blocks.get(&current) {
                Some(block) => *block,
                None => break,
            };
            if !visited.insert(current) {
                break;
            }
            let last = block.statements.last();
            let next = match last {
                Some(statement) => match &statement.kind {
                    SemanticStatementKind::Branch {
                        target_block: next, ..
                    } => Some(*next),
                    _ => None,
                },
                None => None,
            };
            match next {
                Some(next) => {
                    statements.extend(
                        block.statements[..block.statements.len() - 1]
                            .iter()
                            .cloned(),
                    );
                    current = next;
                }
                None => {
                    statements.extend(block.statements.iter().cloned());
                    break;
                }
            }
        }
        if visited.len() == blocks.len() {
            Some(statements)
        } else {
            None
        }
    }

    /// 条件是方法返回值的反面（`IsDone => !_load.keepWaiting`，调用方 `while (!x.IsDone)` 按分支极性折成了 `while (x._load.keepWaiting)`）。
    /// 只对布尔的式子试：取反之后对上，这里就是 `!x.M()`。
    fn folded_negation(
        expression: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<SemanticExpression>> {
        if matches!(expression.ty, TypeConstraint::Integer { width: 1, .. })
            && !Self::inaccessible(expression, caller, facts, 0).is_empty()
        {
            if let Some(call) = Self::folded(
                &super::structured_statement_factory::StructuredStatementFactory::negate(
                    expression,
                ),
                caller,
                facts,
            ) {
                return Some(unary_new(
                    "!",
                    &call,
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ));
            }
        }
        None
    }

    fn folded(
        expression: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(same) = Self::same_code_as_public(expression, caller, facts) {
            return Some(same);
        }
        for (member, receiver) in Self::inaccessible(expression, caller, facts, 0) {
            for candidate in facts.returning_methods(caller, &member, receiver.as_deref()) {
                if Self::is_caller(&candidate, caller)
                    || !facts.is_metadata_return_compatible(&candidate, &expression.ty)
                {
                    continue;
                }
                let Some(body) = facts.body(&candidate) else {
                    continue;
                };
                // 取值器把字段转成了基类 / 接口：写回去静态类型就窄了。字段自己的类型调用方就用不了时，源码只能经取值器拿到这个值。
                if let TypeConstraint::ManagedReference {
                    ty: Some(field_type),
                    ..
                } = &expression.ty
                {
                    if let TypeConstraint::ManagedReference {
                        ty: Some(returned), ..
                    } = &body.return_type
                    {
                        if !TypeKey::same_definition(field_type, returned)
                            && facts.is_type_accessible(caller, field_type) != Some(false)
                        {
                            continue;
                        }
                    }
                }
                // 语义层的式子还是寄存器形时比不上，再按结构化之后的比。恒等返回自身的方法模板退化成裸 Parameter，拒绝。
                let mut bound: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
                let mut pattern = Self::template(&body);
                let mut pattern_ok = match &pattern {
                    Some(p) if !matches!(p.kind, SemanticExpressionKind::Parameter { .. }) => {
                        Self::unify(p, expression, &mut bound, facts, 0)
                    }
                    _ => false,
                };
                if !pattern_ok {
                    bound.clear();
                    pattern = Self::structured_template(&candidate, &body, facts);
                    pattern_ok = match &pattern {
                        Some(p) if !matches!(p.kind, SemanticExpressionKind::Parameter { .. }) => {
                            Self::unify(p, expression, &mut bound, facts, 0)
                        }
                        _ => false,
                    };
                    if !pattern_ok {
                        continue;
                    }
                }
                let pattern = pattern.expect("pattern");
                let parameters = ordered_parameters(&body);
                if parameters
                    .iter()
                    .any(|p| !bound.contains_key(&param_index(p)))
                    || (!candidate.is_static && !bound.contains_key(&-1))
                {
                    continue;
                }
                if candidate.has_same_arity_overload {
                    let bound_values: Vec<SemanticExpression> = parameters
                        .iter()
                        .map(|p| (*bound[&param_index(p)]).clone())
                        .collect();
                    if !CalleeOutliningFolding::binds_by_exact_types(&bound_values, &body) {
                        continue;
                    }
                }
                // 静态字段的键上是这次读到的类型；候选的键是共享实例。取值器声明在别的类型上时键就是它自己。
                let method = if candidate.is_static
                    && candidate.member.declaring_type == member.declaring_type
                {
                    match &expression.kind {
                        SemanticExpressionKind::Field {
                            is_static: true,
                            key,
                            ..
                        } => {
                            let mut m = candidate.method.clone();
                            m.declaring_type = key.declaring_type.clone();
                            m
                        }
                        _ => candidate.method.clone(),
                    }
                } else {
                    candidate.method.clone()
                };
                let parameter_types: Arc<[TypeConstraint]> = Arc::from(
                    parameters
                        .iter()
                        .map(|p| p.ty.clone())
                        .collect::<Vec<TypeConstraint>>(),
                );
                let call_arguments: Vec<SemanticExpression> = parameters
                    .iter()
                    .map(|p| (*bound[&param_index(p)]).clone())
                    .collect();
                let is_field_pattern = matches!(pattern.kind, SemanticExpressionKind::Field { .. });
                let (accessor, inlined_field) = if parameters.is_empty() && is_field_pattern {
                    let key = match &pattern.kind {
                        SemanticExpressionKind::Field { key, .. } => Some(key.clone()),
                        _ => None,
                    };
                    (InlinedAccessorKind::Getter, key)
                } else {
                    (InlinedAccessorKind::None, None)
                };
                let call = call_new_accessor(
                    method,
                    if candidate.is_static {
                        None
                    } else {
                        Some(bound[&-1].clone())
                    },
                    call_arguments,
                    Self::result_type(expression, &candidate, &body),
                    expression.evidence.clone(),
                    parameter_types,
                    accessor,
                    inlined_field,
                );
                return Some(call);
            }
        }
        None
    }

    /// 几句连着用了访问不到的成员，一个可访问的方法的体就是这几句，最后返回其中赋出来的局部：返回替掉前面几句和这一句的那一句。
    fn statement_sequence(
        output: &[StructuredStatement],
        statement: &StructuredStatement,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<(usize, StructuredStatement)> {
        let last = Self::semantic_of(statement)?.clone();
        let value = match &last.kind {
            SemanticStatementKind::Expression { value } => value.clone(),
            _ => return None,
        };
        if output.is_empty() {
            return None;
        }
        for (member, receiver) in Self::inaccessible(&value, caller, facts, 0) {
            for candidate in facts.returning_methods(caller, &member, receiver.as_deref()) {
                if Self::is_caller(&candidate, caller) {
                    continue;
                }
                let Some(body) = facts.body(&candidate) else {
                    continue;
                };
                let Some(line) = Self::straight_line(&body) else {
                    continue;
                };
                if line.len() < 3 {
                    continue;
                }
                let returned = match &line[line.len() - 1].kind {
                    SemanticStatementKind::Return { value: Some(v) } => match local_id(v) {
                        Some(id) => id,
                        None => continue,
                    },
                    _ => continue,
                };
                let steps: Vec<SemanticStatement> = line[..line.len() - 1].to_vec();
                if steps.len().saturating_sub(1) > output.len() {
                    continue;
                }
                // 模板里赋值的局部当成额外的形参，和这边的局部绑在一起。
                fn slot(id: i32) -> i32 {
                    -1000 - id
                }
                fn bindable(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
                    CoreMap::map(expression.clone(), &|node: Arc<SemanticExpression>| {
                        if let SemanticExpressionKind::Local {
                            id,
                            preferred_name: name,
                            ..
                        } = &node.kind
                        {
                            return parameter_new(
                                slot(*id),
                                name.clone().unwrap_or_else(|| Arc::from("local")),
                                node.ty.clone(),
                                node.evidence.clone(),
                            );
                        }
                        node
                    })
                }
                let mut site: Vec<StructuredStatement> =
                    output[output.len() - (steps.len() - 1)..].to_vec();
                site.push(statement.clone());
                let mut bound: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
                let mut matched = true;
                for index in 0..steps.len() {
                    let pattern_stmt = &steps[index];
                    let site_stmt = Self::semantic_of(&site[index]);
                    matched = match (&pattern_stmt.kind, site_stmt) {
                        (
                            SemanticStatementKind::Assign {
                                target,
                                value: computed,
                            },
                            Some(site_semantic),
                        ) if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                            let made = local_id(target).unwrap();
                            let site_match = match &site_semantic.kind {
                                SemanticStatementKind::Assign {
                                    target: actual,
                                    value: written,
                                } if matches!(
                                    actual.kind,
                                    SemanticExpressionKind::Local { .. }
                                ) =>
                                {
                                    Some((actual.clone(), written.clone()))
                                }
                                _ => None,
                            };
                            match site_match {
                                Some((actual, written)) => {
                                    Self::unify(&bindable(computed), &written, &mut bound, facts, 0)
                                        && !bound.contains_key(&slot(made))
                                        && {
                                            bound.insert(slot(made), actual);
                                            true
                                        }
                                }
                                None => false,
                            }
                        }
                        (
                            SemanticStatementKind::Expression { value: pattern },
                            Some(site_semantic),
                        ) => match &site_semantic.kind {
                            SemanticStatementKind::Expression { value: written } => {
                                Self::unify(&bindable(pattern), written, &mut bound, facts, 0)
                            }
                            _ => false,
                        },
                        _ => false,
                    };
                    if !matched {
                        break;
                    }
                }
                let parameters = ordered_parameters(&body);
                let result = match bound.get(&slot(returned)) {
                    Some(result) => result.clone(),
                    None => continue,
                };
                if !matched
                    || parameters
                        .iter()
                        .any(|p| !bound.contains_key(&param_index(p)))
                    || (!candidate.is_static && !bound.contains_key(&-1))
                {
                    continue;
                }
                let parameter_types: Arc<[TypeConstraint]> = Arc::from(
                    parameters
                        .iter()
                        .map(|p| p.ty.clone())
                        .collect::<Vec<TypeConstraint>>(),
                );
                let call_arguments: Vec<SemanticExpression> = parameters
                    .iter()
                    .map(|p| (*bound[&param_index(p)]).clone())
                    .collect();
                let call = call_new(
                    candidate.method.clone(),
                    if candidate.is_static {
                        None
                    } else {
                        Some(bound[&-1].clone())
                    },
                    call_arguments,
                    Self::result_type(&result, &candidate, &body),
                    value.evidence.clone(),
                    parameter_types,
                );
                let sequence = StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: result,
                            value: call,
                        },
                        evidence: value.evidence.clone(),
                    },
                    evidence: statement.evidence().clone(),
                };
                return Some((steps.len() - 1, sequence));
            }
        }
        None
    }

    /// 值类型按值传进去时逐寄存器搬运，初始化器里每一格都读同一颗值。字段都可访问、名字也对得上的是真正逐字段写的，不动。
    fn copied_initializer(
        created: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<SemanticExpression>> {
        let (object_type, arguments, members) = match &created.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } => (object_type.clone(), arguments.clone(), members.clone()),
            _ => return None,
        };
        let mut source: Option<Arc<SemanticExpression>> = None;
        let mut required = false;
        for index in 0..members.len().min(arguments.len()) {
            let value = &arguments[index];
            // 没绑上的寄存器：被调方不读那一格。
            if Self::is_zero(&Arc::new(value.clone()))
                || matches!(value.kind, SemanticExpressionKind::Unknown { .. })
            {
                continue;
            }
            let (key, receiver): (Option<FieldKey>, Option<Arc<SemanticExpression>>) =
                match &value.kind {
                    SemanticExpressionKind::Field {
                        is_static: false,
                        key,
                        receiver: Some(owner),
                    } => (Some(key.clone()), Some(owner.clone())),
                    SemanticExpressionKind::Call {
                        inlined_accessor: InlinedAccessorKind::Getter,
                        inlined_field: Some(field),
                        receiver: Some(owner),
                        ..
                    } => (Some(field.clone()), Some(owner.clone())),
                    _ => (None, None),
                };
            let receiver = match receiver {
                Some(receiver) => receiver,
                None => return None,
            };
            let key = key.expect("key");
            if !TypeKey::same_definition(&key.declaring_type, &object_type)
                || source
                    .as_ref()
                    .is_some_and(|s| !StructuralEquality::equal_expression(s, &receiver))
            {
                return None;
            }
            let member_inaccessible = facts
                .resolve_field(&members[index])
                .is_some_and(|member| facts.is_accessible(caller, &member) == Some(false));
            required |= key.name != members[index].name || member_inaccessible;
            source = Some(receiver);
        }
        if required { source } else { None }
    }

    /// 只定义一次、定义是对稳定值的纯取值的局部 → 它的定义。被 lambda 捕获、按引用交出的不算。
    fn stable_copies(body: &StructuredStatement) -> HashMap<i32, Arc<SemanticExpression>> {
        fn stable_value(
            expression: &Arc<SemanticExpression>,
            assigns: &HashMap<i32, Arc<SemanticExpression>>,
            captured: &HashSet<i32>,
            written_parameters: &HashSet<i32>,
            depth: i32,
        ) -> bool {
            if depth >= 8 {
                return false;
            }
            match &expression.kind {
                SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => {
                    matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                        && !written_parameters.contains(index)
                }
                SemanticExpressionKind::Local { id, .. } => {
                    !captured.contains(id)
                        && assigns.get(id).is_some_and(|definition| {
                            stable_value(
                                definition,
                                assigns,
                                captured,
                                written_parameters,
                                depth + 1,
                            )
                        })
                }
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                    stable_value(receiver, assigns, captured, written_parameters, depth + 1)
                }
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    arguments,
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && arguments.is_empty()
                    && InlinedAccessorPurity::is_pure_load(expression) =>
                {
                    stable_value(receiver, assigns, captured, written_parameters, depth + 1)
                }
                _ => false,
            }
        }
        let semantics = StructuredExpressionWalk::semantics(body);
        let mut groups: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        let mut written_parameters: HashSet<i32> = HashSet::new();
        for statement in &semantics {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let Some(id) = local_id(target) {
                    groups.entry(id).or_default().push(value.clone());
                }
                if let SemanticExpressionKind::Parameter { index, .. } = &target.kind {
                    written_parameters.insert(*index);
                }
            }
        }
        let assigns: HashMap<i32, Arc<SemanticExpression>> = groups
            .into_iter()
            .filter(|(_, values)| values.len() == 1)
            .map(|(id, mut values)| (id, values.pop().unwrap()))
            .collect();
        let mut captured: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Lambda {
                body: lambda_body, ..
            } = &node.kind
            {
                walk_lambda_captures(lambda_body, &mut captured);
            }
        }
        let mut result: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (id, value) in &assigns {
            if !captured.contains(id)
                && ScalarizedValueMerge::writes(body, *id) == 1
                && !matches!(value.kind, SemanticExpressionKind::Local { .. })
                && stable_value(value, &assigns, &captured, &written_parameters, 0)
            {
                result.insert(*id, value.clone());
            }
        }
        result
    }

    /// 候选就是调用方自己：一个方法的体不会是它自己的内联副本。比回去就成了无限递归。
    fn is_caller(candidate: &OutliningCandidate, caller: &MethodKey) -> bool {
        candidate.method.token.is_some()
            && candidate.method.token == caller.token
            && TypeKey::same_definition(&candidate.method.declaring_type, &caller.declaring_type)
    }

    fn value_held(receiver: &SemanticExpression) -> Option<TypeKey> {
        if let TypeConstraint::ManagedValue { ty: held, .. } = &receiver.ty {
            return Some(held.clone());
        }
        if matches!(receiver.kind, SemanticExpressionKind::Parameter { .. }) {
            match &receiver.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(referenced),
                    ..
                } => return Some(referenced.clone()),
                TypeConstraint::ManagedByRef {
                    ty: Some(pointee), ..
                } => return Some(pointee.clone()),
                _ => {}
            }
        }
        None
    }

    fn unwidened(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = value.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "truncate" | "cast" | "int_convert" | "sign_extend" | "zero_extend"
                    ) =>
                {
                    current = operand.clone();
                }
                _ => break,
            }
        }
        current
    }

    /// 按位置的构造实参正好是同一颗值按布局顺序的全部字段，其中有调用方访问不到的。
    fn positional_copy(
        created: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        lookup: &dyn IInstanceFieldLookup,
        canonical: &dyn Fn(&Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let (object_type, arguments) = match &created.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } => (object_type.clone(), arguments.clone()),
            _ => return None,
        };
        if arguments.is_empty() {
            return None;
        }
        let mut ordered = lookup
            .value_type_instance_fields(&object_type, Some(&caller.declaring_type))
            .map(|arc| arc.iter().cloned().collect::<Vec<ValueTypeField>>())
            .unwrap_or_default();
        if ordered.is_empty() || ordered.len() != arguments.len() {
            return None;
        }
        ordered.sort_by_key(|f| f.offset);
        let mut source: Option<Arc<SemanticExpression>> = None;
        let mut hidden = false;
        for (index, field) in ordered.iter().enumerate() {
            let unwrapped = Self::unwidened(&Arc::new(arguments[index].clone()));
            let (key, receiver): (Option<FieldKey>, Option<Arc<SemanticExpression>>) =
                match &unwrapped.kind {
                    SemanticExpressionKind::Field {
                        is_static: false,
                        key,
                        receiver: Some(owner),
                    } => (Some(key.clone()), Some(owner.clone())),
                    SemanticExpressionKind::Call {
                        inlined_accessor: InlinedAccessorKind::Getter,
                        inlined_field: Some(field_key),
                        receiver: Some(owner),
                        ..
                    } => (Some(field_key.clone()), Some(owner.clone())),
                    _ => (None, None),
                };
            let (key, receiver) = match (key, receiver) {
                (Some(key), Some(receiver)) => (key, receiver),
                _ => return None,
            };
            let held = match Self::value_held(&receiver) {
                Some(held) => held,
                None => return None,
            };
            if !FieldKey::same_definition(&key, &field.key)
                || !TypeKey::same_definition(&held, &object_type)
                || source.as_ref().is_some_and(|s| {
                    !StructuralEquality::equal_expression(&canonical(s), &canonical(&receiver))
                })
            {
                return None;
            }
            hidden |= facts
                .resolve_field(&key)
                .is_some_and(|member| facts.is_accessible(caller, &member) == Some(false));
            source = Some(receiver);
        }
        // 或者构造的形参就按字段命名、按布局排：那是逐字段赋值的构造，抄的还是那颗值。
        let named = facts
            .declared_constructor_parameters(caller, &object_type)
            .iter()
            .any(|names| {
                names.len() == ordered.len()
                    && names.iter().map(|n| plain_name(n)).collect::<Vec<String>>()
                        == ordered
                            .iter()
                            .map(|f| plain_name(&f.key.name))
                            .collect::<Vec<String>>()
            });
        if hidden || named { source } else { None }
    }

    fn identity_map(is_static: bool, count: usize) -> HashMap<i32, i32> {
        let first: i32 = if is_static { 0 } else { -1 };
        let mut map: HashMap<i32, i32> = HashMap::new();
        for i in 0..count {
            map.insert(first + i as i32, i as i32);
        }
        map
    }

    fn is_identity_permutation(map: &HashMap<i32, i32>, is_static: bool) -> bool {
        let first: i32 = if is_static { 0 } else { -1 };
        for i in 0..map.len() {
            if map.get(&(first + i as i32)).copied() != Some(i as i32) {
                return false;
            }
        }
        true
    }

    fn permuted(
        values: &[Arc<SemanticExpression>],
        map: &HashMap<i32, i32>,
        is_static: bool,
    ) -> Vec<Arc<SemanticExpression>> {
        let first: i32 = if is_static { 0 } else { -1 };
        values
            .iter()
            .enumerate()
            .map(|(i, _)| values[map[&(first + i as i32)] as usize].clone())
            .collect()
    }

    fn same_value_types(
        body: &SemanticMethod,
        candidate: &OutliningCandidate,
        values: &[Arc<SemanticExpression>],
        canonical: &dyn Fn(&Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> bool {
        let parameters = ordered_parameters(body);
        let offset = if candidate.is_static { 0 } else { 1 };
        parameters.len() + offset == values.len()
            && parameters.iter().enumerate().all(|(index, parameter)| {
                type_render_name(&parameter.ty)
                    == Self::effective_argument_type_name(&values[index + offset], canonical)
            })
    }

    fn compatible_wrapper_types(
        body: &SemanticMethod,
        candidate: &OutliningCandidate,
        values: &[Arc<SemanticExpression>],
        canonical: &dyn Fn(&Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> bool {
        let parameters = ordered_parameters(body);
        let offset = if candidate.is_static { 0 } else { 1 };
        if parameters.len() + offset != values.len() {
            return false;
        }
        const NUMERIC: [&str; 13] = [
            "bool", "float", "double", "sbyte", "byte", "short", "ushort", "int", "uint", "long",
            "ulong", "char", "decimal",
        ];
        for (index, parameter) in parameters.iter().enumerate() {
            let declared_name = type_render_name(&parameter.ty);
            let actual_name =
                Self::effective_argument_type_name(&values[index + offset], canonical);
            if declared_name == actual_name || actual_name == "object" || actual_name == "nint" {
                continue;
            }
            if declared_name == "string" && NUMERIC.contains(&actual_name.as_str()) {
                return false;
            }
            if NUMERIC.contains(&declared_name.as_str()) && actual_name == "string" {
                return false;
            }
            if declared_name == "bool"
                && matches!(actual_name.as_str(), "float" | "double" | "decimal")
            {
                return false;
            }
            if declared_name == "float" && actual_name == "double" {
                return false;
            }
            if matches!(declared_name.as_str(), "float" | "double") && actual_name == "bool" {
                return false;
            }
        }
        true
    }

    fn effective_argument_type_name(
        value: &Arc<SemanticExpression>,
        canonical: &dyn Fn(&Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> String {
        let resolved = canonical(value);
        if let SemanticExpressionKind::Constant { value: raw, .. } = &resolved.kind {
            return match raw {
                ConstValue::Str(_) => "string".to_string(),
                ConstValue::Bool(_) => "bool".to_string(),
                ConstValue::F32(_) => "float".to_string(),
                ConstValue::F64(_) => "double".to_string(),
                ConstValue::Char(_) => "char".to_string(),
                _ => type_render_name(&resolved.ty),
            };
        }
        let resolved_name = type_render_name(&resolved.ty);
        if resolved_name != "object" {
            resolved_name
        } else {
            type_render_name(&value.ty)
        }
    }

    fn written_call(
        candidate: &OutliningCandidate,
        body: &SemanticMethod,
        map: &HashMap<i32, i32>,
        values: &[Arc<SemanticExpression>],
        site: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let reordered = Self::permuted(values, map, candidate.is_static);
        let (receiver, arguments) = if candidate.is_static {
            (None, reordered.iter().map(|v| (**v).clone()).collect())
        } else {
            (
                Some(reordered[0].clone()),
                reordered[1..].iter().map(|v| (**v).clone()).collect(),
            )
        };
        let parameter_types: Arc<[TypeConstraint]> = Arc::from(
            ordered_parameters(body)
                .iter()
                .map(|p| p.ty.clone())
                .collect::<Vec<TypeConstraint>>(),
        );
        call_new(
            candidate.method.clone(),
            receiver,
            arguments,
            site.ty.clone(),
            site.evidence.clone(),
            parameter_types,
        )
    }

    /// 调了别的程序集里访问不到的方法，有一个可访问的方法的体恰是一句转调它，实参按位置传过去。
    fn public_wrapper(
        site: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        canonical: &dyn Fn(&Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let invoked = match &site.kind {
            SemanticExpressionKind::Call {
                method: Some(m), ..
            } => m.clone(),
            _ => return None,
        };
        let trigger = facts.resolve_method(&invoked)?;
        if facts.is_accessible(caller, &trigger) != Some(false) {
            return None;
        }
        fn values_of(site: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
            match &site.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } => {
                    let mut values: Vec<Arc<SemanticExpression>> = Vec::new();
                    if let Some(receiver) = receiver {
                        values.push(receiver.clone());
                    }
                    for argument in arguments.iter() {
                        values.push(Arc::new(argument.clone()));
                    }
                    values
                }
                _ => Vec::new(),
            }
        }
        let values = values_of(site);
        let candidates = facts.public_wrappers(caller, &trigger);
        struct Forwarding {
            candidate: OutliningCandidate,
            body: SemanticMethod,
            map: HashMap<i32, i32>,
        }
        let mut forwarding: Vec<Forwarding> = Vec::new();
        for candidate in &candidates {
            let Some(body) = facts.body(candidate) else {
                continue;
            };
            let Some(line) = Self::straight_line(&body) else {
                continue;
            };
            let Some(map) = Self::forwarding_permutation(&line, candidate, &invoked, values.len())
            else {
                continue;
            };
            if !(Self::is_identity_permutation(&map, candidate.is_static)
                || values.iter().all(|v| Self::without_effect(v)))
            {
                continue;
            }
            forwarding.push(Forwarding {
                candidate: candidate.clone(),
                body,
                map,
            });
        }
        // 先找与调用点实参类型精确一致的公开包装；若无精确匹配，仅在类型大类不冲突时才允许退回。
        if !forwarding.is_empty() {
            if let Some(chosen) = forwarding.iter().find(|item| {
                Self::same_value_types(
                    &item.body,
                    &item.candidate,
                    &Self::permuted(&values, &item.map, item.candidate.is_static),
                    canonical,
                )
            }) {
                return Some(Self::written_call(
                    &chosen.candidate,
                    &chosen.body,
                    &chosen.map,
                    &values,
                    site,
                ));
            }
            if let Some(fallback) = forwarding.iter().find(|item| {
                Self::compatible_wrapper_types(
                    &item.body,
                    &item.candidate,
                    &Self::permuted(&values, &item.map, item.candidate.is_static),
                    canonical,
                )
            }) {
                return Some(Self::written_call(
                    &fallback.candidate,
                    &fallback.body,
                    &fallback.map,
                    &values,
                    site,
                ));
            }
            return None;
        }
        let plain: Option<String> = if trigger.name.starts_with("Internal_") {
            Some(trigger.name["Internal_".len()..].to_string())
        } else {
            None
        };
        for candidate in &candidates {
            if plain.as_deref() == Some(candidate.method.name.as_ref())
                && candidate.member.declaring_type == trigger.declaring_type
            {
                if let Some(body) = facts.body(candidate) {
                    let map = Self::identity_map(candidate.is_static, values.len());
                    return Some(Self::written_call(candidate, &body, &map, &values, site));
                }
            }
        }
        None
    }

    /// 体恰是一句转调 `invoked`（允许前面夹带把形参/装箱结果暂存到单次局部的赋值语句），形参按双射（允许重排）传过去。
    fn forwarding_permutation(
        line: &[SemanticStatement],
        candidate: &OutliningCandidate,
        invoked: &MethodKey,
        count: usize,
    ) -> Option<HashMap<i32, i32>> {
        let statements: Vec<&SemanticStatement> = line
            .iter()
            .filter(|statement| {
                !matches!(
                    statement.kind,
                    SemanticStatementKind::Return { value: None }
                )
            })
            .collect();
        if statements.is_empty() {
            return None;
        }
        let mut local_forwarding: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for index in 0..statements.len().saturating_sub(1) {
            match &statements[index].kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    let id = local_id(target).unwrap();
                    if local_forwarding.contains_key(&id) {
                        return None;
                    }
                    local_forwarding.insert(id, value.clone());
                }
                _ => return None,
            }
        }
        let target: Arc<SemanticExpression> = match &statements[statements.len() - 1].kind {
            SemanticStatementKind::Expression { value } => value.clone(),
            SemanticStatementKind::Return { value: Some(value) } => value.clone(),
            _ => return None,
        };
        let forwarded = match &target.kind {
            SemanticExpressionKind::Call {
                method: Some(m), ..
            } => m.clone(),
            _ => return None,
        };
        if forwarded.name != invoked.name
            || forwarded.token != invoked.token
            || forwarded.arguments() != invoked.arguments()
        {
            return None;
        }
        let passed: Vec<Arc<SemanticExpression>> = match &target.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut passed: Vec<Arc<SemanticExpression>> = Vec::new();
                if let Some(receiver) = receiver {
                    passed.push(receiver.clone());
                }
                for argument in arguments.iter() {
                    passed.push(Arc::new(argument.clone()));
                }
                passed
            }
            _ => return None,
        };
        if passed.len() != count {
            return None;
        }
        let first: i32 = if candidate.is_static { 0 } else { -1 };
        let mut map: HashMap<i32, i32> = HashMap::new();
        for (index, passed_arg) in passed.iter().enumerate() {
            let mut arg = passed_arg.clone();
            let mut depth = 0;
            while depth < 6 {
                match local_id(&arg).and_then(|id| local_forwarding.get(&id).cloned()) {
                    Some(bound) => {
                        arg = bound;
                        depth += 1;
                    }
                    None => break,
                }
            }
            let unwrapped = Self::unwrap_wrapper_parameter(&arg);
            let position = match &unwrapped.kind {
                SemanticExpressionKind::Parameter { index, .. } => *index,
                _ => return None,
            };
            if position < first || position >= first + count as i32 || map.contains_key(&position) {
                return None;
            }
            map.insert(position, index as i32);
        }
        if map.len() == count { Some(map) } else { None }
    }

    fn unwrap_wrapper_parameter(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "deref" | "ref" | "out" | "&" | "cast" | "copy"
                    ) =>
                {
                    current = operand.clone();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: intrinsic_name,
                    arguments: intrinsic_arguments,
                    ..
                } if intrinsic_name.as_ref() == "abi.return_cast"
                    && intrinsic_arguments.len() == 1 =>
                {
                    current = Arc::new(intrinsic_arguments[0].clone());
                }
                SemanticExpressionKind::NewObject {
                    members,
                    collection_items,
                    arguments,
                    ..
                } if members.is_empty() && collection_items.is_empty() && !arguments.is_empty() => {
                    match Self::try_unwrap_identity_parameter_reconstruction(&current) {
                        Some(reconstructed) => current = reconstructed,
                        None => return current,
                    }
                }
                _ => return current,
            }
        }
    }

    fn try_unwrap_identity_parameter_reconstruction(
        created: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let (object_type, arguments) = match &created.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } => (object_type.clone(), arguments.clone()),
            _ => return None,
        };
        let mut common: Option<Arc<SemanticExpression>> = None;
        let mut seen_fields: HashSet<String> = HashSet::new();
        for arg in arguments.iter() {
            let (field_key, param_node) = match &arg.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    key,
                    receiver: Some(receiver),
                } if matches!(receiver.kind, SemanticExpressionKind::Parameter { .. }) => {
                    (key.clone(), receiver.clone())
                }
                _ => return None,
            };
            if !TypeKey::same_definition(&field_key.declaring_type, &object_type) {
                return None;
            }
            if !seen_fields.insert(field_key.name.to_string()) {
                return None;
            }
            if common.is_none() {
                let matches_value_type = match &param_node.ty {
                    TypeConstraint::ManagedValue { ty: vt, .. } => {
                        TypeKey::same_definition(vt, &object_type)
                    }
                    TypeConstraint::ManagedByRef { ty: Some(vt), .. } => {
                        TypeKey::same_definition(vt, &object_type)
                    }
                    _ => false,
                };
                if !matches_value_type {
                    return None;
                }
                common = Some(param_node);
            } else if param_index(common.as_ref().unwrap()) != param_index(&param_node) {
                return None;
            }
        }
        common
    }

    fn rewrite_transforming_public_wrappers(
        statements: &[StructuredStatement],
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        whole: &StructuredStatement,
        changed: &mut bool,
    ) -> Option<Vec<StructuredStatement>> {
        let mut mutable: Option<Vec<StructuredStatement>> = None;
        for index in 0..statements.len() {
            let current = match &mutable {
                Some(m) => m[index].clone(),
                None => statements[index].clone(),
            };
            let (semantic_stmt, site) = match Self::semantic_of(&current) {
                Some(semantic) => match &semantic.kind {
                    SemanticStatementKind::Expression { value }
                        if matches!(
                            value.kind,
                            SemanticExpressionKind::Call {
                                method: Some(_),
                                ..
                            }
                        ) =>
                    {
                        (semantic.clone(), value.clone())
                    }
                    _ => continue,
                },
                None => continue,
            };
            let invoked = match &site.kind {
                SemanticExpressionKind::Call {
                    method: Some(m), ..
                } => m.clone(),
                _ => continue,
            };
            let trigger = match facts.resolve_method(&invoked) {
                Some(trigger) => trigger,
                None => continue,
            };
            if facts.is_accessible(caller, &trigger) != Some(false) {
                continue;
            }
            let values = Self::values_of_call(&site);
            for candidate in facts.public_wrappers(caller, &trigger) {
                let Some(body) = facts.body(&candidate) else {
                    continue;
                };
                let matched = Self::straight_line(&body)
                    .and_then(|line| {
                        Self::match_transforming_wrapper(
                            &line,
                            &body,
                            &candidate,
                            &invoked,
                            values.len(),
                        )
                    })
                    .or_else(|| {
                        Self::structured_line(&candidate, facts).and_then(|line| {
                            Self::match_transforming_wrapper(
                                &line,
                                &body,
                                &candidate,
                                &invoked,
                                values.len(),
                            )
                        })
                    });
                let Some((map, transforms)) = matched else {
                    continue;
                };
                if !Self::is_identity_permutation(&map, candidate.is_static)
                    && !values.iter().all(|v| Self::without_effect(v))
                {
                    continue;
                }
                if transforms.is_empty() {
                    let call = Self::written_call(&candidate, &body, &map, &values, &site);
                    let slot = mutable.get_or_insert_with(|| statements.to_vec());
                    slot[index] = StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Expression { value: call },
                            evidence: site.evidence.clone(),
                        },
                        evidence: current.evidence().clone(),
                    };
                    *changed = true;
                    break;
                }
                // 为每个被后变换的 out 形参绑定调用方局部，并核验后续读点均可等价吸收/反演。
                let total_local_reads = Self::local_read_counts(whole);
                let mut bound_transforms: Vec<(i32, String, f64)> = Vec::new();
                let mut valid = true;
                let mut used_locals: HashSet<i32> = HashSet::new();
                for (param_index, op, factor) in &transforms {
                    let caller_arg_index = match map.get(param_index) {
                        Some(at) => *at as usize,
                        None => {
                            valid = false;
                            break;
                        }
                    };
                    let out_local = Self::unwrap_wrapper_parameter(&values[caller_arg_index]);
                    let out_id = match local_id(&out_local) {
                        Some(id) if used_locals.insert(id) => id,
                        _ => {
                            valid = false;
                            break;
                        }
                    };
                    // 同一调用的其余实参不得引用该 out 局部。
                    for (other, other_value) in values.iter().enumerate() {
                        if other != caller_arg_index
                            && CoreWalk::all(Some(other_value))
                                .iter()
                                .any(|node| local_id(node) == Some(out_id))
                        {
                            valid = false;
                            break;
                        }
                    }
                    if !valid {
                        break;
                    }
                    bound_transforms.push((out_id, op.clone(), *factor));
                }
                if !valid {
                    continue;
                }
                // 在当前块 index 之后的语句中吸收匹配的 `L op factor`（要求覆盖该局部在方法中的全部后继读，或在块尾前完全被覆写）。
                let mut working: Vec<StructuredStatement> =
                    mutable.clone().unwrap_or_else(|| statements.to_vec());
                let mut updated_span: HashMap<usize, StructuredStatement> = HashMap::new();
                let mut all_reads_accounted = true;
                for (local_id_value, op, factor) in &bound_transforms {
                    let call_self_refs =
                        Self::count_local_reads_in_statement(&working[index], *local_id_value);
                    let expected_remaining =
                        total_local_reads.get(local_id_value).copied().unwrap_or(0)
                            - call_self_refs;
                    let mut seen_reads: i32 = 0;
                    let mut overwritten = false;
                    for later in index + 1..working.len() {
                        let stmt = updated_span
                            .get(&later)
                            .cloned()
                            .unwrap_or_else(|| working[later].clone());
                        if matches!(
                            stmt,
                            StructuredStatement::Label { .. } | StructuredStatement::Goto { .. }
                        ) {
                            break;
                        }
                        let stmt_reads =
                            Self::count_local_reads_in_statement(&stmt, *local_id_value);
                        if stmt_reads > 0 {
                            let mut absorbed: i32 = 0;
                            let rewritten_stmt = Self::absorb_out_transform(
                                &stmt,
                                *local_id_value,
                                op,
                                *factor,
                                &mut absorbed,
                            );
                            if absorbed != stmt_reads {
                                all_reads_accounted = false;
                                break;
                            }
                            seen_reads += stmt_reads;
                            updated_span.insert(later, rewritten_stmt);
                        }
                        let writes_local =
                            Self::semantic_of(&stmt).is_some_and(|semantic| match &semantic.kind {
                                SemanticStatementKind::Assign { target, .. } => {
                                    local_id(target) == Some(*local_id_value)
                                }
                                _ => false,
                            });
                        if writes_local {
                            overwritten = true;
                            break;
                        }
                    }
                    if !all_reads_accounted || (!overwritten && seen_reads != expected_remaining) {
                        all_reads_accounted = false;
                        break;
                    }
                }
                if !all_reads_accounted {
                    continue;
                }
                let wrapped_call = Self::written_call(&candidate, &body, &map, &values, &site);
                working[index] = StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: wrapped_call,
                        },
                        evidence: site.evidence.clone(),
                    },
                    evidence: semantic_stmt.evidence.clone(),
                };
                for (later, rewritten_stmt) in updated_span {
                    working[later] = rewritten_stmt;
                }
                mutable = Some(working);
                *changed = true;
                break;
            }
        }
        mutable
    }

    fn values_of_call(site: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
        match &site.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut values: Vec<Arc<SemanticExpression>> = Vec::new();
                if let Some(receiver) = receiver {
                    values.push(receiver.clone());
                }
                for argument in arguments.iter() {
                    values.push(Arc::new(argument.clone()));
                }
                values
            }
            _ => Vec::new(),
        }
    }

    fn match_transforming_wrapper(
        line: &[SemanticStatement],
        body: &SemanticMethod,
        candidate: &OutliningCandidate,
        invoked: &MethodKey,
        count: usize,
    ) -> Option<(HashMap<i32, i32>, Vec<(i32, String, f64)>)> {
        let non_empty: Vec<SemanticStatement> = line
            .iter()
            .filter(|statement| {
                !matches!(
                    statement.kind,
                    SemanticStatementKind::Return { value: None }
                )
            })
            .cloned()
            .collect();
        if non_empty.is_empty() {
            return None;
        }
        // 先对单赋值临时局部做简单代换（如 `t = angle * 57.29578f; angle = t;`）。
        let mut temp_defs: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut simplified: Vec<SemanticStatement> = Vec::new();
        for stmt in &non_empty {
            let mapped = if temp_defs.is_empty() {
                stmt.clone()
            } else {
                CoreMap::map_reads_without_written(stmt, &|node: Arc<SemanticExpression>| {
                    if let Some(id) = local_id(&node) {
                        if let Some(def) = temp_defs.get(&id) {
                            return def.clone();
                        }
                    }
                    node
                })
            };
            let temp_assign = match &mapped.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    Some((local_id(target).unwrap(), value.clone()))
                }
                _ => None,
            };
            if let Some((tmp_id, val)) = temp_assign {
                if !temp_defs.contains_key(&tmp_id) {
                    temp_defs.insert(tmp_id, val);
                    continue;
                }
            }
            simplified.push(mapped);
        }
        if simplified.is_empty() {
            return None;
        }
        let target = match &simplified[0].kind {
            SemanticStatementKind::Expression { value } => value.clone(),
            _ => return None,
        };
        let forwarded = match &target.kind {
            SemanticExpressionKind::Call {
                method: Some(m), ..
            } => m.clone(),
            _ => return None,
        };
        if forwarded.name != invoked.name
            || forwarded.token != invoked.token
            || forwarded.arguments() != invoked.arguments()
        {
            return None;
        }
        let passed = Self::values_of_call(&target);
        if passed.len() != count {
            return None;
        }
        let first: i32 = if candidate.is_static { 0 } else { -1 };
        let mut map: HashMap<i32, i32> = HashMap::new();
        for (index, passed_arg) in passed.iter().enumerate() {
            let unwrapped = Self::unwrap_wrapper_parameter(passed_arg);
            let position = match &unwrapped.kind {
                SemanticExpressionKind::Parameter { index, .. } => *index,
                _ => return None,
            };
            if position < first || position >= first + count as i32 || map.contains_key(&position) {
                return None;
            }
            map.insert(position, index as i32);
        }
        if map.len() != count {
            return None;
        }
        let by_ref_params: HashSet<i32> = body
            .parameters
            .iter()
            .filter(|p| param_index(p) >= 0 && matches!(p.ty, TypeConstraint::ManagedByRef { .. }))
            .map(param_index)
            .collect();
        let mut transforms: Vec<(i32, String, f64)> = Vec::new();
        let mut seen_params: HashSet<i32> = HashSet::new();
        for stmt in simplified.iter().skip(1) {
            let (target_expr, value) = match &stmt.kind {
                SemanticStatementKind::Assign { target, value } => (target.clone(), value.clone()),
                _ => return None,
            };
            let unwrapped_target = Self::unwrap_wrapper_parameter(&target_expr);
            let p_idx = match &unwrapped_target.kind {
                SemanticExpressionKind::Parameter { index, .. } => *index,
                _ => return None,
            };
            if !by_ref_params.contains(&p_idx) || !seen_params.insert(p_idx) {
                return None;
            }
            let (op, factor) = Self::try_match_scale_transform(&value, p_idx)?;
            transforms.push((p_idx, op, factor));
        }
        Some((map, transforms))
    }

    fn try_match_scale_transform(
        value: &Arc<SemanticExpression>,
        target_index: i32,
    ) -> Option<(String, f64)> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        {
            if matches!(operator.as_ref(), "*" | "*f" | "/" | "/f") {
                let unwrapped_left = Self::unwrap_wrapper_parameter(left);
                if param_index(&unwrapped_left) == target_index
                    && matches!(
                        unwrapped_left.kind,
                        SemanticExpressionKind::Parameter { .. }
                    )
                {
                    if let Some(factor) = Self::try_finite_nonzero_double(right) {
                        let op = if matches!(operator.as_ref(), "*" | "*f") {
                            "*"
                        } else {
                            "/"
                        };
                        return Some((op.to_string(), factor));
                    }
                }
                if matches!(operator.as_ref(), "*" | "*f") {
                    let unwrapped_right = Self::unwrap_wrapper_parameter(right);
                    if param_index(&unwrapped_right) == target_index
                        && matches!(
                            unwrapped_right.kind,
                            SemanticExpressionKind::Parameter { .. }
                        )
                    {
                        if let Some(factor) = Self::try_finite_nonzero_double(left) {
                            return Some(("*".to_string(), factor));
                        }
                    }
                }
            }
        }
        None
    }

    fn try_finite_nonzero_double(expression: &Arc<SemanticExpression>) -> Option<f64> {
        if let SemanticExpressionKind::Constant { value, .. } = &expression.kind {
            return match value {
                ConstValue::F32(f) if f.is_finite() && *f != 0.0 => Some(*f as f64),
                ConstValue::F64(d) if d.is_finite() && *d != 0.0 => Some(*d),
                _ => None,
            };
        }
        None
    }

    fn count_local_reads_in_statement(statement: &StructuredStatement, target_local: i32) -> i32 {
        let mut count: i32 = 0;
        for node in StructuredExpressionWalk::all(statement) {
            if local_id(&node) == Some(target_local) {
                count += 1;
            }
        }
        for sem in StructuredExpressionWalk::semantics(statement) {
            if let SemanticStatementKind::Assign { target, .. } = &sem.kind {
                if local_id(target) == Some(target_local) {
                    count -= 1;
                }
            }
        }
        count
    }

    fn absorb_out_transform(
        statement: &StructuredStatement,
        local_id: i32,
        op: &str,
        factor: f64,
        absorbed: &mut i32,
    ) -> StructuredStatement {
        fn local_id_of_expr(expression: &SemanticExpression) -> Option<i32> {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            }
        }
        let count = Cell::new(0i32);
        let rewrite = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &node.kind
            {
                let normalized: Option<&str> = match operator.as_ref() {
                    "*" | "*f" => Some("*"),
                    "/" | "/f" => Some("/"),
                    _ => None,
                };
                if normalized == Some(op) {
                    if local_id_of_expr(left) == Some(local_id) {
                        if let Some(r_val) = Self::try_finite_nonzero_double(right) {
                            if Self::close_factor(r_val, factor) {
                                count.set(count.get() + 1);
                                return left.clone();
                            }
                        }
                    }
                    if op == "*" && local_id_of_expr(right) == Some(local_id) {
                        if let Some(l_val) = Self::try_finite_nonzero_double(left) {
                            if Self::close_factor(l_val, factor) {
                                count.set(count.get() + 1);
                                return right.clone();
                            }
                        }
                    }
                }
            }
            node
        };
        let wrapped_block = StructuredStatement::Block {
            statements: Arc::from(vec![statement.clone()]),
            evidence: statement.evidence().clone(),
        };
        let statement_mapper =
            |sem: &SemanticStatement| CoreMap::map_reads_without_written(sem, &rewrite);
        let wrapped =
            StructuredExpressionMap::map(&wrapped_block, &rewrite, Some(&statement_mapper));
        *absorbed += count.get();
        match wrapped {
            StructuredStatement::Block { statements, .. } => statements
                .first()
                .cloned()
                .unwrap_or_else(|| statement.clone()),
            _ => statement.clone(),
        }
    }

    fn close_factor(left: f64, right: f64) -> bool {
        (left - right).abs() <= left.abs().max(right.abs()) * 1e-5
    }

    /// 调了访问不到的方法，同一个类型上有一个可访问的方法，体和它一模一样：调用方写的只能是公开的那个。
    fn same_code_as_public(
        expression: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<SemanticExpression>> {
        let (invoked, receiver) = match &expression.kind {
            SemanticExpressionKind::Call {
                method: Some(m),
                receiver,
                ..
            } => (m.clone(), receiver.clone()),
            _ => return None,
        };
        let trigger = facts.resolve_method(&invoked)?;
        if facts.is_accessible(caller, &trigger) != Some(false) {
            return None;
        }
        let own = facts.member_body(&trigger)?;
        Self::straight_line(&own)?;
        let values = Self::values_of_call(expression);
        for candidate in facts.returning_methods(caller, &trigger, receiver.as_deref()) {
            if Self::is_caller(&candidate, caller) {
                continue;
            }
            if !candidate.parameter_types.is_empty()
                && candidate.parameter_types.len() + if candidate.is_static { 0 } else { 1 }
                    != values.len()
            {
                continue;
            }
            if !facts.is_metadata_return_compatible(&candidate, &expression.ty) {
                continue;
            }
            let Some(body) = facts.body(&candidate) else {
                continue;
            };
            if !Self::same_body(&own, &body) {
                continue;
            }
            let parameters = ordered_parameters(&body);
            let count = parameters.len() + if candidate.is_static { 0 } else { 1 };
            if count != values.len() {
                continue;
            }
            let parameter_types: Arc<[TypeConstraint]> = Arc::from(
                parameters
                    .iter()
                    .map(|p| p.ty.clone())
                    .collect::<Vec<TypeConstraint>>(),
            );
            let (call_receiver, call_arguments) = if candidate.is_static {
                (None, values.iter().map(|v| (**v).clone()).collect())
            } else {
                (
                    Some(values[0].clone()),
                    values[1..].iter().map(|v| (**v).clone()).collect(),
                )
            };
            return Some(call_new(
                candidate.method.clone(),
                call_receiver,
                call_arguments,
                Self::result_type(expression, &candidate, &body),
                expression.evidence.clone(),
                parameter_types,
            ));
        }
        None
    }

    fn same_body(left: &SemanticMethod, right: &SemanticMethod) -> bool {
        let first = match Self::normalized(left) {
            Some(first) => first,
            None => return false,
        };
        let second = match Self::normalized(right) {
            Some(second) => second,
            None => return false,
        };
        first.len() == second.len()
            && first
                .iter()
                .zip(second.iter())
                .all(|(a, b)| StructuralEquality::equal_statement(a, b))
    }

    /// 形参按位置、局部按首次出现重新编号，类型都抹掉：两个体只差这些就是同一份代码。
    fn normalized(body: &SemanticMethod) -> Option<Vec<SemanticStatement>> {
        let statements = Self::straight_line(body)?;
        let mut ordered_params: Vec<SemanticExpression> = body.parameters.iter().cloned().collect();
        ordered_params.sort_by_key(param_index);
        let mut positions: HashMap<i32, i32> = HashMap::new();
        for parameter in &ordered_params {
            let index = param_index(parameter);
            let next = positions.len() as i32;
            positions.insert(index, next);
        }
        if !body.is_static && !positions.contains_key(&-1) {
            for value in positions.values_mut() {
                *value += 1;
            }
            positions.insert(-1, 0);
        }
        let locals: RefCell<HashMap<i32, i32>> = RefCell::new(HashMap::new());
        let erased = || TypeConstraint::Unknown {
            evidence: EvidenceSet::empty(),
        };
        let mapped = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            match &node.kind {
                SemanticExpressionKind::Parameter { index, .. } => match positions.get(index) {
                    Some(position) => local_new(*position, None, erased(), EvidenceSet::empty()),
                    None => node,
                },
                SemanticExpressionKind::Local { id, .. } => {
                    let mut locals = locals.borrow_mut();
                    let number = match locals.get(id) {
                        Some(number) => *number,
                        None => {
                            let number = locals.len() as i32;
                            locals.insert(*id, number);
                            number
                        }
                    };
                    local_new(1000 + number, None, erased(), EvidenceSet::empty())
                }
                _ => node,
            }
        };
        Some(
            statements
                .iter()
                .map(|statement| SemanticExpressionRewrite::statement(statement, &mapped, false))
                .collect(),
        )
    }

    /// 调用的值是声明的返回类型。
    fn result_type(
        expression: &Arc<SemanticExpression>,
        candidate: &OutliningCandidate,
        body: &SemanticMethod,
    ) -> TypeConstraint {
        CalleeOutliningFolding::call_type(&expression.ty, candidate, body)
    }

    /// 式子（几层以内）读到的、从调用方访问不到的成员。
    fn inaccessible(
        expression: &Arc<SemanticExpression>,
        caller: &MethodKey,
        facts: &dyn ICalleeOutliningFacts,
        depth: i32,
    ) -> Vec<(OutliningMember, Option<Arc<SemanticExpression>>)> {
        fn visit(
            expression: &Arc<SemanticExpression>,
            caller: &MethodKey,
            facts: &dyn ICalleeOutliningFacts,
            depth: i32,
            out: &mut Vec<(OutliningMember, Option<Arc<SemanticExpression>>)>,
        ) {
            if depth > MAXIMUM_DEPTH {
                return;
            }
            let (member, receiver): (Option<OutliningMember>, Option<Arc<SemanticExpression>>) =
                match &expression.kind {
                    SemanticExpressionKind::Field { key, receiver, .. } => {
                        (facts.resolve_field(key), receiver.clone())
                    }
                    SemanticExpressionKind::Call {
                        method: Some(method),
                        receiver,
                        ..
                    } => (facts.resolve_method(method), receiver.clone()),
                    _ => (None, None),
                };
            if let Some(member) = member {
                if facts.is_accessible(caller, &member) == Some(false) {
                    out.push((member, receiver));
                }
            }
            for child in CoreWalk::children(expression) {
                visit(&child, caller, facts, depth + 1, out);
            }
        }
        let mut out: Vec<(OutliningMember, Option<Arc<SemanticExpression>>)> = Vec::new();
        visit(expression, caller, facts, depth, &mut out);
        out
    }

    /// 候选的体（单块）：单赋值局部代入之后的 return 式子；还有别的语句就不是这种形状。
    /// NOTE(port): C# `ConditionalWeakTable` 缓存改为现算（结果相同）。
    fn template(body: &SemanticMethod) -> Option<Arc<SemanticExpression>> {
        Self::extract(body)
    }

    fn structured_template(
        candidate: &OutliningCandidate,
        _body: &SemanticMethod,
        facts: &dyn ICalleeOutliningFacts,
    ) -> Option<Arc<SemanticExpression>> {
        if candidate.code_bytes > MAXIMUM_STRUCTURED_TEMPLATE_BYTES {
            return None;
        }
        let body = facts.structured_body(candidate)?;
        let StructuredStatement::Block { statements, .. } = body.as_ref() else {
            return None;
        };
        Self::extract_structured(statements)
    }

    fn extract_structured(statements: &[StructuredStatement]) -> Option<Arc<SemanticExpression>> {
        let mut definitions: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut index: usize = 0;
        while index < statements.len() {
            let semantic = Self::semantic_of(&statements[index]);
            match semantic {
                Some(semantic) => match &semantic.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. })
                            && !definitions.contains_key(&local_id(target).unwrap()) =>
                    {
                        let substituted = substitute_locals(value, &definitions);
                        definitions.insert(local_id(target).unwrap(), substituted);
                    }
                    SemanticStatementKind::Return {
                        value: Some(returned),
                    } => {
                        let result = substitute_locals(returned, &definitions);
                        return Some(Self::return_cast_inner(result));
                    }
                    _ => return None,
                },
                None => {
                    if let StructuredStatement::If {
                        condition,
                        then,
                        otherwise: None,
                        evidence,
                    } = &statements[index]
                    {
                        if index + 1 < statements.len() {
                            if let StructuredStatement::Block {
                                statements: then_statements,
                                ..
                            } = then.as_ref()
                            {
                                if then_statements.len() == 1 {
                                    if let Some(semantic) = Self::semantic_of(&then_statements[0]) {
                                        if let SemanticStatementKind::Return {
                                            value: Some(when_true),
                                        } = &semantic.kind
                                        {
                                            if let Some(when_false) =
                                                Self::extract_structured(&statements[index + 1..])
                                            {
                                                return Some(intrinsic_new(
                                                    "ssa.select",
                                                    vec![
                                                        (*substitute_locals(
                                                            condition,
                                                            &definitions,
                                                        ))
                                                        .clone(),
                                                        (*substitute_locals(
                                                            when_true,
                                                            &definitions,
                                                        ))
                                                        .clone(),
                                                        (*when_false).clone(),
                                                    ],
                                                    when_true.ty.clone(),
                                                    evidence.clone(),
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return None;
                }
            }
            index += 1;
        }
        None
    }

    fn return_cast_inner(result: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: intrinsic_name,
            arguments: intrinsic_arguments,
            ..
        } = &result.kind
        {
            if intrinsic_name.as_ref() == "abi.return_cast" && intrinsic_arguments.len() == 1 {
                return Arc::new(intrinsic_arguments[0].clone());
            }
        }
        result
    }

    fn extract(body: &SemanticMethod) -> Option<Arc<SemanticExpression>> {
        // 调用是块终结符：`GetItem(id).Num` 也是两块。
        let statements = Self::straight_line(body)?;
        let mut definitions: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for statement in &statements {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && !definitions.contains_key(&local_id(target).unwrap()) =>
                {
                    let substituted = substitute_locals(value, &definitions);
                    definitions.insert(local_id(target).unwrap(), substituted);
                }
                SemanticStatementKind::Return {
                    value: Some(returned),
                } => {
                    let result = substitute_locals(returned, &definitions);
                    return Some(Self::return_cast_inner(result));
                }
                _ => return None,
            }
        }
        None
    }

    fn unify(
        pattern_in: &Arc<SemanticExpression>,
        value_in: &Arc<SemanticExpression>,
        bound: &mut HashMap<i32, Arc<SemanticExpression>>,
        facts: &dyn ICalleeOutliningFacts,
        depth: i32,
    ) -> bool {
        if depth > MAXIMUM_DEPTH * 2 {
            return false;
        }
        let pattern = Self::unconverted(pattern_in);
        let mut value = Self::unconverted(value_in);
        match &pattern.kind {
            SemanticExpressionKind::Parameter { index, .. } => match bound.get(index) {
                Some(earlier) => StructuralEquality::equal_expression(earlier, &value),
                None => {
                    bound.insert(*index, value);
                    true
                }
            },
            SemanticExpressionKind::Constant { value: raw, .. } => match &value.kind {
                SemanticExpressionKind::Constant {
                    value: other_raw, ..
                } => {
                    raw == other_raw
                        || (Self::is_zero(&pattern) && Self::is_zero(&value))
                        || (SemanticConstants::try_int64(&pattern).is_some()
                            && SemanticConstants::try_int64(&pattern)
                                == SemanticConstants::try_int64(&value))
                }
                _ => false,
            },
            SemanticExpressionKind::Field {
                key,
                receiver: pattern_receiver,
                is_static: pattern_static,
            } => {
                // 调用方那一处字段读已经换回了它的取值器（`plane.normal` 的后备字段就是 m_Normal），被调方体里还是字段：同一次读。
                if let SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(backing),
                    receiver: Some(owner),
                    arguments,
                    ..
                } = &value.kind
                {
                    if !*pattern_static {
                        if let (Some(pattern_receiver), Some(field)) =
                            (pattern_receiver, facts.resolve_field(key))
                        {
                            if facts
                                .resolve_field(backing)
                                .is_some_and(|f| f.identity() == field.identity())
                                && arguments.is_empty()
                            {
                                return Self::unify(
                                    pattern_receiver,
                                    owner,
                                    bound,
                                    facts,
                                    depth + 1,
                                );
                            }
                        }
                    }
                }
                match &value.kind {
                    SemanticExpressionKind::Field {
                        key: read_key,
                        receiver: read_receiver,
                        is_static: read_static,
                    } if *pattern_static == *read_static => {
                        let field_identity = match facts.resolve_field(key) {
                            Some(field) => field.identity(),
                            None => return false,
                        };
                        if !facts
                            .resolve_field(read_key)
                            .is_some_and(|f| f.identity() == field_identity)
                        {
                            return false;
                        }
                        match pattern_receiver {
                            None => true,
                            Some(pattern_receiver) => match read_receiver {
                                Some(read_receiver) => Self::unify(
                                    pattern_receiver,
                                    read_receiver,
                                    bound,
                                    facts,
                                    depth + 1,
                                ),
                                None => false,
                            },
                        }
                    }
                    _ => false,
                }
            }
            SemanticExpressionKind::Call {
                method: Some(method),
                receiver: call_receiver,
                arguments: call_arguments,
                ..
            } => {
                // 转成引用类型的转换被 clang 沉进了一臂（`(T)F(x)` 的 F 内联之后）。
                if let SemanticExpressionKind::Unary { operator, operand } = &value.kind {
                    if matches!(operator.as_ref(), "cast" | "as")
                        && matches!(value.ty, TypeConstraint::ManagedReference { .. })
                        && matches!(operand.kind, SemanticExpressionKind::Call { .. })
                    {
                        value = operand.clone();
                    }
                }
                let (actual_receiver, actual_arguments) = match &value.kind {
                    SemanticExpressionKind::Call {
                        method: Some(invoked),
                        receiver,
                        arguments,
                        ..
                    } => {
                        let method_identity = match facts.resolve_method(method) {
                            Some(resolved) => resolved.identity(),
                            None => return false,
                        };
                        if !facts
                            .resolve_method(invoked)
                            .is_some_and(|f| f.identity() == method_identity)
                        {
                            return false;
                        }
                        (receiver.clone(), arguments.clone())
                    }
                    _ => return false,
                };
                if call_arguments.len() != actual_arguments.len()
                    || call_receiver.is_none() != actual_receiver.is_none()
                {
                    return false;
                }
                let before: HashMap<i32, Arc<SemanticExpression>> = bound.clone();
                let receiver_ok = match call_receiver {
                    None => true,
                    Some(call_receiver) => match &actual_receiver {
                        Some(actual_receiver) => {
                            Self::unify(call_receiver, actual_receiver, bound, facts, depth + 1)
                        }
                        None => false,
                    },
                };
                let arguments_ok = receiver_ok
                    && call_arguments
                        .iter()
                        .zip(actual_arguments.iter())
                        .all(|(p, v)| {
                            Self::unify(
                                &Arc::new(p.clone()),
                                &Arc::new(v.clone()),
                                bound,
                                facts,
                                depth + 1,
                            )
                        });
                if arguments_ok {
                    return true;
                }
                // 两边的点积是各自按分量积的先后认出来的，实参顺序不必一致。
                *bound = before;
                let is_dot = call_receiver.is_none()
                    && call_arguments.len() == 2
                    && method.name.as_ref() == "Dot"
                    && method.declaring_type.namespace.as_ref() == "UnityEngine"
                    && matches!(
                        method.declaring_type.name.as_ref(),
                        "Vector2" | "Vector3" | "Vector4"
                    );
                is_dot
                    && Self::unify(
                        &Arc::new(call_arguments[0].clone()),
                        &Arc::new(actual_arguments[1].clone()),
                        bound,
                        facts,
                        depth + 1,
                    )
                    && Self::unify(
                        &Arc::new(call_arguments[1].clone()),
                        &Arc::new(actual_arguments[0].clone()),
                        bound,
                        facts,
                        depth + 1,
                    )
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let (operation, operation_left, operation_right) = match &value.kind {
                    SemanticExpressionKind::Binary {
                        operator: op,
                        left,
                        right,
                    } => (op.clone(), left.clone(), right.clone()),
                    _ => return false,
                };
                if operation.as_ref() != operator.as_ref() {
                    return false;
                }
                let kept: HashMap<i32, Arc<SemanticExpression>> = bound.clone();
                if Self::unify(left, &operation_left, bound, facts, depth + 1)
                    && Self::unify(right, &operation_right, bound, facts, depth + 1)
                {
                    return true;
                }
                // 可交换的运算两边的代码各自排了操作数的顺序（`k + x` 和 `x + k`）。
                *bound = kept;
                matches!(
                    operator.as_ref(),
                    "+" | "*" | "&" | "|" | "^" | "==" | "!=" | "+f" | "*f"
                ) && Self::unify(left, &operation_right, bound, facts, depth + 1)
                    && Self::unify(right, &operation_left, bound, facts, depth + 1)
            }
            SemanticExpressionKind::Unary { operator, operand } => match &value.kind {
                SemanticExpressionKind::Unary {
                    operator: value_operator,
                    operand: value_operand,
                } if *value_operator == *operator => {
                    Self::unify(operand, value_operand, bound, facts, depth + 1)
                }
                _ => false,
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: intrinsic_name,
                arguments: intrinsic_arguments,
                ..
            } if intrinsic_name.as_ref() == "ssa.select" && intrinsic_arguments.len() == 3 => {
                let (selector, yes, no) = match &value.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name: value_name,
                        arguments: value_arguments,
                        ..
                    } if value_name.as_ref() == "ssa.select" && value_arguments.len() == 3 => (
                        Arc::new(value_arguments[0].clone()),
                        Arc::new(value_arguments[1].clone()),
                        Arc::new(value_arguments[2].clone()),
                    ),
                    _ => return false,
                };
                let chosen = Arc::new(intrinsic_arguments[0].clone());
                // 判出相等的那一臂写成被判的值还是写成常量是一回事（`cbz x0, ret`）。
                let when_true =
                    Self::arm_of_test(&chosen, &Arc::new(intrinsic_arguments[1].clone()), "==");
                let when_false =
                    Self::arm_of_test(&chosen, &Arc::new(intrinsic_arguments[2].clone()), "!=");
                let saved: HashMap<i32, Arc<SemanticExpression>> = bound.clone();
                if Self::unify(&chosen, &selector, bound, facts, depth + 1)
                    && Self::unify(&when_true, &yes, bound, facts, depth + 1)
                    && Self::unify(&when_false, &no, bound, facts, depth + 1)
                {
                    return true;
                }
                // 两臂换了位、条件取了反。
                *bound = saved;
                let negated =
                    super::structured_statement_factory::StructuredStatementFactory::negate(
                        &chosen,
                    );
                Self::unify(&negated, &selector, bound, facts, depth + 1)
                    && Self::unify(&when_true, &no, bound, facts, depth + 1)
                    && Self::unify(&when_false, &yes, bound, facts, depth + 1)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => match &value.kind {
                SemanticExpressionKind::ArrayElement {
                    array: value_array,
                    index: value_index,
                    second: value_second,
                    ..
                } if second.is_none() && value_second.is_none() => {
                    Self::unify(array, value_array, bound, facts, depth + 1)
                        && Self::unify(index, value_index, bound, facts, depth + 1)
                }
                _ => false,
            },
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                ..
            } => {
                if !extra_lengths.is_empty() || !elements.is_empty() {
                    return false;
                }
                match &value.kind {
                    SemanticExpressionKind::NewArray {
                        element_type: value_element_type,
                        length: value_length,
                        extra_lengths: value_extra,
                        elements: value_elements,
                        ..
                    } if value_extra.is_empty() && value_elements.is_empty() => {
                        TypeKey::same_definition(element_type, value_element_type)
                            && Self::unify(length, value_length, bound, facts, depth + 1)
                    }
                    _ => false,
                }
            }
            SemanticExpressionKind::NewObject {
                arguments, members, ..
            } if members.is_empty() && arguments.len() == 1 => {
                if matches!(&arguments[0].kind, SemanticExpressionKind::Constant { .. })
                    && matches!(value.ty, TypeConstraint::Enum { .. })
                    && matches!(value.kind, SemanticExpressionKind::Constant { .. })
                {
                    Self::unify(
                        &Arc::new(arguments[0].clone()),
                        &value,
                        bound,
                        facts,
                        depth + 1,
                    )
                } else {
                    Self::unify_new_object(&pattern, &value, bound, facts, depth)
                }
            }
            SemanticExpressionKind::NewObject { .. } => {
                Self::unify_new_object(&pattern, &value, bound, facts, depth)
            }
            _ => false,
        }
    }

    fn unify_new_object(
        pattern: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        bound: &mut HashMap<i32, Arc<SemanticExpression>>,
        facts: &dyn ICalleeOutliningFacts,
        depth: i32,
    ) -> bool {
        let (pattern_type, pattern_arguments) = match &pattern.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } => (object_type.clone(), arguments.clone()),
            _ => return false,
        };
        let (value_type, value_arguments) = match &value.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } => (object_type.clone(), arguments.clone()),
            _ => return false,
        };
        TypeKey::same_definition(&pattern_type, &value_type)
            && pattern_arguments.len() == value_arguments.len()
            && pattern_arguments
                .iter()
                .zip(value_arguments.iter())
                .all(|(p, v)| {
                    Self::unify(
                        &Arc::new(p.clone()),
                        &Arc::new(v.clone()),
                        bound,
                        facts,
                        depth + 1,
                    )
                })
    }

    fn arm_of_test(
        condition: &Arc<SemanticExpression>,
        arm: &Arc<SemanticExpression>,
        holds: &str,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Binary {
            operator,
            left: tested,
            right: constant,
        } = &condition.kind
        {
            if operator.as_ref() == holds
                && matches!(constant.kind, SemanticExpressionKind::Constant { .. })
                && StructuralEquality::equal_expression(tested, &Self::unconverted(arm))
            {
                return constant.clone();
            }
        }
        arm.clone()
    }

    /// 整数之间不比 32 位窄的转换：同一个读在两边常差一层寄存器宽度的转换。
    fn unconverted(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: intrinsic_name,
            arguments: intrinsic_arguments,
            ..
        } = &current.kind
        {
            if intrinsic_name.as_ref() == "abi.return_cast" && intrinsic_arguments.len() == 1 {
                current = Arc::new(intrinsic_arguments[0].clone());
            }
        }
        loop {
            let next = match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "cast" | "truncate" | "int_convert" | "sign_extend" | "zero_extend"
                    ) && matches!(&current.ty, TypeConstraint::Integer { width, .. } if *width >= 32)
                        && matches!(operand.ty, TypeConstraint::Integer { width, .. } if width >= 32) =>
                {
                    Some(operand.clone())
                }
                _ => None,
            };
            match next {
                Some(next) => current = next,
                None => break,
            }
        }
        current
    }
}

impl IStructuredResugaringPass for StructuredInlinedValueMethodPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let facts_arc = match &context.callees {
            Some(facts) => facts.clone(),
            None => return body,
        };
        let facts: &dyn ICalleeOutliningFacts = facts_arc.as_ref();
        let mut body = *body;
        let caller = context.semantic.method.clone();
        let folded = Cell::new(false);
        let stable = Self::stable_copies(&body);
        let absorbable = Self::absorbable(&body);
        // 返回值是值类型、但持有类型不是返回类型：外层那颗值是包了一层的，剥一层回去才是这个方法真正返回的那种。
        if let Some(lookup) = context.field_lookup.as_deref() {
            if let TypeConstraint::ManagedValue { ty: returned, .. } = &context.semantic.return_type
            {
                let returned = returned.clone();
                let caller_for_mapper = caller.clone();
                body = StructuredExpressionMap::map(
                    &body,
                    &|node: Arc<SemanticExpression>| node,
                    Some(&|statement: &SemanticStatement| {
                        if let SemanticStatementKind::Return { value: Some(value) } =
                            &statement.kind
                        {
                            if let TypeConstraint::ManagedValue { ty: held, .. } = &value.ty {
                                if !TypeKey::same_definition(held, &returned) {
                                    let layout = lookup
                                        .value_type_instance_fields(
                                            held,
                                            Some(&caller_for_mapper.declaring_type),
                                        )
                                        .map(|arc| {
                                            arc.iter().cloned().collect::<Vec<ValueTypeField>>()
                                        })
                                        .unwrap_or_default();
                                    if layout.len() == 1 {
                                        if let TypeConstraint::ManagedValue { ty: inner, .. } =
                                            &layout[0].ty
                                        {
                                            if TypeKey::same_definition(inner, &returned) {
                                                let field = field_new(
                                                    &layout[0].key,
                                                    Some(value.clone()),
                                                    false,
                                                    layout[0].ty.clone(),
                                                    value.evidence.clone(),
                                                );
                                                if let Some(unwrapped) =
                                                    Self::folded(&field, &caller_for_mapper, facts)
                                                {
                                                    return SemanticStatement {
                                                        kind: SemanticStatementKind::Return {
                                                            value: Some(unwrapped),
                                                        },
                                                        evidence: statement.evidence.clone(),
                                                    };
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        statement.clone()
                    }),
                );
            }
        }
        // 单字段包装在数值语境里：内数值的读写直接用数值，外面套一层≤64 位转换才成立。走完照样补一趟 ExpressionInliningPass。
        if let Some(lookup) = context.field_lookup.as_deref() {
            let read_closure = |node: Arc<SemanticExpression>| {
                Self::map_sole_field_expr(node, lookup, &caller, facts, &folded)
            };
            let return_type = context.semantic.return_type.clone();
            body = StructuredExpressionMap::map(
                &body,
                &read_closure,
                Some(&|statement: &SemanticStatement| {
                    let mapped = CoreMap::map_statement(statement, &read_closure);
                    match &mapped.kind {
                        SemanticStatementKind::Assign { target, value } => {
                            let next = if matches!(
                                target.ty,
                                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                            ) {
                                Self::unwrapped_numeric(value, lookup, &caller, facts, &folded)
                            } else {
                                Self::constructed_value(
                                    value,
                                    Some(&target.ty),
                                    lookup,
                                    &caller,
                                    facts,
                                    &folded,
                                )
                            };
                            if Arc::ptr_eq(&next, value) {
                                mapped.clone()
                            } else {
                                SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: target.clone(),
                                        value: next,
                                    },
                                    evidence: mapped.evidence.clone(),
                                }
                            }
                        }
                        SemanticStatementKind::Return { value: Some(value) } => {
                            let next = if matches!(
                                return_type,
                                TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                            ) {
                                Self::unwrapped_numeric(value, lookup, &caller, facts, &folded)
                            } else {
                                Self::constructed_value(
                                    value,
                                    Some(&return_type),
                                    lookup,
                                    &caller,
                                    facts,
                                    &folded,
                                )
                            };
                            if Arc::ptr_eq(&next, value) {
                                mapped.clone()
                            } else {
                                SemanticStatement {
                                    kind: SemanticStatementKind::Return { value: Some(next) },
                                    evidence: mapped.evidence.clone(),
                                }
                            }
                        }
                        _ => mapped,
                    }
                }),
            );
        }
        if !absorbable.is_empty() {
            let read_counts = Self::local_read_counts(&body);
            body = StructuredExpressionMap::map(
                &body,
                &|node: Arc<SemanticExpression>| node,
                Some(&|statement: &SemanticStatement| match Self::absorbed_fold(
                    statement,
                    &absorbable,
                    &read_counts,
                    &caller,
                    facts,
                ) {
                    Some(refolded) => {
                        folded.set(true);
                        refolded
                    }
                    None => statement.clone(),
                }),
            );
        }
        let read_fn = |node: Arc<SemanticExpression>| {
            Self::read_rewrite(
                node,
                &caller,
                facts,
                context.field_lookup.as_deref(),
                &stable,
                &absorbable,
                &folded,
            )
        };
        let reads = StructuredExpressionMap::map(
            &body,
            &read_fn,
            Some(&|statement: &SemanticStatement| {
                CoreMap::map_reads_without_written(statement, &read_fn)
            }),
        );
        let rewritten = Self::rewrite_block(&reads, &caller, facts, &reads);
        let written_fn =
            |node: Arc<SemanticExpression>| Self::written_rewrite(node, &caller, facts, &folded);
        let mut written = StructuredExpressionMap::map(
            &rewritten,
            &|node: Arc<SemanticExpression>| node,
            Some(&|statement: &SemanticStatement| {
                CoreMap::map_reads(
                    statement,
                    &|node: Arc<SemanticExpression>| node,
                    Some(&written_fn),
                )
            }),
        );
        if let Some(joined) = Self::setter_through_join(&written, &caller, facts) {
            written = joined;
            folded.set(true);
        }
        if let Some(joined) = Self::constructor_through_join(&written, &caller, facts) {
            written = joined;
            folded.set(true);
        }
        if folded.get() || rewritten != reads {
            ExpressionInliningPass::new().rewrite(Box::new(written), context)
        } else {
            Box::new(body)
        }
    }
}
