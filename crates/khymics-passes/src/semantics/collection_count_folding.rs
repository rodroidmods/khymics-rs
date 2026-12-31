//! Port of `Khymics.Decompiler/Semantics/CollectionCountFolding.cs` (1990 lines).
//!
//! 把集合 `Count` 的内联读折回属性。64 位 il2cpp 里 `List<T>` / `Stack<T>` 的实例布局是确定的
//! （`Il2CppObject` 头 16 字节之后 `_items`/`_array`@16、`_size`@24）。
//! 裸偏移必须先证明接收者是 List/Stack，绝不能只凭 24 去猜。
//!
//! 也包含内联 `List.Clear` 的清理：`TryListClearIntrinsic` / `StripInlinedArrayClear`
//! / `TryRewriteBlockClearTail` 一整套 Clear 尾块处理（cleared-receiver 前向分析与分支简化）。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey, WellKnownBclMembers};

use super::compiler_generated_names::CompilerGeneratedNames;
use super::self_call_guard::SelfCallGuard;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct CollectionCountFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct CollectionCountFolding;

const ICOLLECTION_TYPE_ASSEMBLY: &str = "mscorlib.dll";

fn icollection_type() -> TypeKey {
    TypeKey::new(
        ICOLLECTION_TYPE_ASSEMBLY,
        "System.Collections",
        "ICollection",
    )
}

type Lists = IndexMap<i32, TypeKey>;
type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

impl CollectionCountFolding {
    pub const LIST_SIZE_OFFSET: i64 = 24;
    pub const LIST_VERSION_OFFSET: i64 = 28;
    pub const DEFAULT_LIST_ITEMS_OFFSET: i64 = 16;

    /// 按元数据真实布局解析 `System.Collections.Generic.List<T>` 的 `_items`/`_size`/`_version` 偏移
    /// （兼容 Mono `mscorlib.dll` 与 Unity 6000.5+ CoreCLR `System.Private.CoreLib.dll`）。
    pub fn resolve_list_offsets(lookup: Option<&dyn IInstanceFieldLookup>) -> (i64, i64, i64) {
        let Some(lookup) = lookup else {
            return (
                Self::DEFAULT_LIST_ITEMS_OFFSET,
                Self::LIST_SIZE_OFFSET,
                Self::LIST_VERSION_OFFSET,
            );
        };
        for assembly in ["System.Private.CoreLib.dll", "mscorlib.dll", ""] {
            let list_key = TypeKey::new(assembly, "System.Collections.Generic", "List`1");
            let items = lookup.instance_field_offset(&FieldKey::new(list_key.clone(), "_items"));
            let size = lookup.instance_field_offset(&FieldKey::new(list_key.clone(), "_size"));
            let version =
                lookup.instance_field_offset(&FieldKey::new(list_key.clone(), "_version"));
            if [items, size, version]
                .iter()
                .any(|offset| offset.is_some_and(|v| v > 0))
            {
                return (
                    items.unwrap_or(Self::DEFAULT_LIST_ITEMS_OFFSET),
                    size.unwrap_or(Self::LIST_SIZE_OFFSET),
                    version.unwrap_or(Self::LIST_VERSION_OFFSET),
                );
            }
        }
        (
            Self::DEFAULT_LIST_ITEMS_OFFSET,
            Self::LIST_SIZE_OFFSET,
            Self::LIST_VERSION_OFFSET,
        )
    }

    /// 被调方法自己的体正好是这里认的形状（反内联提升模板时就会分析它）：折成对自身的调用是不收的。
    pub fn apply(
        method: SemanticMethod,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> CollectionCountFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::COLLECTION) {
            return CollectionCountFoldingResult {
                method,
                folded: 0,
            };
        }
        let (new_method, folded) = Self::apply_ref(&method, field_lookup);
        CollectionCountFoldingResult {
            method: new_method.unwrap_or(method),
            folded,
        }
    }

    /// 借用版：没有改动时返回 `None`，不克隆整份方法。
    pub(crate) fn apply_ref(
        method: &SemanticMethod,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (Option<SemanticMethod>, i32) {
        let definitions = SemanticDefinitions::collect(method);
        let (result, folded) = Self::apply_with_definitions(method, field_lookup, &definitions);
        if folded == 0 {
            (None, 0)
        } else if SelfCallGuard::introduced(method, result.as_ref().unwrap_or(method)) {
            (None, 0)
        } else {
            (result, folded)
        }
    }

    fn apply_with_definitions(
        method: &SemanticMethod,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
        definitions: &Definitions,
    ) -> (Option<SemanticMethod>, i32) {
        let lists = Self::list_locals(method);
        let (unique_receiver, unique_type) = Self::unique_list_usage(method, definitions);

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut changed = false;
            let mut statements: Option<Vec<SemanticStatement>> = None;
            if unique_receiver.is_some() {
                if let Some(candidate) = Self::try_rewrite_block_clear_tail(
                    method,
                    block.id,
                    &block.statements,
                    unique_receiver.as_deref(),
                    unique_type.as_ref(),
                    &mut folded,
                ) {
                    statements = Some(candidate);
                    changed = true;
                }
            }
            if !changed {
                for (index, statement) in block.statements.iter().enumerate() {
                    let next = Self::rewrite_statement_ref(
                        statement,
                        &lists,
                        field_lookup,
                        definitions,
                        &mut folded,
                    );
                    match next {
                        Some(next) => {
                            if !changed {
                                let buffer = statements.get_or_insert_with(|| {
                                    let mut buffer =
                                        Vec::with_capacity(block.statements.len());
                                    buffer.extend(block.statements[..index].iter().cloned());
                                    buffer
                                });
                                buffer.push(next);
                                changed = true;
                            } else if let Some(buffer) = statements.as_mut() {
                                buffer.push(next);
                            }
                        }
                        None => {
                            if let Some(buffer) = statements.as_mut() {
                                buffer.push(statement.clone());
                            }
                        }
                    }
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements.unwrap_or_default()),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        let mut current: Option<SemanticMethod> = if folded == 0 {
            None
        } else {
            Some(SemanticReachability::keep_reachable(method, &rewritten))
        };
        let stripped = Self::strip_inlined_array_clear(
            current.as_ref().unwrap_or(method),
            &lists,
            definitions,
            &mut folded,
        );
        if let Some(stripped) = stripped {
            current = Some(stripped);
        }
        if folded == 0 {
            (None, 0)
        } else {
            (current, folded)
        }
    }

    fn rewrite_statement_ref(
        statement: &SemanticStatement,
        lists: &Lists,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> Option<SemanticStatement> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                // 与基线一致：赋值目标不重写（`_size` 等字段写目标不能被换成 get_Count()）。
                let new_value = Self::rewrite_ref(value, lists, field_lookup, definitions, folded)?;
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(new_value),
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::Expression { value } => {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                    && let Some(cleared) = Self::try_list_clear_intrinsic(
                        name,
                        arguments,
                        lists,
                        definitions,
                        &statement.evidence,
                        folded,
                    )
                {
                    return Some(cleared);
                }
                let new_value = Self::rewrite_ref(value, lists, field_lookup, definitions, folded)?;
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(new_value),
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let new_value = Self::rewrite_ref(value, lists, field_lookup, definitions, folded)?;
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(Arc::new(new_value)),
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let new_value = Self::rewrite_ref(value, lists, field_lookup, definitions, folded)?;
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Throw {
                        value: Arc::new(new_value),
                        runtime_raised: *runtime_raised,
                        is_rethrow: *is_rethrow,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let new_condition =
                    Self::rewrite_ref(condition, lists, field_lookup, definitions, folded)?;
                Some(SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition: Arc::new(new_condition),
                        true_block: *true_block,
                        false_block: *false_block,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::IndirectBranch { target } => {
                let new_target =
                    Self::rewrite_ref(target, lists, field_lookup, definitions, folded)?;
                Some(SemanticStatement {
                    kind: SemanticStatementKind::IndirectBranch {
                        target: Arc::new(new_target),
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                if let Some(cleared) = Self::try_list_clear_intrinsic(
                    name,
                    arguments,
                    lists,
                    definitions,
                    &statement.evidence,
                    folded,
                ) {
                    return Some(cleared);
                }
                let new_arguments =
                    Self::rewrite_all_ref(arguments, lists, field_lookup, definitions, folded)?;
                Some(SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: new_arguments,
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence: statement.evidence.clone(),
                })
            }
            _ => None,
        }
    }

    fn rewrite_all_ref(
        expressions: &Arc<[SemanticExpression]>,
        lists: &Lists,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> Option<Arc<[SemanticExpression]>> {
        if expressions.is_empty() {
            return None;
        }
        let mut changed = false;
        let mut result: Vec<SemanticExpression> = Vec::with_capacity(expressions.len());
        for expression in expressions.iter() {
            match Self::rewrite_ref(expression, lists, field_lookup, definitions, folded) {
                Some(next) => {
                    changed = true;
                    result.push(next);
                }
                None => result.push(expression.clone()),
            }
        }
        if changed {
            Some(Arc::from(result))
        } else {
            None
        }
    }

    fn try_count_property_ref(
        expression: &SemanticExpression,
        lists: &Lists,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
        else {
            return None;
        };
        if WellKnownBclMembers::property_name(key).as_deref() != Some("Count") {
            return None;
        }
        *folded += 1;
        let receiver = match Self::rewrite_ref(receiver, lists, field_lookup, definitions, folded) {
            Some(next) => Arc::new(next),
            None => receiver.clone(),
        };
        let result_ty = match &expression.ty {
            TypeConstraint::Integer { .. } => expression.ty.clone(),
            _ => TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
        };
        Some(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(key.declaring_type.clone(), "get_Count")),
                display_name: Arc::from("get_Count"),
                receiver: Some(receiver),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(key.clone()),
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
        })
    }

    fn item_call_ref(
        call: &SemanticExpression,
        lists: &Lists,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
        folded: &mut i32,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            ..
        } = &call.kind
        else {
            return None;
        };
        let name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or(display_name.as_ref());
        let ty = Self::collection_type(receiver.as_deref(), lists, method.as_ref())?;
        let element = WellKnownBclMembers::element_type(&ty, name)?;
        let wanted = Self::constraint_from_key(&element, &call.evidence, field_lookup);
        if TypeConstraintShape::same(Some(&call.ty), Some(&wanted)) {
            return None;
        }
        *folded += 1;
        let new_method = method.as_ref().map(|m| {
            let mut cloned = m.clone();
            cloned.declaring_type = ty.clone();
            cloned
        });
        Some(with_call_type_and_method_owned(call, wanted, new_method))
    }

    fn rewrite_ref(
        expression: &SemanticExpression,
        lists: &Lists,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> Option<SemanticExpression> {
        if let Some(counted) =
            Self::try_count_property_ref(expression, lists, field_lookup, definitions, folded)
        {
            return Some(counted);
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.unknown"
            && arguments.len() >= 2
            && Self::is_offset(&arguments[1], Self::resolve_list_offsets(field_lookup).1)
            && let Some((receiver, ty)) =
                Self::size_offset_collection_receiver(&arguments[0], lists)
        {
            *folded += 1;
            return Some(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(ty.clone(), "get_Count")),
                    display_name: Arc::from("get_Count"),
                    receiver: Some(receiver),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                    structure_return: None,
                    inlined_accessor: InlinedAccessorKind::Getter,
                    inlined_field: Some(FieldKey::new(ty, "_size")),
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
                ty: TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: expression.evidence.clone(),
            });
        }

        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::rewrite_ref(left, lists, field_lookup, definitions, folded);
                let new_right = Self::rewrite_ref(right, lists, field_lookup, definitions, folded);
                if new_left.is_none() && new_right.is_none() {
                    return None;
                }
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: new_left.map(Arc::new).unwrap_or_else(|| left.clone()),
                        right: new_right.map(Arc::new).unwrap_or_else(|| right.clone()),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand =
                    Self::rewrite_ref(operand, lists, field_lookup, definitions, folded)?;
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: Arc::new(new_operand),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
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
            } => {
                let new_receiver = match receiver {
                    Some(receiver) => {
                        match Self::rewrite_ref(receiver, lists, field_lookup, definitions, folded) {
                            Some(next) => Some(Arc::new(next)),
                            None => Some(receiver.clone()),
                        }
                    }
                    None => None,
                };
                let new_arguments =
                    Self::rewrite_all_ref(arguments, lists, field_lookup, definitions, folded);
                let receiver_changed = match (receiver, &new_receiver) {
                    (Some(old), Some(new)) => !Arc::ptr_eq(old, new),
                    _ => false,
                };
                if !receiver_changed && new_arguments.is_none() {
                    return Self::item_call_ref(expression, lists, field_lookup, folded);
                }
                let rebuilt = SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: new_receiver,
                        arguments: new_arguments.unwrap_or_else(|| arguments.clone()),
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
                };
                if let Some(changed) = Self::item_call_ref(&rebuilt, lists, field_lookup, folded) {
                    Some(changed)
                } else {
                    Some(rebuilt)
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = match receiver {
                    Some(receiver) => {
                        match Self::rewrite_ref(receiver, lists, field_lookup, definitions, folded) {
                            Some(next) => Some(Arc::new(next)),
                            None => Some(receiver.clone()),
                        }
                    }
                    None => None,
                };
                if receiver.is_none() {
                    return None;
                }
                if let (Some(old), Some(new)) = (receiver, &new_receiver)
                    && Arc::ptr_eq(old, new)
                {
                    return None;
                }
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: new_receiver,
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = Self::rewrite_ref(array, lists, field_lookup, definitions, folded);
                let new_index = Self::rewrite_ref(index, lists, field_lookup, definitions, folded);
                let new_second = match second {
                    Some(second) => {
                        Self::rewrite_ref(second, lists, field_lookup, definitions, folded)
                            .map(Arc::new)
                    }
                    None => None,
                };
                if new_array.is_none() && new_index.is_none() && new_second.is_none() {
                    return None;
                }
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: new_array.map(Arc::new).unwrap_or_else(|| array.clone()),
                        index: new_index.map(Arc::new).unwrap_or_else(|| index.clone()),
                        second: new_second.or_else(|| second.clone()),
                        extra_indices: extra_indices.clone(),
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
            } => {
                let new_arguments =
                    Self::rewrite_all_ref(arguments, lists, field_lookup, definitions, folded)?;
                Some(SemanticExpression {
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
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => {
                let folded_before = *folded;
                let mut changed = false;
                let mut new_body: Vec<SemanticStatement> = Vec::with_capacity(body.len());
                for stmt in body.iter() {
                    match Self::rewrite_statement_ref(
                        stmt,
                        lists,
                        field_lookup,
                        definitions,
                        folded,
                    ) {
                        Some(next) => {
                            changed = true;
                            new_body.push(next);
                        }
                        None => new_body.push(stmt.clone()),
                    }
                }
                if Self::strip_redundant_array_clear(
                    None,
                    -1,
                    &mut new_body,
                    lists,
                    definitions,
                    &[],
                    folded,
                ) {
                    changed = true;
                }
                if !changed && *folded == folded_before {
                    return None;
                }
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: delegate_type.clone(),
                        parameters: parameters.clone(),
                        body: Arc::from(new_body),
                        graph: graph.clone(),
                        type_parameters: type_parameters.clone(),
                        structured_body: structured_body.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                raw_byte_elements,
            } => {
                let new_length =
                    Self::rewrite_ref(length, lists, field_lookup, definitions, folded);
                let new_extra_lengths =
                    Self::rewrite_all_ref(extra_lengths, lists, field_lookup, definitions, folded);
                let new_elements =
                    Self::rewrite_all_ref(elements, lists, field_lookup, definitions, folded);
                if new_length.is_none() && new_extra_lengths.is_none() && new_elements.is_none() {
                    return None;
                }
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::NewArray {
                        element_type: element_type.clone(),
                        length: new_length.map(Arc::new).unwrap_or_else(|| length.clone()),
                        extra_lengths: new_extra_lengths.unwrap_or_else(|| extra_lengths.clone()),
                        elements: new_elements.unwrap_or_else(|| elements.clone()),
                        raw_byte_elements: raw_byte_elements.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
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
            } => {
                let new_arguments =
                    Self::rewrite_all_ref(arguments, lists, field_lookup, definitions, folded)?;
                Some(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: new_arguments,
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
                })
            }
            _ => None,
        }
    }

    /// `Clear()` 被内联成一次复合写：`_size@24 = 0` 且 `_version@28++`。
    /// 源码里就是 `list.Clear()`，拆开写偏移既不可读也编不过。
    fn try_list_clear_intrinsic(
        name: &str,
        arguments: &[SemanticExpression],
        lists: &Lists,
        definitions: &Definitions,
        evidence: &EvidenceSet,
        folded: &mut i32,
    ) -> Option<SemanticStatement> {
        if name != "store.compound" || arguments.len() != 4 {
            return None;
        }
        if !Self::is_zero(&arguments[0])
            || !Self::is_increment(&arguments[1], Some(definitions))
            || !Self::is_offset(&arguments[3], Self::LIST_SIZE_OFFSET)
        {
            return None;
        }
        let (destination, list_type) = Self::try_clear_destination(&arguments[2], lists)?;

        // 24/28 这对布局就是 List._size / _version。字段类型还没标成 List`1
        // 时（script 侧常是裸 ManagedReference）也按 Clear 收，不能等定型。
        // 接收者可以是局部，也可以是已经折成的字段（this._items）。
        *folded += 1;
        let call = SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(list_type, "Clear")),
                display_name: Arc::from("Clear"),
                receiver: Some(destination),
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
                ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        };
        Some(SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(call),
            },
            evidence: evidence.clone(),
        })
    }

    /// 引用类型 `List.Clear` 内联后，`_size/_version` 的复合写会先收成
    /// `list.Clear()`，后面还留着 `if (oldSize > 0) Array.Clear(_items, 0, oldSize)`。
    /// 源码里就是这一次 Clear，不能把 Array.Clear 再写出来。
    fn strip_inlined_array_clear(
        method: &SemanticMethod,
        lists: &Lists,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> Option<SemanticMethod> {
        // 方法里根本没有 `list.Clear()` 时两条清理都不会成立：先扫一遍直接返回，
        // 不克隆整份方法。
        let cleared = Self::cleared_receivers_for_method(method);
        if cleared.is_empty() {
            return None;
        }
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let predecessors = Self::predecessors(method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut inherited_exceptions: IndexMap<i32, Arc<[i32]>> = IndexMap::new();
        for block in &method.blocks {
            let incoming =
                Self::incoming_cleared_receivers(&blocks, &predecessors, block.id, &cleared);
            let may_strip = !incoming.is_empty()
                || !Self::cleared_receivers_of_statements(&block.statements[..]).is_empty();
            let may_simplify = block.statements.last().is_some_and(|statement| {
                matches!(
                    &statement.kind,
                    SemanticStatementKind::ConditionalBranch { condition, .. }
                        if Self::is_less_than_one_local(condition).is_some()
                )
            });
            if !may_strip && !may_simplify {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = block.statements.iter().cloned().collect();
            let stripped_array_clear = Self::strip_redundant_array_clear(
                Some(method),
                block.id,
                &mut statements,
                lists,
                definitions,
                &incoming,
                folded,
            );
            if stripped_array_clear && !block.exception_successors.is_empty() {
                // 内联 List.Clear() 时异常边（如 lock 的 finally）挂在可能抛异常的 Array.Clear 块上，而 list.Clear() 被折进了前驱的 _size/_version 块。
                // 删掉 Array.Clear 并消掉该分支时，必须把原异常边继承给执行 list.Clear() 的块，否则 list.Clear() 会掉出 try/lock 区域。
                Self::propagate_clear_exception_edge(
                    &blocks,
                    &predecessors,
                    block.id,
                    &block.exception_successors,
                    &mut inherited_exceptions,
                );
            }

            let mut changed = stripped_array_clear;
            if Self::simplify_empty_clear_branch(
                &mut statements,
                method,
                block.id,
                lists,
                definitions,
                &predecessors,
                &cleared,
            ) {
                changed = true;
            }

            if !changed {
                continue;
            }

            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        for (target_id, exceptions) in &inherited_exceptions {
            let current = rewritten
                .get(target_id)
                .cloned()
                .or_else(|| blocks.get(target_id).cloned());
            if let Some(current) = current
                && current.exception_successors.is_empty()
            {
                rewritten.insert(
                    *target_id,
                    SemanticBlock {
                        id: current.id,
                        statements: current.statements.clone(),
                        exception_successors: exceptions.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            None
        } else {
            Some(SemanticReachability::keep_reachable(method, &rewritten))
        }
    }

    fn propagate_clear_exception_edge(
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        start_block_id: i32,
        exceptions: &Arc<[i32]>,
        inherited: &mut IndexMap<i32, Arc<[i32]>>,
    ) {
        let mut visited: IndexSet<i32> = IndexSet::new();
        visited.insert(start_block_id);
        let mut queue: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
        if let Some(direct) = predecessors.get(&start_block_id) {
            for pred in direct {
                queue.push_back(*pred);
            }
        }

        while let Some(current_id) = queue.pop_front() {
            if !visited.insert(current_id) {
                continue;
            }
            let Some(current) = blocks.get(&current_id) else {
                continue;
            };

            let has_clear = current.statements.iter().any(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Expression { value }
                    if matches!(&value.kind, SemanticExpressionKind::Call { .. })
                        && Self::is_list_clear_call(value))
            });
            if has_clear {
                if current.exception_successors.is_empty() && !inherited.contains_key(&current_id)
                {
                    inherited.insert(current_id, exceptions.clone());
                }

                continue;
            }

            // 沿纯跳板或只读 `_items` 字段的过渡块继续向上找执行 list.Clear() 的块。
            let all_jump_or_items =
                current.statements.iter().all(|statement| match &statement.kind {
                    SemanticStatementKind::Branch { .. } => true,
                    SemanticStatementKind::Assign { target, value } => {
                        matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && matches!(
                                &value.kind,
                                SemanticExpressionKind::Field { key, .. }
                                    if key.name.as_ref() == "_items"
                            )
                    }
                    _ => false,
                });
            if all_jump_or_items
                && let Some(more) = predecessors.get(&current_id)
            {
                for pred in more {
                    queue.push_back(*pred);
                }
            }
        }
    }

    fn strip_redundant_array_clear(
        method: Option<&SemanticMethod>,
        block_id: i32,
        statements: &mut Vec<SemanticStatement>,
        lists: &Lists,
        definitions: &Definitions,
        incoming_cleared: &[SemanticExpression],
        folded: &mut i32,
    ) -> bool {
        let mut cleared = Self::cleared_receivers_of_statements(statements);
        for receiver in incoming_cleared {
            if !cleared
                .iter()
                .any(|existing| Self::same_list_receiver(existing, receiver))
            {
                cleared.push(receiver.clone());
            }
        }

        if cleared.is_empty() {
            return false;
        }

        let mut changed = false;
        let mut index = statements.len() as isize - 1;
        while index >= 0 {
            let at = index as usize;
            let Some(count_local) = Self::is_array_clear_of(
                &statements[at],
                &cleared,
                lists,
                Some(definitions),
            ) else {
                index -= 1;
                continue;
            };

            statements.remove(at);
            *folded += 1;
            changed = true;
            Self::remove_dead_size_load(method, block_id, statements, count_local, lists);
            index = index.min(statements.len() as isize) - 1;
        }

        changed
    }

    fn predecessors(method: &SemanticMethod) -> IndexMap<i32, Vec<i32>> {
        let mut predecessors: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                if let Some(list) = predecessors.get_mut(&successor) {
                    list.push(block.id);
                }
            }
        }
        predecessors
    }

    /// 每条进入 `block_id` 的路径上都已经对同一接收者调用过
    /// `Clear()`，且之后没有改写这个接收者。回边算未证明——循环里再
    /// `Array.Clear` 可能是用户代码。
    fn incoming_cleared_receivers(
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        block_id: i32,
        cleared_candidates: &[SemanticExpression],
    ) -> Vec<SemanticExpression> {
        let mut incoming = Vec::new();
        for candidate in cleared_candidates {
            if Self::cleared_on_all_incoming_paths(
                blocks,
                predecessors,
                block_id,
                candidate,
                &mut IndexMap::new(),
            ) && !incoming
                .iter()
                .any(|existing| Self::same_list_receiver(existing, candidate))
            {
                incoming.push(candidate.clone());
            }
        }
        incoming
    }

    fn cleared_on_all_incoming_paths(
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        block_id: i32,
        owner: &SemanticExpression,
        known: &mut IndexMap<i32, bool>,
    ) -> bool {
        let Some(preds) = predecessors.get(&block_id) else {
            return false;
        };
        if preds.is_empty() {
            return false;
        }

        for pred in preds {
            let Some(block) = blocks.get(pred) else {
                return false;
            };

            if Self::block_ends_with_cleared_receiver(block, owner) {
                continue;
            }

            if Self::block_assigns_receiver(block, owner) {
                return false;
            }

            if let Some(proven) = known.get(pred) {
                if !*proven {
                    return false;
                }

                continue;
            }

            known.insert(*pred, false);
            if !Self::cleared_on_all_incoming_paths(blocks, predecessors, *pred, owner, known) {
                return false;
            }

            known.insert(*pred, true);
        }

        true
    }

    fn block_ends_with_cleared_receiver(block: &SemanticBlock, owner: &SemanticExpression) -> bool {
        let mut cleared = false;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Expression { value } = &statement.kind
                && let SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } = &value.kind
                && Self::is_list_clear_call(value)
                && Self::same_list_receiver(receiver, owner)
            {
                cleared = true;
                continue;
            }

            if Self::assigns_receiver(statement, owner) {
                cleared = false;
            }
        }

        cleared
    }

    fn block_assigns_receiver(block: &SemanticBlock, owner: &SemanticExpression) -> bool {
        block
            .statements
            .iter()
            .any(|statement| Self::assigns_receiver(statement, owner))
    }

    pub(crate) fn assigns_receiver(
        statement: &SemanticStatement,
        owner: &SemanticExpression,
    ) -> bool {
        matches!(
            &statement.kind,
            SemanticStatementKind::Assign { target, .. }
                if Self::same_list_receiver(target, owner)
        )
    }

    /// 只并 `if (oldCount < 1) skip else Array.Clear` 这种 Clear 残段。
    /// 两侧都是跳板时（`if (list.Count < 1) 空臂 else 循环`）绝不能并，
    /// 否则 Encapsulate / get_Item 循环会被 KeepReachable 整段丢掉。
    fn simplify_empty_clear_branch(
        statements: &mut Vec<SemanticStatement>,
        method: &SemanticMethod,
        block_id: i32,
        lists: &Lists,
        definitions: &Definitions,
        predecessors: &IndexMap<i32, Vec<i32>>,
        cleared: &[SemanticExpression],
    ) -> bool {
        let Some(last) = statements.last() else {
            return false;
        };
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            return false;
        };
        let Some(local) = Self::is_less_than_one_local(condition) else {
            return false;
        };
        let true_block = *true_block;
        let false_block = *false_block;
        let evidence = last.evidence.clone();

        let true_clear = Self::side_is_only_array_clear(
            method,
            true_block,
            lists,
            definitions,
            predecessors,
            cleared,
        );
        let false_clear = Self::side_is_only_array_clear(
            method,
            false_block,
            lists,
            definitions,
            predecessors,
            cleared,
        );
        if true_clear == false_clear {
            return false;
        }

        let keep = if true_clear { false_block } else { true_block };
        let last_index = statements.len() - 1;
        statements[last_index] = SemanticStatement {
            kind: SemanticStatementKind::Branch {
                target_block: keep,
            },
            evidence,
        };
        Self::remove_dead_size_load(Some(method), block_id, statements, Some(local), lists);
        true
    }

    /// 沿只有一个前驱的跳板走到真正做事的块。必须看见
    /// `Array.Clear`，且除此之外只有 goto / `return;`。
    fn side_is_only_array_clear(
        method: &SemanticMethod,
        block_id: i32,
        lists: &Lists,
        definitions: &Definitions,
        predecessors: &IndexMap<i32, Vec<i32>>,
        cleared: &[SemanticExpression],
    ) -> bool {
        let mut visited: IndexSet<i32> = IndexSet::new();
        let mut current = block_id;
        let mut seen_clear = false;
        let mut items_locals: Vec<i32> = Vec::new();
        while visited.insert(current) {
            let Some(block) = method.blocks.iter().find(|block| block.id == current) else {
                return false;
            };

            let mut jump: Option<i32> = None;
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Branch { target_block } => {
                        jump = Some(*target_block);
                        continue;
                    }
                    SemanticStatementKind::Return { value: None } => continue,
                    SemanticStatementKind::Assign { target, value } => {
                        if let (
                            SemanticExpressionKind::Local { id, .. },
                            SemanticExpressionKind::Field {
                                key,
                                receiver: Some(items_receiver),
                                ..
                            },
                        ) = (&target.kind, &value.kind)
                            && key.name.as_ref() == "_items"
                            && cleared
                                .iter()
                                .any(|receiver| Self::same_list_receiver(receiver, items_receiver))
                        {
                            items_locals.push(*id);
                            continue;
                        }
                    }
                    _ => {}
                }

                if Self::is_array_clear_of(statement, cleared, lists, Some(definitions)).is_some() {
                    seen_clear = true;
                    continue;
                }

                return false;
            }

            let Some(target) = jump else {
                return seen_clear
                    && Self::items_locals_unused_outside(method, &visited, &items_locals);
            };

            let Some(preds) = predecessors.get(&target) else {
                return seen_clear
                    && Self::items_locals_unused_outside(method, &visited, &items_locals);
            };
            if preds.len() != 1 {
                return seen_clear
                    && Self::items_locals_unused_outside(method, &visited, &items_locals);
            }

            current = target;
        }

        false
    }

    fn items_locals_unused_outside(
        method: &SemanticMethod,
        chain_blocks: &IndexSet<i32>,
        items_locals: &[i32],
    ) -> bool {
        if items_locals.is_empty() {
            return true;
        }

        let tracked: IndexSet<i32> = items_locals.iter().copied().collect();
        for block in &method.blocks {
            if chain_blocks.contains(&block.id) {
                continue;
            }

            for statement in block.statements.iter() {
                if SemanticExpressionWalk::any_statement(statement, &mut |expr| {
                    matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if tracked.contains(id))
                }) {
                    return false;
                }
            }
        }

        true
    }

    fn cleared_receivers_for_method(method: &SemanticMethod) -> Vec<SemanticExpression> {
        let mut cleared = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            Self::collect_cleared_receivers(statement, &mut cleared);
        }
        cleared
    }

    fn cleared_receivers_of_statements(statements: &[SemanticStatement]) -> Vec<SemanticExpression> {
        let mut cleared = Vec::new();
        for statement in statements {
            Self::collect_cleared_receivers(statement, &mut cleared);
        }
        cleared
    }

    fn collect_cleared_receivers(
        statement: &SemanticStatement,
        cleared: &mut Vec<SemanticExpression>,
    ) {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => match &value.kind {
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } if Self::is_list_clear_call(value) => {
                    cleared.push((**receiver).clone());
                }
                SemanticExpressionKind::Lambda { body, .. } => {
                    for nested in body.iter() {
                        Self::collect_cleared_receivers(nested, cleared);
                    }
                }
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Lambda { body, .. } = &argument.kind {
                            for nested in body.iter() {
                                Self::collect_cleared_receivers(nested, cleared);
                            }
                        }
                    }
                }
                _ => {}
            },
            SemanticStatementKind::Assign { value, .. } => match &value.kind {
                SemanticExpressionKind::Lambda { body, .. } => {
                    for nested in body.iter() {
                        Self::collect_cleared_receivers(nested, cleared);
                    }
                }
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Lambda { body, .. } = &argument.kind {
                            for nested in body.iter() {
                                Self::collect_cleared_receivers(nested, cleared);
                            }
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    pub(crate) fn is_list_clear_call(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(_),
            arguments,
            ..
        } = &expression.kind
        else {
            return false;
        };
        if !arguments.is_empty() {
            return false;
        }
        let is_clear = display_name.as_ref() == "Clear"
            || method.as_ref().is_some_and(|m| m.name.as_ref() == "Clear");
        if !is_clear {
            return false;
        }
        match method {
            None => true,
            Some(m) => {
                Self::is_list(&m.declaring_type) || m.declaring_type.name.as_ref() != "Array"
            }
        }
    }

    pub(crate) fn is_array_clear_of(
        statement: &SemanticStatement,
        cleared: &[SemanticExpression],
        _lists: &Lists,
        definitions: Option<&Definitions>,
    ) -> Option<Option<i32>> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: None,
            arguments,
            ..
        } = &value.kind
        else {
            return None;
        };
        if arguments.len() != 3 {
            return None;
        }
        let is_clear = display_name.as_ref() == "Clear"
            || method.as_ref().is_some_and(|m| m.name.as_ref() == "Clear");
        if !is_clear {
            return None;
        }
        if let Some(method) = method {
            let name = method.declaring_type.name.as_ref();
            if !name.is_empty() && name != "Array" && name != "System.Array" {
                return None;
            }
        }
        if !Self::is_zero(&arguments[1]) {
            return None;
        }
        let owner = Self::try_list_items_owner(&arguments[0], definitions)?;
        if !cleared
            .iter()
            .any(|receiver| Self::same_list_receiver(receiver, &owner))
        {
            return None;
        }
        let count = match &arguments[2].kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        };
        Some(count)
    }

    fn try_list_items_owner(
        expression: &SemanticExpression,
        definitions: Option<&Definitions>,
    ) -> Option<SemanticExpression> {
        let deref = if matches!(&expression.kind, SemanticExpressionKind::Local { .. }) {
            definitions.map(|definitions| {
                SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)
            })
        } else {
            None
        };
        let current: &SemanticExpression = deref.as_deref().unwrap_or(expression);
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() >= 2
                && Self::is_offset(&arguments[1], 16) =>
            {
                Some(arguments[0].clone())
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } if key.name.as_ref() == "_items" => Some((**receiver).clone()),
            _ => None,
        }
    }

    fn remove_dead_size_load(
        method: Option<&SemanticMethod>,
        block_id: i32,
        statements: &mut Vec<SemanticStatement>,
        local: Option<i32>,
        lists: &Lists,
    ) {
        let Some(local_id) = local else {
            return;
        };

        // 若该 _size 局部在当前块之外的其他块仍被读取（如 `int oldCount = list.Count; list.Clear(); ... oldCount != list.Count`），
        // 绝不可删除其定义，否则后续块会产生未定义局部值。
        if let Some(method) = method {
            for other in &method.blocks {
                if other.id == block_id {
                    continue;
                }

                for stmt in other.statements.iter() {
                    if Self::mentions_local_statement(stmt, local_id) {
                        return;
                    }
                }
            }
        }

        let mut uses = 0;
        let mut definition: Option<usize> = None;
        for (index, statement) in statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && *id == local_id
                && Self::is_size_load(value, lists)
            {
                definition = Some(index);
                continue;
            }

            if Self::mentions_local_statement(statement, local_id) {
                uses += 1;
            }
        }

        if let Some(definition) = definition
            && uses == 0
        {
            statements.remove(definition);
        }
    }

    fn is_size_load(expression: &SemanticExpression, lists: &Lists) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() >= 2 =>
            {
                Self::is_offset(&arguments[1], Self::LIST_SIZE_OFFSET)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part"
                && arguments.len() >= 2
                && Self::is_zero(&arguments[1])
                && matches!(
                    &arguments[0].kind,
                    SemanticExpressionKind::RuntimeIntrinsic { .. }
                ) =>
            {
                Self::is_size_load(&arguments[0], lists)
            }
            SemanticExpressionKind::Field { key, .. } => key.name.as_ref() == "_size",
            SemanticExpressionKind::Call { display_name, .. } => {
                display_name.as_ref() == "get_Count"
            }
            _ => false,
        }
    }

    fn is_less_than_one_local(condition: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &left.kind else {
            return None;
        };
        let op = operator.as_ref();
        let matched = (matches!(op, "<" | "lt" | "cmp.lt") && Self::is_one(right))
            || (matches!(op, "<=" | "le" | "cmp.le")
                && (Self::is_zero(right) || Self::is_one(right)));
        matched.then_some(*id)
    }

    fn mentions_local_statement(statement: &SemanticStatement, id: i32) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::mentions_local_expression(target, id)
                    || Self::mentions_local_expression(value, id)
            }
            SemanticStatementKind::Expression { value } => {
                Self::mentions_local_expression(value, id)
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                Self::mentions_local_expression(value, id)
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::mentions_local_expression(condition, id)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|argument| Self::mentions_local_expression(argument, id)),
            _ => false,
        }
    }

    /// 内联 `List.Clear` 的 size=0 写被丢掉之后，常只剩
    /// `x = 1 + compound_part(x, 1); if (x < 1)`：那是 `_version++`
    /// 和 `if (oldCount > 0) Array.Clear` 的残段。方法里已经有唯一的
    /// List 接收者（get_Count / get_Item / Add）时，整段就是 `list.Clear()`。
    /// 不能把 Add 的 `_size++` 收进来——那不是 compound_part 自增。
    fn try_rewrite_block_clear_tail(
        method: &SemanticMethod,
        block_id: i32,
        statements: &[SemanticStatement],
        unique_receiver: Option<&SemanticExpression>,
        unique_type: Option<&TypeKey>,
        folded: &mut i32,
    ) -> Option<Vec<SemanticStatement>> {
        let (Some(unique_receiver), Some(list_type)) = (unique_receiver, unique_type) else {
            return None;
        };
        if statements.is_empty() {
            return None;
        }

        let mut incremented: Option<(SemanticExpression, i32)> = None;
        let mut increment_index: Option<usize> = None;
        let mut branch: Option<(usize, i32, EvidenceSet)> = None;
        for (index, statement) in statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind
                && Self::is_compound_part_self_increment(value, *local_id)
            {
                incremented = Some((target.as_ref().clone(), *local_id));
                increment_index = Some(index);
            }

            if let Some((_, bumped_id)) = &incremented
                && let SemanticStatementKind::ConditionalBranch {
                    condition,
                    false_block,
                    ..
                } = &statement.kind
                && Self::is_less_than_one(condition, *bumped_id)
            {
                branch = Some((index, *false_block, statement.evidence.clone()));
                break;
            }
        }

        let (Some((incremented_expr, incremented_id)), Some(increment_index), Some((branch_index, branch_false_block, branch_evidence))) =
            (incremented, increment_index, branch)
        else {
            return None;
        };

        for (index, statement) in statements.iter().enumerate() {
            if index == increment_index || index == branch_index {
                continue;
            }

            if !Self::is_clear_tail_noise(statement, incremented_id) {
                return None;
            }
        }

        // 若被清空的语句定义了块外仍在使用的局部（如先保存 `int oldCount = list.Count; list.Clear();` 再比较 `oldCount != list.Count`）：
        // 若是 `incremented` 自己（Clang 把 oldCount 与 Clear 的 `_size`/`_version` 合并进同一个双字加载），在 Clear() 前保留 `incremented = list.Count`；
        // 若是其他块外活局部，保留其赋值或放弃重写，绝不制造未定义局部。
        let mut read_outside: IndexSet<i32> = IndexSet::new();
        for other_block in &method.blocks {
            if other_block.id == block_id {
                continue;
            }

            for stmt in other_block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                {
                    for loc in SemanticExpressionWalk::all(Some(value)) {
                        if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                            read_outside.insert(*id);
                        }
                    }
                } else {
                    for loc in SemanticExpressionWalk::all_statement(stmt) {
                        if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                            read_outside.insert(*id);
                        }
                    }
                }
            }
        }

        let mut preserved_before_clear: Vec<SemanticStatement> = Vec::new();
        let mut keep_incremented_count = false;
        for (index, statement) in statements.iter().enumerate() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: defined, .. } = &target.kind else {
                continue;
            };
            if !read_outside.contains(defined) {
                continue;
            }

            if *defined == incremented_id {
                keep_incremented_count = true;
            } else if index != increment_index {
                preserved_before_clear.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: value.clone(),
                    },
                    evidence: statement.evidence.clone(),
                });
            }
        }

        *folded += 1;
        let evidence = statements[increment_index].evidence.clone();
        let mut output: Vec<SemanticStatement> = Vec::new();
        if keep_incremented_count {
            let count_call = SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: Some(MethodKey::new(list_type.clone(), "get_Count")),
                    display_name: Arc::from("get_Count"),
                    receiver: Some(Arc::new(unique_receiver.clone())),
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
                ty: TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: evidence.clone(),
            };
            output.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(incremented_expr.clone()),
                    value: Arc::new(count_call),
                },
                evidence: evidence.clone(),
            });
        }

        for kept in preserved_before_clear {
            output.push(kept);
        }

        let clear_call = SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(list_type.clone(), "Clear")),
                display_name: Arc::from("Clear"),
                receiver: Some(Arc::new(unique_receiver.clone())),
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
                ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        };
        output.push(SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(clear_call),
            },
            evidence: evidence.clone(),
        });
        output.push(SemanticStatement {
            kind: SemanticStatementKind::Branch {
                target_block: branch_false_block,
            },
            evidence: branch_evidence,
        });
        Some(output)
    }

    /// 递增和 `if (x < 1)` 中间常夹着身份拷贝、以及 `nzcv = compare(x, 1)`。
    /// 那些局部只服务这条尾巴，整段仍是 `Clear`。
    fn is_clear_tail_noise(statement: &SemanticStatement, incremented_id: i32) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };

        if let SemanticExpressionKind::Local { id, .. } = &value.kind
            && *id == incremented_id
        {
            return true;
        }

        if let SemanticExpressionKind::Local { id, .. } = &target.kind
            && *id == incremented_id
        {
            return false;
        }

        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                let lower = name.to_ascii_lowercase();
                (lower.contains("compare") || lower.contains("cmp"))
                    && Self::mentions_local_expression(value, incremented_id)
            }
            SemanticExpressionKind::Binary { .. } => {
                Self::mentions_local_expression(value, incremented_id)
            }
            _ => false,
        }
    }

    fn mentions_local_expression(expression: &SemanticExpression, id: i32) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { id: local_id, .. } => *local_id == id,
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::mentions_local_expression(left, id)
                    || Self::mentions_local_expression(right, id)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|argument| Self::mentions_local_expression(argument, id)),
            _ => false,
        }
    }

    fn unique_list_usage(
        method: &SemanticMethod,
        definitions: &Definitions,
    ) -> (Option<Arc<SemanticExpression>>, Option<TypeKey>) {
        let mut receiver: Option<Arc<SemanticExpression>> = None;
        let mut ty: Option<TypeKey> = None;
        let mut ambiguous = false;
        let default_list =
            || TypeKey::new("mscorlib.dll", "System.Collections.Generic", "List`1");
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                let SemanticExpressionKind::Call {
                    method: call_method,
                    display_name,
                    receiver: Some(call_receiver),
                    ..
                } = &expression.kind
                else {
                    return;
                };
                let name: &str = call_method
                    .as_ref()
                    .map(|method| method.name.as_ref())
                    .unwrap_or(display_name.as_ref());
                if !matches!(
                    name,
                    "get_Count" | "get_Item" | "Add" | "Clear"
                ) {
                    return;
                }

                let list_type = if let Some(declared) = call_method
                    .as_ref()
                    .map(|method| &method.declaring_type)
                    .filter(|declared| Self::is_list(declared))
                {
                    declared.clone()
                } else if matches!(&call_receiver.kind, SemanticExpressionKind::Field { .. }) {
                    Self::field_list_type(call_receiver).unwrap_or_else(default_list)
                } else {
                    default_list()
                };
                let canonical = Self::canonical_list_receiver(call_receiver, definitions);
                match &receiver {
                    None => {
                        receiver = Some(canonical);
                        ty = Some(list_type);
                    }
                    Some(existing) => {
                        if !Self::same_list_receiver(existing, &canonical) {
                            ambiguous = true;
                        } else if matches!(&canonical.kind, SemanticExpressionKind::Field { .. })
                            && !matches!(&existing.kind, SemanticExpressionKind::Field { .. })
                        {
                            receiver = Some(canonical);
                        }
                    }
                }
            });
        }

        if ambiguous {
            (None, None)
        } else {
            (receiver, ty)
        }
    }

    fn canonical_list_receiver(
        receiver: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = receiver.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return current;
            };
            let Some(definition) = definitions.get(id) else {
                return current;
            };
            let next = match &definition.kind {
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Local { .. } => definition.clone(),
                _ => current.clone(),
            };
            let same_as_local = matches!(
                &next.kind,
                SemanticExpressionKind::Local { id: next_id, .. } if *next_id == *id
            );
            let is_field = matches!(&next.kind, SemanticExpressionKind::Field { .. });
            current = next;
            if same_as_local || is_field {
                return current;
            }
        }

        current
    }

    pub(crate) fn same_list_receiver(
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: left_id, .. },
                SemanticExpressionKind::Local { id: right_id, .. },
            ) => left_id == right_id,
            (
                SemanticExpressionKind::Parameter {
                    index: left_index,
                    ..
                },
                SemanticExpressionKind::Parameter {
                    index: right_index,
                    ..
                },
            ) => left_index == right_index,
            (
                SemanticExpressionKind::Field {
                    key: left_key,
                    receiver: left_receiver,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: right_key,
                    receiver: right_receiver,
                    ..
                },
            ) => {
                left_key.name == right_key.name
                    && TypeKey::same_definition(
                        &left_key.declaring_type,
                        &right_key.declaring_type,
                    )
                    && match (left_receiver, right_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_list_receiver(a, b),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    fn try_clear_destination(
        dest: &SemanticExpression,
        lists: &Lists,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let default_list =
            || TypeKey::new("mscorlib.dll", "System.Collections.Generic", "List`1");
        match &dest.kind {
            SemanticExpressionKind::Local { id, .. } => {
                let list_type = lists.get(id).cloned().unwrap_or_else(default_list);
                Some((Arc::new(dest.clone()), list_type))
            }
            SemanticExpressionKind::Parameter { .. } => {
                let list_type = match &dest.ty {
                    TypeConstraint::ManagedReference {
                        ty: Some(typed), ..
                    } if Self::is_list(typed) => typed.clone(),
                    _ => default_list(),
                };
                Some((Arc::new(dest.clone()), list_type))
            }
            SemanticExpressionKind::Field { .. }
                if !matches!(dest.ty, TypeConstraint::ManagedValue { .. }) =>
            {
                let list_type = Self::field_list_type(dest).unwrap_or_else(default_list);
                Some((Arc::new(dest.clone()), list_type))
            }
            _ => None,
        }
    }

    fn is_compound_part_self_increment(value: &SemanticExpression, local_id: i32) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return false;
        };
        let op = operator.as_ref();
        if op != "+" && op != "add" {
            return false;
        }
        (Self::is_one(left) && Self::is_self_compound_part(right, local_id))
            || (Self::is_one(right) && Self::is_self_compound_part(left, local_id))
    }

    fn is_self_compound_part(expression: &SemanticExpression, local_id: i32) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() < 2 {
            return false;
        }
        let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
            return false;
        };
        *id == local_id && Self::is_one(&arguments[1])
    }

    fn is_less_than_one(condition: &SemanticExpression, local_id: i32) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &left.kind else {
            return false;
        };
        if *id != local_id {
            return false;
        }
        let op = operator.as_ref();
        (matches!(op, "<" | "lt" | "cmp.lt") && Self::is_one(right))
            || (matches!(op, "<=" | "le" | "cmp.le")
                && (Self::is_zero(right) || Self::is_one(right)))
    }

    fn is_one(expression: &SemanticExpression) -> bool {
        Self::is_offset(expression, 1)
    }

    fn is_increment(
        expression: &SemanticExpression,
        definitions: Option<&Definitions>,
    ) -> bool {
        let deref = if matches!(&expression.kind, SemanticExpressionKind::Local { .. }) {
            definitions.map(|definitions| {
                SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)
            })
        } else {
            None
        };
        let current: &SemanticExpression = deref.as_deref().unwrap_or(expression);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return false;
        };
        let op = operator.as_ref();
        (op == "+" || op == "add") && (Self::is_one(left) || Self::is_one(right))
    }

    fn field_list_type(field: &SemanticExpression) -> Option<TypeKey> {
        match &field.ty {
            TypeConstraint::ManagedReference {
                ty: Some(ty), ..
            } if Self::is_list(ty) => Some(ty.clone()),
            _ => None,
        }
    }

    fn size_offset_collection_receiver(
        receiver: &SemanticExpression,
        lists: &Lists,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        match &receiver.kind {
            SemanticExpressionKind::Local { id, .. } => lists
                .get(id)
                .map(|ty| (Arc::new(receiver.clone()), ty.clone())),
            SemanticExpressionKind::Field { .. } => {
                let SemanticExpressionKind::Field { key, .. } = &receiver.kind else {
                    return None;
                };
                Self::field_size_offset_collection_type(receiver).map(|ty| {
                    let _ = key;
                    (Arc::new(receiver.clone()), ty)
                })
            }
            _ => None,
        }
    }

    fn field_size_offset_collection_type(field: &SemanticExpression) -> Option<TypeKey> {
        match &field.ty {
            TypeConstraint::ManagedReference { ty: Some(ty), .. }
                if Self::is_size_offset_collection(ty) =>
            {
                Some(ty.clone())
            }
            _ => None,
        }
    }

    /// `List<T>` / `Stack<T>` 的 `_size` 都在偏移 24。不能把 Queue / Dictionary 收进来。
    fn is_size_offset_collection(ty: &TypeKey) -> bool {
        WellKnownBclMembers::has_inlined_count_at_list_size_offset(ty)
    }

    pub fn is_list(ty: &TypeKey) -> bool {
        let name = CompilerGeneratedNames::nested_simple_name(&ty.name);
        (name.starts_with("List`") || name.starts_with("List<") || name == "List`1")
            && (ty.namespace.is_empty() || ty.namespace.as_ref() == "System.Collections.Generic")
    }

    pub fn is_offset(expression: &SemanticExpression, expected: i64) -> bool {
        if !matches!(expression.kind, SemanticExpressionKind::Constant { .. }) {
            return false;
        }
        SemanticConstants::try_int64(expression) == Some(expected)
    }

    fn list_locals(method: &SemanticMethod) -> Lists {
        let mut lists: Lists = IndexMap::new();
        let mut assignments_by_local: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut direct_calls: IndexMap<i32, TypeKey> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assignments_by_local
                    .entry(*id)
                    .or_default()
                    .push(value.clone());
                Self::collect(value, &mut direct_calls);
            } else {
                for expression in Self::expressions(statement) {
                    Self::collect(&expression, &mut direct_calls);
                }
            }
        }

        // 先登记「直接由明确尺寸集合构造/字段/调用定义」且没有冲突定义的局部，再经拷贝与条件选择做不动点传播。
        for _round in 0..8 {
            let mut changed = false;
            let local_ids: Vec<i32> = assignments_by_local.keys().copied().collect();
            for local_id in local_ids {
                if lists.contains_key(&local_id) {
                    continue;
                }
                let values = &assignments_by_local[&local_id];
                if let Some(resolved) =
                    Self::try_resolve_all_size_offset_definitions(local_id, values, &lists)
                {
                    lists.insert(local_id, resolved);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // 兜底保留：局部直接作为 List<T>/Stack<T> 实例方法的接收者使用时照常登记。
        for (local_id, ty) in &direct_calls {
            lists.entry(*local_id).or_insert_with(|| ty.clone());
        }

        // 若某局部在部分路径上仅来自直接调用接收者种子，再通过纯拷贝链传播给后继副本。
        let copies: Vec<(i32, i32)> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|statement| match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(&value.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    let target_id = match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!(),
                    };
                    let source_id = match &value.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => unreachable!(),
                    };
                    Some((target_id, source_id))
                }
                _ => None,
            })
            .collect();
        for _round in 0..8 {
            let mut changed = false;
            for (target, source) in &copies {
                let Some(target_defs) = assignments_by_local.get(target) else {
                    continue;
                };
                let Some(ty) = lists.get(source) else {
                    continue;
                };
                let all_neutral = target_defs.iter().all(|rhs| {
                    Self::is_neutral_collection_init(rhs)
                        || (matches!(&rhs.kind, SemanticExpressionKind::Local { id, .. }
                            if *id == *target || lists.contains_key(id)))
                        || Self::direct_size_offset_collection_type(rhs).is_some()
                });
                if all_neutral && !lists.contains_key(target) {
                    lists.insert(*target, ty.clone());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        lists
    }

    fn try_resolve_all_size_offset_definitions(
        local_id: i32,
        values: &[Arc<SemanticExpression>],
        known: &Lists,
    ) -> Option<TypeKey> {
        let mut first: Option<TypeKey> = None;
        let mut heterogeneous = false;
        let mut saw_concrete = false;
        let icollection = icollection_type();
        for rhs in values {
            if Self::is_neutral_collection_init(rhs) {
                continue;
            }
            if matches!(&rhs.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) {
                continue;
            }
            let (rhs_type, rhs_heterogeneous) =
                Self::try_extract_size_offset_type(rhs, local_id, known)?;
            saw_concrete = true;
            if rhs_heterogeneous || rhs_type == icollection {
                heterogeneous = true;
            } else if first.is_none() {
                first = Some(rhs_type);
            } else if first.as_ref() != Some(&rhs_type) {
                heterogeneous = true;
            }
        }
        if !saw_concrete {
            return None;
        }
        Some(if heterogeneous || first.is_none() {
            icollection
        } else {
            first.unwrap()
        })
    }

    fn try_extract_size_offset_type(
        expression: &Arc<SemanticExpression>,
        self_local_id: i32,
        known: &Lists,
    ) -> Option<(TypeKey, bool)> {
        if let Some(direct) = Self::direct_size_offset_collection_type(expression) {
            return Some((direct, false));
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(from_local) = known.get(id)
        {
            return Some((from_local.clone(), *from_local == icollection_type()));
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "cselect" | "ssa.select")
            && arguments.len() == 3
        {
            let is_neutral_or_self = |expr: &SemanticExpression| {
                Self::is_neutral_collection_init(&Arc::new(expr.clone()))
                    || matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if *id == self_local_id)
            };
            let true_neutral = is_neutral_or_self(&arguments[1]);
            let false_neutral = is_neutral_or_self(&arguments[2]);
            if true_neutral && false_neutral {
                return None;
            }
            let mut t_key: Option<TypeKey> = None;
            let mut f_key: Option<TypeKey> = None;
            let mut t_het = false;
            let mut f_het = false;
            if !true_neutral {
                let (tk, thet) = Self::try_extract_size_offset_type(
                    &Arc::new(arguments[1].clone()),
                    self_local_id,
                    known,
                )?;
                t_key = Some(tk);
                t_het = thet;
            }
            if !false_neutral {
                let (fk, fhet) = Self::try_extract_size_offset_type(
                    &Arc::new(arguments[2].clone()),
                    self_local_id,
                    known,
                )?;
                f_key = Some(fk);
                f_het = fhet;
            }
            let heterogeneous =
                t_het || f_het || (t_key.is_some() && f_key.is_some() && t_key != f_key);
            let ty = if heterogeneous {
                icollection_type()
            } else {
                t_key.or(f_key).expect("one side concrete")
            };
            return Some((ty, heterogeneous));
        }
        None
    }

    fn is_neutral_collection_init(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Uninitialized" | "Default"))
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Constant {
                    value: khymics_core::ir::ConstValue::Null,
                    ..
                }
            )
            || Self::is_zero(expression)
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if value.is_zero())
    }

    fn direct_size_offset_collection_type(expression: &Arc<SemanticExpression>) -> Option<TypeKey> {
        match &expression.kind {
            SemanticExpressionKind::NewObject { object_type, .. }
                if Self::is_size_offset_collection(object_type) =>
            {
                Some(object_type.clone())
            }
            SemanticExpressionKind::Field { .. } => {
                Self::field_size_offset_collection_type(expression)
            }
            _ => match &expression.ty {
                TypeConstraint::ManagedReference { ty: Some(ty), .. }
                    if Self::is_size_offset_collection(ty) =>
                {
                    Some(ty.clone())
                }
                _ => None,
            },
        }
    }

    fn collect(expression: &Arc<SemanticExpression>, lists: &mut IndexMap<i32, TypeKey>) {
        match &expression.kind {
            SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                ..
            } => {
                if let (Some(receiver_expr), Some(method_key)) =
                    (receiver.as_ref(), method.as_ref())
                    && let SemanticExpressionKind::Local { id, .. } = &receiver_expr.kind
                    && Self::is_size_offset_collection(&method_key.declaring_type)
                {
                    lists
                        .entry(*id)
                        .or_insert_with(|| method_key.declaring_type.clone());
                }
                if let Some(nested) = receiver {
                    Self::collect(nested, lists);
                }
                for argument in arguments.iter() {
                    Self::collect(&Arc::new(argument.clone()), lists);
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::collect(left, lists);
                Self::collect(right, lists);
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::collect(operand, lists),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::collect(receiver, lists),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::collect(array, lists);
                Self::collect(index, lists);
                if let Some(trailing) = second {
                    Self::collect(trailing, lists);
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect(&Arc::new(argument.clone()), lists);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect(&Arc::new(argument.clone()), lists);
                }
            }
            _ => {}
        }
    }

    fn expressions(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => vec![value.clone()],
            SemanticStatementKind::Expression { value } => vec![value.clone()],
            SemanticStatementKind::Return { value: Some(value) } => vec![value.clone()],
            SemanticStatementKind::Throw { value, .. } => vec![value.clone()],
            SemanticStatementKind::ConditionalBranch { condition, .. } => vec![condition.clone()],
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                arguments.iter().map(|arg| Arc::new(arg.clone())).collect()
            }
            _ => Vec::new(),
        }
    }

    fn collection_type(
        receiver: Option<&SemanticExpression>,
        lists: &Lists,
        method: Option<&MethodKey>,
    ) -> Option<TypeKey> {
        match receiver.map(|r| &r.kind) {
            Some(SemanticExpressionKind::Local { id, .. }) => lists.get(id).cloned(),
            Some(SemanticExpressionKind::Field { .. }) => match receiver.unwrap().ty.clone() {
                TypeConstraint::ManagedReference {
                    ty: Some(field_type),
                    ..
                } if WellKnownBclMembers::is_bcl_collection(&field_type) => Some(field_type),
                _ => Self::method_declaring_collection(method),
            },
            Some(SemanticExpressionKind::Parameter { .. }) => match receiver.unwrap().ty.clone() {
                TypeConstraint::ManagedReference {
                    ty: Some(parameter_type),
                    ..
                } if WellKnownBclMembers::is_bcl_collection(&parameter_type) => {
                    Some(parameter_type)
                }
                _ => Self::method_declaring_collection(method),
            },
            _ => Self::method_declaring_collection(method),
        }
    }

    fn method_declaring_collection(method: Option<&MethodKey>) -> Option<TypeKey> {
        let declared = &method?.declaring_type;
        if WellKnownBclMembers::is_bcl_collection(declared) {
            Some(declared.clone())
        } else {
            None
        }
    }

    fn constraint_from_key(
        key: &TypeKey,
        evidence: &EvidenceSet,
        field_lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> TypeConstraint {
        let int_ty =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };
        match key.full_name().as_str() {
            "System.Boolean" => int_ty(1, Signedness::Unsigned, false),
            "System.Byte" => int_ty(8, Signedness::Unsigned, false),
            "System.SByte" => int_ty(8, Signedness::Signed, false),
            "System.Char" => int_ty(16, Signedness::Unsigned, true),
            "System.UInt16" => int_ty(16, Signedness::Unsigned, false),
            "System.Int16" => int_ty(16, Signedness::Signed, false),
            "System.UInt32" => int_ty(32, Signedness::Unsigned, false),
            "System.Int32" => int_ty(32, Signedness::Signed, false),
            "System.UInt64" => int_ty(64, Signedness::Unsigned, false),
            "System.Int64" => int_ty(64, Signedness::Signed, false),
            "System.Single" => TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            "System.Double" => TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            },
            "System.String" => TypeConstraint::ManagedReference {
                ty: Some(key.clone()),
                evidence: evidence.clone(),
            },
            _ => {
                if field_lookup.is_some_and(|l| l.find_instance_field(key, 0, None).is_some()) {
                    TypeConstraint::ManagedValue {
                        ty: key.clone(),
                        evidence: evidence.clone(),
                    }
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(key.clone()),
                        evidence: evidence.clone(),
                    }
                }
            }
        }
    }
}

fn with_call_type_and_method_owned(
    call: &SemanticExpression,
    ty: TypeConstraint,
    method: Option<MethodKey>,
) -> SemanticExpression {
    let SemanticExpressionKind::Call {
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
        ..
    } = &call.kind
    else {
        return call.clone();
    };
    SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method,
            display_name: display_name.clone(),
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
        ty,
        evidence: call.evidence.clone(),
    }
}
