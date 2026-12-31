//! Port of `Khymics.Decompiler/Semantics/RgctxTypeFolding.cs`.
//!
//! 把共享泛型里的 `load(klass->rgctx_data[i])` / `load(method->rgctx_data[i])`
//! 收成已经落地的 `metadata.type` / `metadata.method`。
//! 非共享方法的 TypeInfo 在 GOT usage 槽里，lowering 就能写成 typeof。共享泛型没有
//! 那条槽，codegen 按 libil2cpp `il2cpp_rgctx_data` 从隐藏 `MethodInfo*`
//! 走到膨胀类。`klass->rgctx_data` 查类型 token，`method->rgctx_data`
//! 查方法 token。偏移来自画像；对不上就原样留着。
//! 必须在 `ClassInitGuardFolding` 之后跑：过早收成 typeof 会让 Init 钻石的 klass 根变成 usage，守卫认不出来。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IStaticFieldLookup, MetadataUsageBinding, MetadataUsageKind};

#[derive(Clone, Debug)]
pub struct RgctxTypeFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl RgctxTypeFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RgctxTableKind {
    Method,
    Class,
}

pub struct RgctxTypeFolding;

impl RgctxTypeFolding {
    /// 约束调用项解出的方法：在证据里记一笔，调用折叠据此按约束调用协议认（见 `MetadataUsageBinding.constrained_call`）。
    pub const CONSTRAINED_CALL_RULE: &str = "rgctx.constrained";

    pub fn constrained_evidence(evidence: &EvidenceSet) -> EvidenceSet {
        evidence.add(EvidenceRef::new(
            EvidenceSourceKind::Derived,
            EvidenceConfidence::Fact,
            Self::CONSTRAINED_CALL_RULE,
            "IL2CPP_RGCTX_DATA_CONSTRAINED",
        ))
    }

    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IStaticFieldLookup>,
    ) -> RgctxTypeFoldingResult {
        let Some(lookup) = lookup else {
            return RgctxTypeFoldingResult::new(method, 0);
        };
        let Some(pointer) = lookup.pointer_size() else {
            return RgctxTypeFoldingResult::new(method, 0);
        };
        if pointer <= 0 {
            return RgctxTypeFoldingResult::new(method, 0);
        }

        let mut current = method.clone();
        let mut total_folded = 0i32;
        for _round in 0..3 {
            let definitions = SemanticDefinitions::collect_seeing_through_copies(&current);
            let packed_locals = Self::collect_packed_pair_locals(&current, &definitions);
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let folded = Cell::new(0i32);
            for block in &current.blocks {
                let mut statements: Vec<SemanticStatement> =
                    Vec::with_capacity(block.statements.len());
                let mut changed = false;
                for statement in block.statements.iter() {
                    let next = Self::rewrite_statement(
                        statement,
                        &current.method,
                        &definitions,
                        lookup,
                        pointer,
                        &packed_locals,
                        &folded,
                    );
                    if next != *statement {
                        changed = true;
                    }
                    statements.push(next);
                }
                if changed {
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            Arc::from(statements),
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }

            if folded.get() == 0 {
                break;
            }
            total_folded += folded.get();
            current = SemanticReachability::keep_reachable(&current, &rewritten);
        }

        if total_folded == 0 {
            RgctxTypeFoldingResult::new(method, 0)
        } else {
            RgctxTypeFoldingResult::new(current, total_folded)
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
        pointer: i64,
        packed_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        let rebuild = |kind: SemanticStatementKind| SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        };
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                rebuild(SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_expression(
                        value,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
                })
            }
            SemanticStatementKind::Expression { value } => {
                rebuild(SemanticStatementKind::Expression {
                    value: Self::rewrite_expression(
                        value,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
                })
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                rebuild(SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expression(
                        value,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    )),
                })
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => rebuild(SemanticStatementKind::Throw {
                value: Self::rewrite_expression(
                    value,
                    method,
                    definitions,
                    lookup,
                    pointer,
                    packed_locals,
                    folded,
                ),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            }),
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => rebuild(SemanticStatementKind::ConditionalBranch {
                condition: Self::rewrite_expression(
                    condition,
                    method,
                    definitions,
                    lookup,
                    pointer,
                    packed_locals,
                    folded,
                ),
                true_block: *true_block,
                false_block: *false_block,
            }),
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => rebuild(SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Self::rewrite_all(
                    arguments,
                    method,
                    definitions,
                    lookup,
                    pointer,
                    packed_locals,
                    folded,
                ),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            }),
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        expressions: &[SemanticExpression],
        method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
        pointer: i64,
        packed_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|expression| {
                    let arc = Arc::new(expression.clone());
                    (*Self::rewrite_expression(
                        &arc,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ))
                    .clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
        pointer: i64,
        packed_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some(usage) = Self::try_usage(
            expression,
            method,
            definitions,
            lookup,
            pointer,
            packed_locals,
        ) {
            folded.set(folded.get() + 1);
            return usage;
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                method: call_method,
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
                let new_receiver = receiver.as_ref().map(|receiver| {
                    Self::rewrite_expression(
                        receiver,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    )
                });
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: call_method.clone(),
                        display_name: display_name.clone(),
                        receiver: new_receiver,
                        arguments: Self::rewrite_all(
                            arguments,
                            method,
                            definitions,
                            lookup,
                            pointer,
                            packed_locals,
                            folded,
                        ),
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
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = receiver.as_ref().map(|receiver| {
                    Self::rewrite_expression(
                        receiver,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    )
                });
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: new_receiver,
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_expression(
                        left,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
                    right: Self::rewrite_expression(
                        right,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_expression(
                        operand,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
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
                    arguments: Self::rewrite_all(
                        arguments,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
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
                    array: Self::rewrite_expression(
                        array,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
                    index: Self::rewrite_expression(
                        index,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
                    second: second.as_ref().map(|trailing| {
                        Self::rewrite_expression(
                            trailing,
                            method,
                            definitions,
                            lookup,
                            pointer,
                            packed_locals,
                            folded,
                        )
                    }),
                    extra_indices: extra_indices.clone(),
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
                    arguments: Self::rewrite_all(
                        arguments,
                        method,
                        definitions,
                        lookup,
                        pointer,
                        packed_locals,
                        folded,
                    ),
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
        }
    }

    fn try_usage(
        expression: &Arc<SemanticExpression>,
        method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
        pointer: i64,
        packed_locals: &HashSet<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        if let Some(sibling) =
            Self::try_packed_pair_sibling(expression, method, definitions, lookup, pointer)
        {
            return Some(sibling);
        }

        // ldp 一次搬两个指针槽。整颗 load.compound 是 Type+Method 一对；
        // 收成 typeof 会让 load.compound_part(..., 1) 丢掉表身份。
        // 高半槽的读已经记在 packedLocals 里时，整颗对留着给邻槽解析。
        if Self::is_packed_compound_load(expression, definitions, packed_locals) {
            return None;
        }

        // 先按"表达式本身就是槽读"试：槽 0 是 `load(table)`，一实参 load 与 methodPointer 的再读长得一样，
        // 先剥的话会把表指针当成槽、把 `method->rgctx_data` 当成第 7 槽。本身对不上再剥一层 methodPointer。
        if let Some(direct) =
            Self::try_usage_of(expression, expression, method, definitions, lookup, pointer)
        {
            return Some(direct);
        }

        let peeled = Self::peel_method_pointer_load(expression, definitions, lookup);
        if Arc::ptr_eq(&peeled, expression) {
            return None;
        }
        Self::try_usage_of(&peeled, expression, method, definitions, lookup, pointer)
    }

    /// `ldp xN, xM, [rgctx, #i * ptr]` 的高半：`load.compound_part(load.compound(table, i*ptr), 1)` 是槽 `i+1`。
    fn try_packed_pair_sibling(
        expression: &Arc<SemanticExpression>,
        method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
        pointer: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" || arguments.len() < 2 {
            return None;
        }
        let lane = SemanticConstants::try_int64(&arguments[1])?;
        if lane != 1 {
            return None;
        }

        let evidence = expression.evidence.clone();
        if let Some((table, slot_offset)) = Self::try_match_load(&arguments[0], definitions)
            && slot_offset >= 0
            && pointer > 0
            && slot_offset % pointer == 0
            && slot_offset / pointer <= i32::MAX as i64 - lane
            && let Some((inner, rgctx_offset)) = Self::try_match_load(&table, definitions)
            && let Some(owner_method) =
                Self::try_method_info_owner(&inner, method, definitions, lookup)
            && let Some(packed) = Self::binding_for_table(
                &owner_method,
                (slot_offset / pointer + lane) as i32,
                &inner,
                rgctx_offset,
                definitions,
                lookup,
            )
            && !packed.display_name.trim().is_empty()
        {
            return Some(Self::usage_expression(&packed, &expression.ty, &evidence));
        }

        Self::adjacent_usage_after_type_fold(
            &arguments[0],
            lane as i32,
            method,
            definitions,
            lookup,
            &expression.ty,
            &evidence,
        )
    }

    fn adjacent_usage_after_type_fold(
        type_value: &SemanticExpression,
        delta: i32,
        method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(&Arc::new(type_value.clone()), definitions);
        if !Self::is_type_usage(&current) {
            return None;
        }

        let (table, slot) = Self::try_unique_type_slot(&current, method, lookup)?;
        if slot + delta < 0 {
            return None;
        }

        let adjacent = match table {
            RgctxTableKind::Method => lookup.find_rgctx_slot(method, slot + delta),
            RgctxTableKind::Class => {
                lookup.find_class_rgctx_slot(&method.declaring_type, slot + delta)
            }
        }?;
        if adjacent.display_name.is_empty() {
            return None;
        }
        Some(Self::usage_expression(&adjacent, ty, evidence))
    }

    fn try_unique_type_slot(
        type_usage: &SemanticExpression,
        method: &MethodKey,
        lookup: &dyn IStaticFieldLookup,
    ) -> Option<(RgctxTableKind, i32)> {
        let mut found = 0;
        let method_limit = 64.max(lookup.rgctx_slot_count(method));
        let class_limit = 64.max(lookup.class_rgctx_slot_count(&method.declaring_type));
        let limit = method_limit.max(class_limit);
        let mut table = RgctxTableKind::Method;
        let mut slot = -1i32;
        for index in 0..limit {
            if index < method_limit
                && let Some(method_slot) = lookup.find_rgctx_slot(method, index)
                && Self::same_type_usage(type_usage, &method_slot)
            {
                found += 1;
                table = RgctxTableKind::Method;
                slot = index;
            }
            if index < class_limit
                && let Some(class_slot) =
                    lookup.find_class_rgctx_slot(&method.declaring_type, index)
                && Self::same_type_usage(type_usage, &class_slot)
            {
                found += 1;
                table = RgctxTableKind::Class;
                slot = index;
            }
        }
        if found == 1 {
            Some((table, slot))
        } else {
            None
        }
    }

    fn same_type_usage(type_usage: &SemanticExpression, slot: &MetadataUsageBinding) -> bool {
        if slot.kind != MetadataUsageKind::Type {
            return false;
        }
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &type_usage.kind else {
            return false;
        };
        if name.as_ref() == Self::usage_name(slot) {
            return true;
        }
        if let (Some(declared), TypeConstraint::ManagedReference { ty: Some(used), .. }) =
            (&slot.ty, &type_usage.ty)
            && declared == used
        {
            return true;
        }
        let display = Self::type_usage_display(name);
        !display.is_empty() && display == slot.display_name.as_ref()
    }

    fn type_usage_display(name: &str) -> &str {
        if let Some(rest) = name.strip_prefix("metadata.type:") {
            rest
        } else if let Some(rest) = name.strip_prefix("typeof:") {
            rest
        } else {
            ""
        }
    }

    fn is_type_usage(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.type:") || name.starts_with("typeof:"))
    }

    fn usage_expression(
        binding: &MetadataUsageBinding,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let evidence = if binding.constrained_call {
            Self::constrained_evidence(evidence)
        } else {
            evidence.clone()
        };
        let name = Self::usage_name(binding);
        if binding.kind == MetadataUsageKind::Type
            && let Some(typed) = &binding.ty
        {
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from(name),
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
                TypeConstraint::ManagedReference {
                    ty: Some(typed.clone()),
                    evidence: evidence.clone(),
                },
                evidence,
            ));
        }

        // 方法项的实例跟着 UsageMethod 走（值是 MethodInfo*，见 SharedGenericUseFolding.UsageInstantiationArgument）。
        let usage_method = binding
            .method
            .clone()
            .filter(|method| method.is_constructed() || method.declaring_type.is_constructed());
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(name),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method,
                usage_field: None,
            },
            ty.clone(),
            evidence,
        ))
    }

    /// `ldp` 高半读过的那些局部：它们的定义是整颗 16 字节 compound，不能先收成单个 Type 槽。
    fn collect_packed_pair_locals(
        method: &SemanticMethod,
        definitions: &Definitions,
    ) -> HashSet<i32> {
        let mut locals: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                    else {
                        continue;
                    };
                    if name.as_ref() != "load.compound_part" || arguments.len() < 2 {
                        continue;
                    }
                    let Some(lane) = SemanticConstants::try_int64(&arguments[1]) else {
                        continue;
                    };
                    if lane < 1 {
                        continue;
                    }
                    if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                        locals.insert(*id);
                    }
                    let derefed =
                        SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
                    if let SemanticExpressionKind::Local { id, .. } = &derefed.kind {
                        locals.insert(*id);
                    }
                }
            }
        }
        locals
    }

    fn is_packed_compound_load(
        expression: &SemanticExpression,
        definitions: &Definitions,
        packed_locals: &HashSet<i32>,
    ) -> bool {
        if !matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
        {
            return false;
        }
        for id in packed_locals {
            if let Some(definition) = definitions.get(id)
                && Self::same_compound_load(definition, expression)
            {
                return true;
            }
        }
        false
    }

    fn same_compound_load(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let (
            SemanticExpressionKind::RuntimeIntrinsic {
                name: left_name,
                arguments: left_args,
                ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: right_name,
                arguments: right_args,
                ..
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        if left_name.as_ref() != "load.compound"
            || right_name.as_ref() != "load.compound"
            || left_args.len() != right_args.len()
            || left_args.is_empty()
        {
            return false;
        }
        if left_args.len() >= 2
            && (SemanticConstants::try_int64(&left_args[1])
                != SemanticConstants::try_int64(&right_args[1])
                || SemanticConstants::try_int64(&left_args[1]).is_none())
        {
            return false;
        }
        if let (
            SemanticExpressionKind::Local { id: left_id, .. },
            SemanticExpressionKind::Local { id: right_id, .. },
        ) = (&left_args[0].kind, &right_args[0].kind)
        {
            return left_id == right_id;
        }
        matches!((&left_args[0].kind, &right_args[0].kind),
            (SemanticExpressionKind::RuntimeIntrinsic { name: a, .. }, SemanticExpressionKind::RuntimeIntrinsic { name: b, .. })
                if a == b)
    }

    fn try_usage_of(
        candidate: &Arc<SemanticExpression>,
        expression: &Arc<SemanticExpression>,
        method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
        pointer: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let (table, slot_offset) = Self::try_match_load(candidate, definitions)?;
        if slot_offset < 0
            || pointer <= 0
            || slot_offset % pointer != 0
            || slot_offset / pointer > i32::MAX as i64
        {
            return None;
        }
        let slot = (slot_offset / pointer) as i32;
        let (inner, rgctx_offset) = Self::try_match_load(&table, definitions)?;
        let owner_method = Self::try_method_info_owner(&inner, method, definitions, lookup)?;
        let binding = Self::binding_for_table(
            &owner_method,
            slot,
            &inner,
            rgctx_offset,
            definitions,
            lookup,
        )?;
        if binding.display_name.trim().is_empty() {
            return None;
        }

        // 内联进来的外部泛型被调方（metadata.method:...，不同于当前方法）：返回含裸泛型形参的绑定时，
        // 绝不可把未实例化的外部形参泄漏进当前方法，留给下游按 usage 槽上的闭合 MethodSpec 实参实例化。
        if &owner_method != method && Self::contains_open_type_parameter_binding(&binding) {
            return None;
        }

        Some(Self::usage_expression(
            &binding,
            &expression.ty,
            &expression.evidence,
        ))
    }

    fn contains_open_type_parameter_binding(binding: &MetadataUsageBinding) -> bool {
        if let Some(ty) = &binding.ty
            && Self::contains_open_type_parameter(ty, 0)
        {
            return true;
        }
        if let Some(m) = &binding.method {
            if Self::contains_open_type_parameter(&m.declaring_type, 0) {
                return true;
            }
            if m.arguments()
                .iter()
                .any(|arg| Self::contains_open_type_parameter(arg, 0))
            {
                return true;
            }
        }
        false
    }

    fn contains_open_type_parameter(key: &TypeKey, depth: i32) -> bool {
        if depth > 16 {
            return false;
        }
        if key.assembly.is_empty() && key.namespace.is_empty() {
            return true;
        }
        key.arguments()
            .iter()
            .any(|arg| Self::contains_open_type_parameter(arg, depth + 1))
    }

    /// 这颗值若是 RGCTX 槽里的类型（`method->rgctx_data[i]` / `klass->rgctx_data[i]`），给出收好的
    /// `metadata.type`；不是槽读、或槽里不是类型时为 null。给在本趟之前就要认出类的趟用（内联 CastclassClass 的被测类）。
    pub fn type_slot(
        expression: &Arc<SemanticExpression>,
        method: &MethodKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IStaticFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let pointer = lookup.pointer_size()?;
        if pointer <= 0 {
            return None;
        }
        let usage =
            Self::try_usage_of(expression, expression, method, definitions, lookup, pointer)?;
        if matches!(&usage.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("metadata.type:"))
            && matches!(usage.ty, TypeConstraint::ManagedReference { .. })
        {
            Some(usage)
        } else {
            None
        }
    }

    /// RGCTX 槽是 MethodInfo* / TypeInfo*。codegen 再 ldr 一次 methodPointer（1 实参 load 或位移 0）。
    /// 剥完之后整棵才能收成 metadata.method。槽 0 自己也是位移 0，不能把表指针误当成槽。
    fn peel_method_pointer_load(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..3 {
            let peeled = Self::try_peel_method_pointer_load(&current, definitions, lookup);
            if Arc::ptr_eq(&peeled, &current) {
                return current;
            }
            current = peeled;
        }
        current
    }

    fn try_peel_method_pointer_load(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
    ) -> Arc<SemanticExpression> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return expression.clone();
        };
        if !matches!(
            name.as_ref(),
            "load.unknown" | "load.compound" | "load.compound_part"
        ) || arguments.is_empty()
        {
            return expression.clone();
        }
        if arguments.len() >= 2 && SemanticConstants::try_int64(&arguments[1]) != Some(0) {
            return expression.clone();
        }

        let inner = Arc::new(arguments[0].clone());
        let Some((table, _)) = Self::try_match_load(&inner, definitions) else {
            return expression.clone();
        };
        let Some((_, rgctx_offset)) = Self::try_match_load(&table, definitions) else {
            return expression.clone();
        };

        let class_table = lookup
            .class_rgctx_data_displacement()
            .is_some_and(|offset| rgctx_offset == offset);
        let method_table = lookup
            .method_info_rgctx_data_displacement()
            .is_some_and(|offset| rgctx_offset == offset);
        if class_table || method_table {
            inner
        } else {
            expression.clone()
        }
    }

    /// `klass->rgctx_data` 用类型 token，`method->rgctx_data` 用方法 token。
    /// 位移相同（少见）时看中间有没有 `method->klass`，两张表绝不混查。
    fn binding_for_table(
        method: &MethodKey,
        slot: i32,
        inner: &Arc<SemanticExpression>,
        rgctx_offset: i64,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
    ) -> Option<MetadataUsageBinding> {
        let mut class_table = lookup
            .class_rgctx_data_displacement()
            .is_some_and(|offset| rgctx_offset == offset);
        let mut method_table = lookup
            .method_info_rgctx_data_displacement()
            .is_some_and(|offset| rgctx_offset == offset);
        if class_table && method_table {
            class_table = Self::is_klass_load_of_method_info(inner, definitions, lookup);
            method_table = !class_table;
        }

        if class_table {
            return lookup.find_class_rgctx_slot(&method.declaring_type, slot);
        }
        if method_table {
            return lookup.find_rgctx_slot(method, slot);
        }
        None
    }

    fn is_klass_load_of_method_info(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
    ) -> bool {
        if let Some(klass_offset) = lookup.method_info_klass_displacement()
            && let Some((method_info, offset)) = Self::try_match_load(expression, definitions)
            && offset == klass_offset
        {
            return Self::is_runtime_method_info(&method_info, definitions)
                || Self::try_metadata_method_key(&method_info, definitions).is_some();
        }
        false
    }

    fn is_runtime_method_info(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        let derefed = SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions);
        matches!(&derefed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("runtime.methodinfo"))
    }

    /// 识别 RGCTX 链的 MethodInfo* 根：既可以是当前方法自身的隐藏 `runtime.methodinfo`，
    /// 也可以是被内联进当前方法体的共享泛型被调方的 `metadata.method:...`。
    fn try_method_info_owner(
        expression: &Arc<SemanticExpression>,
        current_method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
    ) -> Option<MethodKey> {
        Self::try_method_info_owner_depth(expression, current_method, definitions, lookup, 0)
    }

    fn try_method_info_owner_depth(
        expression: &Arc<SemanticExpression>,
        current_method: &MethodKey,
        definitions: &Definitions,
        lookup: &dyn IStaticFieldLookup,
        depth: i32,
    ) -> Option<MethodKey> {
        if depth > 8 {
            return None;
        }
        let current = Self::peel_casts(
            &SemanticDefinitions::deref(expression, definitions),
            definitions,
        );
        if Self::is_runtime_method_info(&current, definitions) {
            return Some(current_method.clone());
        }
        if let Some(owner) = Self::try_metadata_method_key(&current, definitions) {
            return Some(owner);
        }
        let klass_offset = lookup.method_info_klass_displacement()?;
        let (method_info, offset) = Self::try_match_load(&current, definitions)?;
        if offset != klass_offset {
            return None;
        }
        Self::try_method_info_owner_depth(
            &method_info,
            current_method,
            definitions,
            lookup,
            depth + 1,
        )
    }

    fn try_metadata_method_key(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<MethodKey> {
        let current = Self::peel_casts(
            &SemanticDefinitions::deref(expression, definitions),
            definitions,
        );
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, usage_method, ..
        } = &current.kind
        else {
            return None;
        };
        if !name.starts_with("metadata.method:") {
            return None;
        }
        if let Some(bound) = usage_method {
            return Some(bound.clone());
        }

        let mut body = &name["metadata.method:".len()..];
        let mut token: Option<u32> = None;
        if let Some(bracket) = body.rfind("[0x")
            && body.ends_with(']')
        {
            let hex = &body[bracket + 3..body.len() - 1];
            token = u32::from_str_radix(hex, 16).ok();
            body = &body[..bracket];
        }

        let separator = body.rfind("::")?;
        if separator == 0 || separator + 2 >= body.len() {
            return None;
        }
        let type_part = &body[..separator];
        let method_part = &body[separator + 2..];
        let assembly_sep = type_part.find(':')?;
        if assembly_sep == 0 || assembly_sep + 1 >= type_part.len() {
            return None;
        }
        let assembly = &type_part[..assembly_sep];
        let full_type = &type_part[assembly_sep + 1..];
        let parsed_type =
            super::allocation_ctor_folding::type_key_from_full_name(assembly, full_type)
                .unwrap_or_else(|| match full_type.rfind('.') {
                    Some(last_dot) if last_dot > 0 => {
                        TypeKey::new(assembly, &full_type[..last_dot], &full_type[last_dot + 1..])
                    }
                    _ => TypeKey::new(assembly, "", full_type),
                });

        let mut arity = 0;
        let mut method_name = method_part;
        if let Some(backtick) = method_part.rfind('`')
            && backtick > 0
            && let Ok(parsed_arity) = method_part[backtick + 1..].parse::<i32>()
        {
            arity = parsed_arity;
            method_name = &method_part[..backtick];
        }

        Some(
            MethodKey::new(parsed_type, method_name)
                .with_generic_arity(arity)
                .with_token_opt(token),
        )
    }

    fn peel_casts(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..6 {
            current = SemanticDefinitions::deref(&current, definitions);
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && operator.as_ref() == "cast"
            {
                current = operand.clone();
                continue;
            }
            break;
        }
        current
    }

    fn try_match_load(
        expression: &SemanticExpression,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let current = Self::peel_casts(
            &SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions),
            definitions,
        );
        // 指针偏移后的 `[0]` 解引用（如 `cast(cast(metadata.method:...) + 32)[0]`）等价于 `load.unknown(base, 32)`。
        if let SemanticExpressionKind::ArrayElement {
            array: array_expr,
            index: index_expr,
            second: None,
            ..
        } = &current.kind
            && SemanticConstants::try_int64(index_expr) == Some(0)
        {
            if let Some((elem_base, elem_added)) =
                Self::try_address_displacement(array_expr, definitions)
            {
                return Some((elem_base, elem_added));
            }
            return Some((array_expr.clone(), 0));
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(
            name.as_ref(),
            "load.unknown" | "load.compound" | "load.compound_part"
        ) || arguments.is_empty()
        {
            return None;
        }

        if name.as_ref() == "load.compound_part" {
            // load.compound_part(pair, lane)：把 pair 里的第 0/1 槽（每槽 8B）转换成对内层 load.compound 基址的偏移。
            if arguments.len() < 2 {
                return None;
            }
            let lane = SemanticConstants::try_int64(&arguments[1])?;
            if lane != 0 && lane != 1 {
                return None;
            }
            let (pair_base, pair_disp) = Self::try_match_load(&arguments[0], definitions)?;
            return Some((pair_base, pair_disp + lane * 8));
        }

        // 一实参的 `load(table)` 就是第 0 槽（`ldr x0, [x8]`）。
        let mut displacement = 0i64;
        if arguments.len() >= 2 {
            displacement = SemanticConstants::try_int64(&arguments[1])?;
        }

        // 共享泛型常把 `method->klass` 或表槽地址编成先算地址再 ldr：剥开基址上的常量偏移并累加到 displacement。
        if let Some((address_base, added)) =
            Self::try_address_displacement(&arguments[0], definitions)
        {
            return Some((address_base, displacement + added));
        }

        Some((Arc::new(arguments[0].clone()), displacement))
    }

    fn try_address_displacement(
        expression: &SemanticExpression,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let current = Self::peel_casts(
            &SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions),
            definitions,
        );
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "arm64.address_writeback"
            && arguments.len() >= 2
            && let Some(displacement) = SemanticConstants::try_int64(&arguments[1])
            && Self::is_runtime_method_info(&arguments[0], definitions)
        {
            return Some((Arc::new(arguments[0].clone()), displacement));
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && matches!(name.as_ref(), "ptr.add" | "ptr.sub")
            && arguments.len() == 2
        {
            if let Some(right) = SemanticConstants::try_int64(&arguments[1]) {
                return Some((
                    Arc::new(arguments[0].clone()),
                    if name.as_ref() == "ptr.sub" {
                        -right
                    } else {
                        right
                    },
                ));
            }
            if name.as_ref() == "ptr.add"
                && let Some(left) = SemanticConstants::try_int64(&arguments[0])
            {
                return Some((Arc::new(arguments[1].clone()), left));
            }
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
        {
            if let Some(right_value) = SemanticConstants::try_int64(right) {
                return Some((
                    left.clone(),
                    if matches!(operator.as_ref(), "-" | "sub") {
                        -right_value
                    } else {
                        right_value
                    },
                ));
            }
            if matches!(operator.as_ref(), "+" | "add")
                && let Some(left_value) = SemanticConstants::try_int64(left)
            {
                return Some((right.clone(), left_value));
            }
        }

        None
    }

    fn usage_name(usage: &MetadataUsageBinding) -> String {
        let kind = match usage.kind {
            MetadataUsageKind::Type => "type",
            MetadataUsageKind::Method => "method",
            MetadataUsageKind::Field => "field",
            MetadataUsageKind::StringLiteral => "stringliteral",
            MetadataUsageKind::RuntimeGenericContext => "runtimegenericcontext",
            MetadataUsageKind::Unknown => "unknown",
        };
        format!("metadata.{}:{}", kind, usage.display_name)
    }
}

trait WithTokenOpt {
    fn with_token_opt(self, token: Option<u32>) -> Self;
}

impl WithTokenOpt for MethodKey {
    fn with_token_opt(mut self, token: Option<u32>) -> Self {
        if let Some(token) = token {
            self.token = Some(token);
        }
        self
    }
}
