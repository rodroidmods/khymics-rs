//! Port of `Khymics.Decompiler/Semantics/BoundHelperFolding.cs`.
//!
//! NOTE(port): Rust `RuntimeIntrinsic` has NO `operation` field (IR TODO in
//! `semantic_ir.rs`), so every C# gate on `RuntimeIntrinsic.Operation` is
//! degraded to a name check via `RuntimeOperation::try_parse_intrinsic`
//! (the family convention). Where the name gate cannot distinguish (the
//! operation is carried by HelperWrapperBinder binding, not the name), the
//! arm simply never fires — same net effect as the C# when the intrinsic is
//! bound under a non-canonical name. `FoldAtomics` additionally needs an
//! `Arc<dyn IInstanceFieldLookup>`; the borrowed lookup in the landed
//! signature cannot be upgraded, so that refinement stays a NOTE (raw
//! `Field`/`ArrayElement` locations still fold, exactly like the C#
//! `ResolveAtomicLocation` first branch).

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, ManagedArrayType, MemoryFenceKind,
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::access_path_facts::AccessPathFacts;
use super::access_path_resolver::AccessPathResolver;
use super::caught_exception_load_folding::is_begin_catch;
use super::linear_address::AddressEvaluator;
use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

#[derive(Clone, Debug)]
pub struct BoundHelperFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 已绑定 helper 的折叠：把 `call.unknown`（运行期绑定的 helper 调用）
/// 按 `Operation` 改写成一等的 fence / 丢弃 / 真调用。
pub struct BoundHelperFolding;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

const INTERLOCKED_TYPE_ASSEMBLY: &str = "mscorlib.dll";

fn operation_of(expression: &SemanticExpression) -> Option<RuntimeOperation> {
    expression.runtime_operation()
}

fn with_type(expression: &SemanticExpression, ty: TypeConstraint) -> SemanticExpression {
    SemanticExpression {
        kind: expression.kind.clone(),
        ty,
        evidence: expression.evidence.clone(),
    }
}

impl BoundHelperFolding {
    /// C# `ApplyEarly`：记忆屏障转 `MemoryFence`；无用 helper 语句丢弃；
    /// 已解析的 metadata 用法 / 数组元素加载 / `GetExecutingAssembly` 改写。
    pub fn apply_early(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> BoundHelperFoldingResult {
        let folded = std::cell::Cell::new(0i32);
        let definitions = SemanticDefinitions::collect(&method);
        let declaring_type = method.method.declaring_type.clone();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                // 记忆屏障（il2cpp_codegen_memory_barrier）：Expression 或 Assign
                // 形态都改成一等的 MemoryFence 语句。
                let value = match &statement.kind {
                    SemanticStatementKind::Expression { value }
                    | SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
                    _ => None,
                };
                if let Some(value) = &value
                    && let Some(op) = operation_of(value)
                {
                    match op {
                        RuntimeOperation::MemoryBarrier => {
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::MemoryFence {
                                    kind: MemoryFenceKind::Full,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            folded.set(folded.get() + 1);
                            changed = true;
                            continue;
                        }
                        RuntimeOperation::ReadMemoryBarrier => {
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::MemoryFence {
                                    kind: MemoryFenceKind::Acquire,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            folded.set(folded.get() + 1);
                            changed = true;
                            continue;
                        }
                        _ => {}
                    }
                }

                // 丢弃型：MetadataInit / Nullitor(p) / ArrayStoreCheck(array, value)
                if matches!(statement.kind, SemanticStatementKind::Expression { .. })
                    && let Some(op) = value.as_ref().and_then(|v| operation_of(v))
                    && matches!(
                        op,
                        RuntimeOperation::MetadataInit
                            | RuntimeOperation::NullCheck
                            | RuntimeOperation::ArrayStoreCheck
                    )
                {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                // Assign 形态的逐臂改写。
                if let SemanticStatementKind::Assign { target, value: raw } = &statement.kind
                    && let Some(op) = operation_of(raw)
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                {
                    let target_id = *target_id;
                    let intrinsic_args: Arc<[SemanticExpression]> = match &raw.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                            arguments.clone()
                        }
                        _ => Arc::from(Vec::new()),
                    };
                    match op {
                        RuntimeOperation::NullCheck => {
                            if let Some(checked) = intrinsic_args.first() {
                                let new_target =
                                    if matches!(target.ty, TypeConstraint::Unknown { .. }) {
                                        Arc::new(with_type(target, checked.ty.clone()))
                                    } else {
                                        target.clone()
                                    };
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: new_target,
                                        value: Arc::new(checked.clone()),
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                                folded.set(folded.get() + 1);
                                changed = true;
                                continue;
                            }
                        }
                        RuntimeOperation::MetadataInit => {
                            if let Some(slot) = intrinsic_args.first()
                                && Self::is_resolved_usage(slot, &definitions)
                            {
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: Arc::new(with_type(target, slot.ty.clone())),
                                        value: Arc::new(slot.clone()),
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                                folded.set(folded.get() + 1);
                                changed = true;
                                continue;
                            }
                        }
                        RuntimeOperation::ArrayElementLoad => {
                            if intrinsic_args.len() >= 2 {
                                let (array_expr, index_expr) =
                                    (intrinsic_args[0].clone(), intrinsic_args[1].clone());
                                let element_type = Self::element_type_of_array(
                                    &array_expr,
                                    raw.ty.clone(),
                                    lookup,
                                    &declaring_type,
                                );
                                let element_access = Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::ArrayElement {
                                        array: Arc::new(array_expr),
                                        index: Arc::new(index_expr),
                                        second: None,
                                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                                    },
                                    ty: element_type.clone(),
                                    evidence: raw.evidence.clone(),
                                });
                                let new_target =
                                    if matches!(target.ty, TypeConstraint::Unknown { .. }) {
                                        Arc::new(with_type(target, element_type))
                                    } else {
                                        target.clone()
                                    };
                                let _ = target_id;
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: new_target,
                                        value: element_access,
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                                folded.set(folded.get() + 1);
                                changed = true;
                                continue;
                            }
                        }
                        RuntimeOperation::GetExecutingAssembly => {
                            let asm_type = TypeConstraint::ManagedReference {
                                ty: Some(Self::assembly_type()),
                                evidence: raw.evidence.clone(),
                            };
                            let asm_call = Self::assembly_call(raw, asm_type.clone());
                            let new_target = if matches!(target.ty, TypeConstraint::Unknown { .. })
                            {
                                Arc::new(with_type(target, asm_type))
                            } else {
                                target.clone()
                            };
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: new_target,
                                    value: asm_call,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            folded.set(folded.get() + 1);
                            changed = true;
                            continue;
                        }
                        _ => {}
                    }
                }

                // 嵌套形态的 GetExecutingAssembly / ArrayElementLoad。
                if SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| {
                        matches!(
                            operation_of(node),
                            Some(
                                RuntimeOperation::GetExecutingAssembly
                                    | RuntimeOperation::ArrayElementLoad
                            )
                        )
                    })
                {
                    let declaring = declaring_type.clone();
                    let mapped = SemanticExpressionRewrite::statement(
                        statement,
                        &|expression: ExprRef| match operation_of(&expression) {
                            Some(RuntimeOperation::GetExecutingAssembly) => {
                                folded.set(folded.get() + 1);
                                let asm_type = TypeConstraint::ManagedReference {
                                    ty: Some(Self::assembly_type()),
                                    evidence: expression.evidence.clone(),
                                };
                                Self::assembly_call(&expression, asm_type)
                            }
                            Some(RuntimeOperation::ArrayElementLoad) => {
                                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                                    &expression.kind
                                else {
                                    return expression;
                                };
                                if arguments.len() < 2 {
                                    return expression;
                                }
                                folded.set(folded.get() + 1);
                                let element_type = Self::element_type_of_array(
                                    &arguments[0],
                                    expression.ty.clone(),
                                    lookup,
                                    &declaring,
                                );
                                Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::ArrayElement {
                                        array: Arc::new(arguments[0].clone()),
                                        index: Arc::new(arguments[1].clone()),
                                        second: None,
                                        extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                                    },
                                    ty: element_type,
                                    evidence: expression.evidence.clone(),
                                })
                            }
                            _ => expression,
                        },
                        false,
                    );
                    changed |= mapped != *statement;
                    statements.push(mapped);
                    continue;
                }

                statements.push(statement.clone());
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

        if rewritten.is_empty() {
            BoundHelperFoldingResult { method, folded: 0 }
        } else {
            let kept = SemanticReachability::keep_reachable(&method, &rewritten);
            BoundHelperFoldingResult {
                method: kept,
                folded: folded.get(),
            }
        }
    }

    /// C# `ApplyLate`：丢弃无人再读的 void helper 赋值。
    pub fn apply_late(method: SemanticMethod) -> BoundHelperFoldingResult {
        let folded = std::cell::Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let blocks_by_id: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();

        for block in &method.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                let drop = match &statement.kind {
                    SemanticStatementKind::Expression { value } => {
                        Self::is_void_helper(operation_of(value))
                    }
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        Self::is_void_helper(operation_of(value))
                            && !Self::has_reachable_read_after(&blocks_by_id, block, index, id)
                    }
                    _ => false,
                };
                if !drop {
                    kept.push(statement.clone());
                }
            }

            if kept.len() != block.statements.len() {
                folded.set(folded.get() + (block.statements.len() - kept.len()) as i32);
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(kept),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            BoundHelperFoldingResult { method, folded: 0 }
        } else {
            let kept = SemanticReachability::keep_reachable(&method, &rewritten);
            BoundHelperFoldingResult {
                method: kept,
                folded: folded.get(),
            }
        }
    }

    /// C# `FoldAtomics`：`CompareExchange` / `Exchange` helper 改写成
    /// `Interlocked.*` 调用。
    /// NOTE(port): 线性地址 -> 字段的精炼需要
    /// `Arc<dyn IInstanceFieldLookup>`（`AccessPathResolver::new`），借用的
    /// `lookup` 无法升级，故该分支跳过（与 C# `ResolveAtomicLocation` 的
    /// Field/ArrayElement 直通分支等价，原样返回 null）。
    pub fn fold_atomics(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> BoundHelperFoldingResult {
        if lookup.is_none()
            || !method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .flat_map(SemanticExpressionWalk::all_statement)
                .any(|node| {
                    matches!(
                        operation_of(&node),
                        Some(RuntimeOperation::CompareExchange | RuntimeOperation::Exchange)
                    )
                })
        {
            return BoundHelperFoldingResult { method, folded: 0 };
        }

        let facts = Arc::new(AccessPathFacts::new(&method, None));
        let evaluator = std::cell::RefCell::new(AddressEvaluator::new(facts));
        // NOTE(port): resolver needs Arc lookup; see header. The linear
        // evaluator above does not need the lookup; field refinement via
        // `AccessPathResolver` stays unavailable for the borrowed lookup.
        let resolver_none: std::cell::RefCell<Option<AccessPathResolver>> =
            std::cell::RefCell::new(None);
        let folded = std::cell::Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                evaluator.borrow_mut().use_site = Some((block.id, index as i32));
                evaluator.borrow_mut().statement = Some(statement.clone());
                let mapped = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: ExprRef| match Self::try_fold_atomic(
                        &expression,
                        &mut *evaluator.borrow_mut(),
                        resolver_none.borrow_mut().as_mut(),
                    ) {
                        Some(call) => {
                            folded.set(folded.get() + 1);
                            call
                        }
                        None => expression,
                    },
                    false,
                );
                changed |= mapped != *statement;
                statements.push(mapped);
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

        if folded.get() == 0 {
            BoundHelperFoldingResult { method, folded: 0 }
        } else {
            let kept = SemanticReachability::keep_reachable(&method, &rewritten);
            BoundHelperFoldingResult {
                method: kept,
                folded: folded.get(),
            }
        }
    }

    fn try_fold_atomic(
        expression: &SemanticExpression,
        evaluator: &mut AddressEvaluator,
        resolver: Option<&mut AccessPathResolver>,
    ) -> Option<ExprRef> {
        let op = operation_of(expression)?;
        if !matches!(
            op,
            RuntimeOperation::CompareExchange | RuntimeOperation::Exchange
        ) {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return None;
        };
        let expected = if op == RuntimeOperation::CompareExchange {
            3
        } else {
            2
        };
        if arguments.len() < expected {
            return None;
        }
        let location = Self::resolve_atomic_location(
            &arguments[0],
            evaluator,
            resolver,
            &expression.evidence,
        )?;
        let target_type = location.ty.clone();
        let by_ref_type = Self::atomic_by_ref_type(&target_type, &expression.evidence);
        let method_name = if op == RuntimeOperation::CompareExchange {
            "CompareExchange"
        } else {
            "Exchange"
        };
        let mut call_args: Vec<SemanticExpression> = vec![
            (*location).clone(),
            (*Self::coerce_null_constant(&Arc::new(arguments[1].clone()), &target_type)).clone(),
        ];
        let mut param_types: Vec<TypeConstraint> = vec![by_ref_type, target_type.clone()];
        if op == RuntimeOperation::CompareExchange {
            call_args.push(
                (*Self::coerce_null_constant(&Arc::new(arguments[2].clone()), &target_type))
                    .clone(),
            );
            param_types.push(target_type.clone());
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(Self::interlocked_type(), method_name)),
                display_name: Arc::from(method_name),
                receiver: None,
                arguments: Arc::from(call_args),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(param_types),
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
            ty: target_type,
            evidence: expression.evidence.clone(),
        }))
    }

    fn resolve_atomic_location(
        address: &SemanticExpression,
        evaluator: &mut AddressEvaluator,
        resolver: Option<&mut AccessPathResolver>,
        evidence: &EvidenceSet,
    ) -> Option<ExprRef> {
        if matches!(
            address.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return Some(Arc::new(address.clone()));
        }
        let address_arc = Arc::new(address.clone());
        let (linear, _) = evaluator.evaluate(&address_arc);
        let linear = linear?;
        // NOTE(port): without an Arc lookup the resolver refinement is
        // unavailable; raw linear addresses fall through to null (see header).
        let _ = evidence;
        let resolved = resolver?.resolve(
            &linear,
            &TypeConstraint::Unknown {
                evidence: evidence.clone(),
            },
            evidence,
        )?;
        if matches!(
            resolved.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) {
            Some(resolved)
        } else {
            None
        }
    }

    fn assembly_call(intrinsic: &SemanticExpression, asm_type: TypeConstraint) -> ExprRef {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(
                    Self::assembly_type(),
                    "GetExecutingAssembly",
                )),
                display_name: Arc::from("GetExecutingAssembly"),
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
            ty: asm_type,
            evidence: intrinsic.evidence.clone(),
        })
    }

    pub fn interlocked_type() -> TypeKey {
        TypeKey::new(INTERLOCKED_TYPE_ASSEMBLY, "System.Threading", "Interlocked")
    }

    pub fn assembly_type() -> TypeKey {
        TypeKey::new(INTERLOCKED_TYPE_ASSEMBLY, "System.Reflection", "Assembly")
    }

    pub fn is_void_helper(operation: Option<RuntimeOperation>) -> bool {
        matches!(
            operation,
            Some(
                RuntimeOperation::WriteBarrier
                    | RuntimeOperation::MetadataInit
                    | RuntimeOperation::ClassInit
                    | RuntimeOperation::TypeInit
            )
        )
    }

    /// 已解析 usage 判定：`metadata..` intrinsic、字符串常量，或（经定义链）
    /// 指向这两者之一；`select` 两臂都要已解析。
    pub fn is_resolved_usage(expression: &SemanticExpression, definitions: &Definitions) -> bool {
        let mut visiting: IndexSet<i32> = IndexSet::new();
        let mut memo: IndexMap<i32, bool> = IndexMap::new();
        Self::is_resolved_usage_inner(expression, definitions, &mut visiting, &mut memo, 0)
    }

    fn is_resolved_usage_inner(
        expression: &SemanticExpression,
        definitions: &Definitions,
        visiting: &mut IndexSet<i32>,
        memo: &mut IndexMap<i32, bool>,
        depth: i32,
    ) -> bool {
        if depth >= 32 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                Self::is_resolved_usage_inner(&arguments[1], definitions, visiting, memo, depth + 1)
                    && Self::is_resolved_usage_inner(
                        &arguments[2],
                        definitions,
                        visiting,
                        memo,
                        depth + 1,
                    )
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("metadata."),
            SemanticExpressionKind::Constant {
                value: ConstValue::Str(_),
                ..
            } => true,
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(cached) = memo.get(id) {
                    return *cached;
                }
                let Some(definition) = definitions.get(id) else {
                    return false;
                };
                if matches!(definition.kind, SemanticExpressionKind::Local { .. }) {
                    return false;
                }
                if !visiting.insert(*id) {
                    return false;
                }
                let definition = definition.clone();
                let result = Self::is_resolved_usage_inner(
                    &definition,
                    definitions,
                    visiting,
                    memo,
                    depth + 1,
                );
                visiting.shift_remove(id);
                memo.insert(*id, result);
                result
            }
            _ => false,
        }
    }

    pub fn element_type_of_array(
        array_expression: &SemanticExpression,
        fallback: TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        declaring_type: &TypeKey,
    ) -> TypeConstraint {
        let predicate = |key: &TypeKey| {
            lookup.and_then(|lookup| lookup.is_value_type(key, Some(declaring_type)))
        };
        ManagedArrayType::try_element_with(&array_expression.ty, Some(&predicate))
            .unwrap_or(fallback)
    }

    pub fn coerce_null_constant(
        argument: &Arc<SemanticExpression>,
        target_type: &TypeConstraint,
    ) -> ExprRef {
        if matches!(target_type, TypeConstraint::ManagedReference { .. })
            && SemanticConstants::try_int64(argument) == Some(0)
        {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::Null,
                    written_to_register: false,
                },
                ty: target_type.clone(),
                evidence: argument.evidence.clone(),
            })
        } else {
            argument.clone()
        }
    }

    /// 原子 location 的 by-ref 类型（C# `TryFoldAtomic` 的 targetType switch）。
    pub fn atomic_by_ref_type(
        target_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> TypeConstraint {
        let by_ref = |assembly: &str, namespace: &str, name: &str| TypeConstraint::ManagedByRef {
            ty: Some(TypeKey::new(assembly, namespace, name)),
            evidence: evidence.clone(),
            direction: khymics_core::ir::ByRefDirection::Ref,
            erased_reference: false,
        };
        match target_type {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                TypeConstraint::ManagedByRef {
                    ty: Some(key.clone()),
                    evidence: evidence.clone(),
                    direction: khymics_core::ir::ByRefDirection::Ref,
                    erased_reference: false,
                }
            }
            TypeConstraint::ManagedValue { ty: key, .. } => TypeConstraint::ManagedByRef {
                ty: Some(key.clone()),
                evidence: evidence.clone(),
                direction: khymics_core::ir::ByRefDirection::Ref,
                erased_reference: false,
            },
            TypeConstraint::Integer {
                width: 32,
                signedness: khymics_core::ir::Signedness::Unsigned,
                ..
            } => by_ref("mscorlib.dll", "System", "UInt32"),
            TypeConstraint::Integer { width: 32, .. } => by_ref("mscorlib.dll", "System", "Int32"),
            TypeConstraint::Integer {
                width: 64,
                signedness: khymics_core::ir::Signedness::Unsigned,
                ..
            } => by_ref("mscorlib.dll", "System", "UInt64"),
            TypeConstraint::Integer { width: 64, .. } => by_ref("mscorlib.dll", "System", "Int64"),
            TypeConstraint::Float { width: 32, .. } => by_ref("mscorlib.dll", "System", "Single"),
            TypeConstraint::Float { width: 64, .. } => by_ref("mscorlib.dll", "System", "Double"),
            _ => by_ref("mscorlib.dll", "System", "Object"),
        }
    }

    /// 起始块在 `assignIndex` 之后是否还有对该局部的可达读取
    /// （`__cxa_begin_catch(x0)` 的 personality 操作数不计入）。
    pub fn has_reachable_read_after(
        blocks_by_id: &IndexMap<i32, SemanticBlock>,
        start_block: &SemanticBlock,
        assign_index: usize,
        local_id: i32,
    ) -> bool {
        if Self::scan_block(start_block, assign_index + 1, local_id) {
            return true;
        }
        // Re-scan to learn whether the start block killed the local.
        let killed_in_start = Self::scan_block_killed(start_block, assign_index + 1, local_id);
        if killed_in_start {
            return false;
        }
        let mut visited: IndexSet<i32> = IndexSet::new();
        let mut work: Vec<i32> = SemanticReachability::successors(start_block);
        while let Some(block_id) = work.pop() {
            if !visited.insert(block_id) {
                continue;
            }
            let Some(block) = blocks_by_id.get(&block_id) else {
                continue;
            };
            if Self::scan_block(block, 0, local_id) {
                return true;
            }
            if Self::scan_block_killed(block, 0, local_id) {
                continue;
            }
            work.extend(SemanticReachability::successors(block));
        }
        false
    }

    fn scan_block(block: &SemanticBlock, from_index: usize, target_id: i32) -> bool {
        let (read, _killed) = Self::scan_block_inner(block, from_index, target_id);
        read
    }

    fn scan_block_killed(block: &SemanticBlock, from_index: usize, target_id: i32) -> bool {
        Self::scan_block_inner(block, from_index, target_id).1
    }

    fn scan_block_inner(block: &SemanticBlock, from_index: usize, target_id: i32) -> (bool, bool) {
        for statement in block.statements.iter().skip(from_index) {
            let all = SemanticExpressionWalk::all_statement(statement);
            // `__cxa_begin_catch` 的操作数是 personality 机器，不算读取。
            let mut personality_operands: IndexSet<usize> = IndexSet::new();
            for node in &all {
                if is_begin_catch(node) {
                    let arguments: Vec<ExprRef> = match &node.kind {
                        SemanticExpressionKind::Call { arguments, .. } => {
                            arguments.iter().map(|a| Arc::new(a.clone())).collect()
                        }
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                            arguments.iter().map(|a| Arc::new(a.clone())).collect()
                        }
                        _ => Vec::new(),
                    };
                    for argument in &arguments {
                        for inner in SemanticExpressionWalk::all(Some(argument)) {
                            personality_operands.insert(Arc::as_ptr(&inner) as usize);
                        }
                    }
                }
            }
            for local_node in &all {
                let SemanticExpressionKind::Local { id, .. } = &local_node.kind else {
                    continue;
                };
                if *id != target_id
                    || personality_operands.contains(&(Arc::as_ptr(local_node) as usize))
                    || (matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if Arc::ptr_eq(target, local_node)))
                {
                    continue;
                }
                return (true, false);
            }
            if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == target_id))
            {
                return (false, true);
            }
        }
        (false, false)
    }
}
