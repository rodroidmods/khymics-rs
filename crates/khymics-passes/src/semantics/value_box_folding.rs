//! Port of `Khymics.Decompiler/Semantics/ValueBoxFolding.cs`（编排 + 已移植子趟；
//! 深层助手见文件内 NOTE(port) 登记）。
//!
//! 把值类型/枚举装箱、拆箱的内联形状收成那个值。
//! 装箱：`call.unknown(load.unknown(type, cast_class), payload)`；拆箱：
//! `call.unknown(obj, load.unknown(type, cast_class))`，随后 `load.unknown` 读出槽里的值。
//! `il2cpp_object_unbox(obj)` 只有一个实参，返回 `(char*)obj + sizeof(Il2CppObject)`；
//! 紧接着的标量 `load` 才是拆出来的值。类型不靠访问宽度猜。
//! 折完之后，只为这次装箱服务的栈槽 `store.unknown` 也一并拿掉。
//!
//! 已移植：`Apply` 编排序列 + 逐块 `Rewrite` 接线（67–132 行）、`TryBox` 多路载荷分支
//! （666–982 行：值类型命中/首字段/φ 汇合/寄存器移位/帧位移多格/汇合地址/溅存）、
//! `Rewrite` 语句与表达式（157–381 行）、`MarkedBox`/`CopiedIntoMerged`（217–233 行）、
//! `BooleanBits`/`TypedAsBoxed`/`AsBoxedEnum`/`FloatingBits`（1006–1120 行）、
//! `IsNonScalarStructBox`（984–998 行）、`LeadingFieldOfWiderValue`（2503–2532 行）、
//! `IsValueOfBoxedType`/`LeadingFieldOwnerOfBoxedType`（2558–2623 行）、
//! `TryJoinedAddressPayload`（2360–2418 行）、`SingleFieldValue`/`SmallStructZero`/
//! `IsSharedEnumOf`/`SharedEnumUnderlying`（3023–3093 行）、`PayloadAddress`（1368–1432 行）、
//! `IsProvablyNonAddressScalar`/`CollectAddressLocals`（2755–2924 行）、
//! `RecoveredPayload`/`FoldRecoveredPayloads`（2626–3015 行）、
//! `FoldWouldBoxProbes`、`AttachInlineUnboxClass`、`EstablishedScalarTypes`、
//! `TryRuntimeUnbox`、`TryLoadOfUnbox`（标量/结构体字段路径）、`FoldUnboxNullable`、
//! `ForwardSharedSlotPayloads`、`DropUnreadObjectUnbox`、`CollectStores`/`BoxedStores`
//! 槽位簿记、`StripConsumedStores`、`MaterializeCarriers`、`FoldElementClassGuard`
//! 及载荷谓词家族（`IsCastClass`/`IsTypeMetadataLoad`/`IsScalarPayload` 等）。
//! NOTE(port): 仍余两处精确缺口（见各函数注）：(1) `Operation` 字段在 Rust IR 不存在，
//! `call.Operation is null/Box` 以 intrinsic 分类承担，未分类的 `call.unknown` 按 C#
//! `null` 处理，`RecoveredPayload` 额外要求已标 Box；(2) `Analysis.Origins.OriginScope`
//! 支已接线（`CollectAddressLocals` 与 `IsProvablyNonAddressScalar` 的 definite-address
//! 短路）；(3) `JumpTableSwitchProvider.TableOf` 在 Rust 无对应类型，switch 事实传播保留 NOTE。

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, ManagedArrayType, MemoryRegion, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, SyntheticNoreturn, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::fully_shared_value_folding::FullySharedValueFolding;
use super::integer_strength_folding::IntegerStrengthFolding;
use super::primitive_value_field_folding::PrimitiveValueFieldFolding;
use super::proposal_verifier::ProposalVerifier;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_forwarding::SemanticForwarding;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    IInstanceFieldLookup, IStaticFieldLookup, is_two_register_aggregate,
};
use super::value_image_decoding::ValueImageDecoding;
use super::writeback_folding::STORE_WRITEBACK;

#[derive(Clone, Debug)]
pub struct ValueBoxFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl ValueBoxFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

fn boxed_object() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System", "Object")
}

pub struct ValueBoxFolding;

impl ValueBoxFolding {
    pub fn apply(
        method: SemanticMethod,
        layout: Option<&dyn IStaticFieldLookup>,
        _jump_tables: Option<&JumpTableRegistry>,
    ) -> ValueBoxFoldingResult {
        let Some(layout) = layout else {
            return ValueBoxFoldingResult::new(method, 0);
        };
        let cast_class = layout.cast_class_displacement();

        // would_box_to_non_null(klass, buffer) 和 value_box 的实参顺序一样，
        // 但结果是 bool（tbz w0, #0），不是装出来的对象。先收成空检查，
        // 否则下面会把槽地址当成装箱载荷。
        let folded = Cell::new(0i32);
        let mut method = method;
        method = Self::attach_inline_unbox_class(
            &method,
            layout.class_element_class_displacement(),
            &folded,
        );
        method = Self::fold_would_box_probes(&method, &folded);
        let mut forwarded = folded.get();
        method = Self::forward_shared_slot_payloads(method, &mut forwarded);
        folded.set(forwarded);
        method =
            Self::fold_unbox_nullable(&method, &Self::single_assignments_exact(&method), &folded);

        let assignments = Self::single_assignments_exact(&method);
        let every = Self::every_assignment(&method);
        let mut stores = Self::collect_stores(&method, &assignments, &every);
        let mut consumed: HashSet<i32> = HashSet::new();
        let value_types =
            Self::established_scalar_types(&method, &assignments, layout, _jump_tables);
        let addressed = Self::payload_address_consumers(&method, &assignments);
        let address_locals = Self::collect_address_locals(&method);
        let declaring_type = method.method.declaring_type.clone();
        let instance_lookup: Option<&dyn IInstanceFieldLookup> = layout_as_instance(layout);

        // 逐块 Rewrite（C# 67–132 行）：拆箱地址 / 已证不返回的 raise 调用外，
        // 每条语句逐句走 Rewrite（TryBox 等）。
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let facts: HashMap<String, TypeKey> =
                value_types.get(&block.id).cloned().unwrap_or_default();
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                // 拆箱结果当地址交给指针形参：它是载荷的地址，不是那颗对象（见 PayloadAddressConsumers）。
                let addressed_carrier = matches!(&statements[index].kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if addressed.contains(id)));
                if addressed_carrier {
                    if let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                        && let Some(address) = Self::payload_address(
                            value,
                            &assignments,
                            instance_lookup,
                            &declaring_type,
                        )
                    {
                        let target = target.clone();
                        statements[index] = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target,
                                value: address,
                            },
                            evidence: statements[index].evidence.clone(),
                        };
                        changed = true;
                        folded.set(folded.get() + 1);
                    }
                    continue;
                }

                // 块以这次调用已证不返回收尾：它是 RaiseInvalidCastException(obj, klass) 一类的抛出 helper。
                // 实参形状和 UnBox(obj, klass) 一样，但 UnBox 会返回——调用本身不当拆箱收掉，只折它的实参。
                let raised_next = index + 1 < statements.len()
                    && matches!(
                        statements[index + 1].kind,
                        SemanticStatementKind::Throw { .. }
                    )
                    && SyntheticNoreturn::is_terminator(&statements[index + 1])
                    && matches!(&statements[index].kind, SemanticStatementKind::Expression { value }
                        if matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }));
                let next = if raised_next {
                    match &statements[index].kind {
                        SemanticStatementKind::Expression { value } => {
                            let arguments = Self::rewrite_arguments(
                                &value.kind,
                                &method,
                                &assignments,
                                &mut stores,
                                &mut consumed,
                                cast_class,
                                layout,
                                instance_lookup,
                                &facts,
                                &address_locals,
                                &folded,
                            );
                            SemanticStatement {
                                kind: SemanticStatementKind::Expression {
                                    value: Self::with_runtime_arguments(value, arguments),
                                },
                                evidence: statements[index].evidence.clone(),
                            }
                        }
                        _ => statements[index].clone(),
                    }
                } else {
                    Self::rewrite_statement(
                        &statements[index],
                        &method,
                        &assignments,
                        &mut stores,
                        &mut consumed,
                        cast_class,
                        layout,
                        instance_lookup,
                        &facts,
                        &address_locals,
                        &folded,
                    )
                };
                if next == statements[index] {
                    continue;
                }
                statements[index] = next;
                changed = true;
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

        let mut boxed = if folded.get() == 0 {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        boxed =
            Self::drop_unread_object_unbox(&boxed, &stores.folded_unbox_locals.clone(), &folded);
        boxed = Self::materialize_carriers(&boxed, &stores, &assignments, &folded);
        boxed = Self::strip_consumed_stores(&boxed, &consumed, &stores, &assignments, &folded);
        boxed = Self::fold_element_class_guard(
            &boxed,
            layout.class_element_class_displacement(),
            &folded,
        );
        let cleaned = super::dead_local_elimination::DeadLocalElimination::drop_unused_pure_loads(
            boxed, None,
        );
        if folded.get() == 0 {
            ValueBoxFoldingResult::new(method, 0)
        } else {
            ValueBoxFoldingResult::new(cleaned, folded.get())
        }
    }

    /// 几个循环共用同一个栈格装箱：每处都是 `t = 值; Box(klass, &t)`，栈格被恢复成一个多次赋值的局部。
    /// 同一块里紧挨着的上一次赋值（中间没有别的调用碰过它）就是这次装的值。
    pub fn forward_shared_slot_payloads(
        method: SemanticMethod,
        folded: &mut i32,
    ) -> SemanticMethod {
        let cell = Cell::new(*folded);
        let result = Self::forward_shared_slot_payloads_pub(&method, &cell);
        *folded = cell.get();
        result
    }

    fn forward_shared_slot_payloads_pub(
        method: &SemanticMethod,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let mut writes: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *writes.entry(*id).or_insert(0) += 1;
                }
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut forwarded = 0i32;
        for block in &method.blocks {
            let mut latest: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let mut next = statements[index].clone();
                let replaced = Cell::new(false);
                // 装箱结果落在汇合变量上时不动：各路径的载荷要在汇合点一起解。
                let merged = matches!(&next.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if writes.get(id).copied().unwrap_or(0) > 1));
                if !merged {
                    next = khymics_core::ir::SemanticExpressionMap::map_statement(
                        &next,
                        &|expression| {
                            let SemanticExpressionKind::RuntimeIntrinsic {
                                name, arguments, ..
                            } = &expression.kind
                            else {
                                return expression;
                            };
                            if !Self::is_box_like_name(name) || arguments.len() < 2 {
                                return expression;
                            }
                            let SemanticExpressionKind::Local { id: slot_id, .. } =
                                &arguments[1].kind
                            else {
                                return expression;
                            };
                            if writes.get(slot_id).copied().unwrap_or(0) <= 1 {
                                return expression;
                            }
                            let Some(value) = latest.get(slot_id) else {
                                return expression;
                            };
                            replaced.set(true);
                            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                            new_arguments[1] = SemanticExpression::clone(&*value);
                            Self::with_runtime_arguments(&expression, Arc::from(new_arguments))
                        },
                    );
                }
                if replaced.get() {
                    statements[index] = next.clone();
                    changed = true;
                    forwarded += 1;
                }

                // 栈格也可能经 store 或被调方改写：碰到任何 store 或调用就全部作废。
                if matches!(next.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    || SemanticExpressionWalk::all_statement(&next)
                        .iter()
                        .any(|node| Self::is_call(node))
                {
                    latest.clear();
                }

                if let SemanticStatementKind::Assign {
                    target,
                    value: assigned_value,
                } = &next.kind
                    && let SemanticExpressionKind::Local {
                        id: assigned_id, ..
                    } = &target.kind
                {
                    let stale: Vec<i32> = latest
                        .iter()
                        .filter(|(_key, entry_value)| {
                            matches!(&entry_value.kind, SemanticExpressionKind::Local { id, .. } if id == assigned_id)
                        })
                        .map(|(key, _value)| *key)
                        .collect();
                    for key in stale {
                        latest.remove(&key);
                    }
                    latest.remove(assigned_id);
                    if matches!(
                        assigned_value.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Constant { .. }
                    ) {
                        latest.insert(*assigned_id, assigned_value.clone());
                    }
                }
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

        if forwarded == 0 {
            method.clone()
        } else {
            folded.set(folded.get() + forwarded);
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn is_call(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
        ) || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("call."))
    }

    /// C# `FoldRecoveredPayloads`（2968–3015 行）：帧槽恢复之后再看一遍装箱载荷。
    pub fn fold_recovered_payloads(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ValueBoxFoldingResult {
        let assignments = Self::single_assignments_exact(&method);
        let address_locals = Self::collect_address_locals(&method);
        let context = method.method.declaring_type.clone();
        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let source = statements[index].clone();
                let next = SemanticExpressionRewrite::statement(
                    &source,
                    &|expression: Arc<SemanticExpression>| {
                        let Some(payload) = Self::recovered_payload(
                            &expression,
                            Some(&context),
                            lookup,
                            &assignments,
                            Some(&address_locals),
                        ) else {
                            return expression;
                        };
                        folded.set(folded.get() + 1);
                        let two_register =
                            matches!(payload.ty, TypeConstraint::ManagedValue { .. })
                                && lookup.is_some_and(|lookup| {
                                    is_two_register_aggregate(
                                        lookup.try_classify_value_type_return(&payload.ty).as_ref(),
                                    )
                                });
                        if matches!(
                            payload.ty,
                            TypeConstraint::Integer { .. }
                                | TypeConstraint::Float { .. }
                                | TypeConstraint::Unknown { .. }
                        ) || two_register
                        {
                            Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::Unary {
                                    operator: Arc::from("box"),
                                    operand: payload,
                                },
                                TypeConstraint::ManagedReference {
                                    ty: Some(boxed_object()),
                                    evidence: expression.evidence.clone(),
                                },
                                expression.evidence.clone(),
                            ))
                        } else {
                            payload
                        }
                    },
                    false,
                );
                if !next.ptr_eq(&statements[index]) {
                    statements[index] = next;
                    changed = true;
                }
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
            ValueBoxFoldingResult::new(method, 0)
        } else {
            ValueBoxFoldingResult::new(
                SemanticReachability::keep_reachable(&method, &rewritten),
                folded.get(),
            )
        }
    }

    fn fold_unbox_nullable(
        method: &SemanticMethod,
        assignments: &Definitions,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            for index in 0..statements.len() {
                let SemanticStatementKind::Expression { value } = &statements[index].kind else {
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                else {
                    continue;
                };
                if arguments.len() < 3 || !Self::is_box_like_name(name) {
                    continue;
                }
                // 操作已标成 IsInst/CastClass/Box 的不是 UnBoxNullable。
                if matches!(name.as_ref(), "isinst" | "castclass" | "box")
                    || matches!(
                        value.runtime_operation(),
                        Some(
                            super::runtime_operations::RuntimeOperation::IsInst
                                | super::runtime_operations::RuntimeOperation::CastClass
                                | super::runtime_operations::RuntimeOperation::Box
                        )
                    )
                {
                    continue;
                }
                let (obj, klass, storage) = (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                    Arc::new(arguments[2].clone()),
                );
                let Some(nullable) = Self::nullable_class(&klass, assignments) else {
                    continue;
                };
                if matches!(
                    Self::unwrap(&obj, assignments).kind,
                    SemanticExpressionKind::Constant { .. }
                ) || Self::is_type_metadata_load(&Self::unwrap(&obj, assignments), assignments)
                {
                    continue;
                }
                if matches!(
                    Self::unwrap(&storage, assignments).kind,
                    SemanticExpressionKind::Constant { .. }
                ) || Self::is_type_metadata_load(
                    &Self::unwrap(&storage, assignments),
                    assignments,
                ) {
                    continue;
                }

                let evidence = statements[index].evidence.clone();
                statements[index] = SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: Arc::from("store.compound"),
                        arguments: Arc::from(vec![
                            SemanticExpression::new(
                                SemanticExpressionKind::Unary {
                                    operator: Arc::from("cast"),
                                    operand: obj,
                                },
                                TypeConstraint::ManagedValue {
                                    ty: nullable,
                                    evidence: evidence.clone(),
                                },
                                evidence.clone(),
                            ),
                            (*storage).clone(),
                            SemanticExpression::constant(
                                khymics_core::ir::ConstValue::I64(0),
                                TypeConstraint::Integer {
                                    width: 64,
                                    signedness: khymics_core::ir::Signedness::Signed,
                                    evidence: evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence.clone(),
                            ),
                        ]),
                        access_width: 0,
                        value_count: 0,
                        zero_from: 0,
                    },
                    evidence,
                };
                folded.set(folded.get() + 1);
            }

            if statements != block.statements.as_ref() {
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

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn payload_address_consumers(
        method: &SemanticMethod,
        assignments: &Definitions,
    ) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } = &node.kind
                    else {
                        continue;
                    };
                    if parameter_types.is_empty() {
                        continue;
                    }
                    for index in 0..arguments.len().min(parameter_types.len()) {
                        if matches!(parameter_types[index], TypeConstraint::NativePointer { .. })
                            && let SemanticExpressionKind::Local { id, .. } = &arguments[index].kind
                            && let Some(value) = assignments.get(id)
                            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if Self::is_unbox_name(name))
                        {
                            result.insert(*id);
                        }
                    }
                }
            }
        }
        result
    }

    fn is_unbox_name(name: &str) -> bool {
        name == "unbox" || name.ends_with(".unbox") || name.contains("unbox")
    }

    /// C# `CollectAddressLocals`（2849–2924 行）：整方法里任何可能持有栈帧/对象/内部指针的局部。
    pub(crate) fn collect_address_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut address_locals: HashSet<i32> = HashSet::new();
        let mut assigned_ids: HashSet<i32> = HashSet::new();
        let mut assign_edges: Vec<(i32, Arc<SemanticExpression>)> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigned_ids.insert(*id);
                }
            }
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local {
                    id: target_id,
                    preferred_name,
                    ..
                } = &target.kind
                else {
                    continue;
                };
                assign_edges.push((*target_id, value.clone()));
                let named_sp = matches!(preferred_name.as_deref(), Some("sp"));
                let pointer_typed = matches!(
                    target.ty,
                    TypeConstraint::ManagedReference { .. }
                        | TypeConstraint::ManagedByRef { .. }
                        | TypeConstraint::ManagedValue { .. }
                        | TypeConstraint::NativePointer { .. }
                );
                if named_sp
                    || pointer_typed
                    || Self::has_definite_address_form(value)
                    || Self::looks_directly_address_like(value, &assigned_ids)
                {
                    address_locals.insert(*target_id);
                }
            }
        }
        let mut changed = true;
        let mut round = 0;
        while changed && round < 8 {
            changed = false;
            round += 1;
            for (target_id, value) in &assign_edges {
                if address_locals.contains(target_id) {
                    continue;
                }
                let mentions =
                    SemanticExpressionWalk::all(Some(value))
                        .iter()
                        .any(|node| match &node.kind {
                            SemanticExpressionKind::Local { id, .. } => address_locals.contains(id),
                            _ => false,
                        });
                if mentions {
                    address_locals.insert(*target_id);
                    changed = true;
                }
            }
        }
        address_locals
    }

    /// `LooksDirectlyAddressLike`（2910–2923 行）。`WritebackFolding.AddressWriteback` 即
    /// `arm64.address_writeback`；`RuntimeOperation.Unbox` 以 intrinsic 分类承担。
    fn looks_directly_address_like(
        expression: &Arc<SemanticExpression>,
        assigned_ids: &HashSet<i32>,
    ) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Local {
                    id, preferred_name, ..
                } => match preferred_name.as_deref() {
                    Some("sp") => true,
                    Some("x29") => !assigned_ids.contains(id),
                    _ => false,
                },
                SemanticExpressionKind::Parameter { .. } => {
                    ByRefParameterAccessFolding::is_by_ref(node)
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    matches!(
                        name.as_ref(),
                        "ptr.add"
                            | "ptr.subtract"
                            | "frame.slot"
                            | "unknown"
                            | "arm64.address_writeback"
                            | STORE_WRITEBACK
                    ) || Self::is_unbox_operation(node)
                }
                _ => matches!(
                    node.ty,
                    TypeConstraint::ManagedReference { .. }
                        | TypeConstraint::ManagedByRef { .. }
                        | TypeConstraint::ManagedValue { .. }
                        | TypeConstraint::NativePointer { .. }
                ),
            })
    }

    /// `il2cpp_codegen_would_box_to_non_null(klass, objBuffer)`（2021.2–6000 函数体没变）：
    /// 值类型恒为真，可空值类型看 `HasValue`，引用类型看缓冲里的指针。共享泛型把 `t is not null`
    /// 编成这次调用，再用 `tbz w0, #0` 测返回值。
    fn fold_would_box_probes(method: &SemanticMethod, folded: &Cell<i32>) -> SemanticMethod {
        let mut probes: HashMap<i32, (Arc<SemanticExpression>, Arc<SemanticExpression>)> =
            HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let is_probe = matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && Self::try_would_box(value).is_some());
                if is_probe {
                    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                        unreachable!()
                    };
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        unreachable!()
                    };
                    if probes.contains_key(id) {
                        continue;
                    }
                    let (type_token, buffer) = Self::try_would_box(value).unwrap();
                    probes.insert(*id, (type_token, buffer));
                    continue;
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && probes.contains_key(id)
                {
                    probes.remove(id);
                }
            }
        }

        if probes.is_empty() {
            return method.clone();
        }

        // x0 在合流处留下的拷贝（`x0#929 = x0#289`，没人读）不算用了探测的结果。
        let method = super::dead_local_elimination::DeadLocalElimination::apply(method.clone());
        let mut other: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::ConditionalBranch { condition, .. } = &statement.kind
                    && let Some((probed, _)) = Self::try_bool_probe(condition)
                    && probes.contains_key(&probed)
                {
                    continue;
                }

                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id: defined_id, .. } = &target.kind
                    && probes.contains_key(defined_id)
                {
                    Self::note_other_locals(statement, Some(*defined_id), &probes, &mut other);
                    continue;
                }

                Self::note_other_locals(statement, None, &probes, &mut other);
            }
        }

        for id in &other {
            probes.remove(id);
        }
        if probes.is_empty() {
            return method;
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && probes.contains_key(id)
                {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &statement.kind
                    && let Some((probed, null_when_true)) = Self::try_bool_probe(condition)
                    && let Some((type_token, buffer)) = probes.get(&probed)
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: Self::null_probe(
                                type_token,
                                buffer,
                                null_when_true,
                                &statement.evidence,
                            ),
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }

                statements.push(statement.clone());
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

        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn note_other_locals(
        statement: &SemanticStatement,
        excluded: Option<i32>,
        probes: &HashMap<i32, (Arc<SemanticExpression>, Arc<SemanticExpression>)>,
        other: &mut HashSet<i32>,
    ) {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && Some(*id) != excluded
                && probes.contains_key(id)
            {
                other.insert(*id);
            }
        }
    }

    fn try_would_box(
        call: &SemanticExpression,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &call.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "call.unknown" | "box")
            || arguments.len() < 2
            || !Self::is_type_token(&arguments[0])
        {
            return None;
        }
        Some((
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
        ))
    }

    fn is_type_token(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.type")
                || name.starts_with("metadata.candidate:")
                || name.as_ref() == "typeof")
    }

    /// 返回值进了 `w0` 再 `tbz/tbnz`：`(flag & 1) == 0` 或直接和 0 比。
    /// `null_when_true` 为真时，条件成立表示「装出来会是 null」。
    fn try_bool_probe(condition: &Arc<SemanticExpression>) -> Option<(i32, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        if Self::is_zero(right)
            && let Some(local) = Self::try_flag(left)
        {
            return Some((local, operator.as_ref() == "=="));
        }
        if Self::is_zero(left)
            && let Some(local) = Self::try_flag(right)
        {
            return Some((local, operator.as_ref() == "=="));
        }
        None
    }

    fn try_flag(expression: &SemanticExpression) -> Option<i32> {
        let mut current = expression;
        if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
            && matches!(operator.as_ref(), "truncate" | "cast")
        {
            current = operand;
        }
        if let SemanticExpressionKind::Local { id, .. } = &current.kind {
            return Some(*id);
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if operator.as_ref() != "&" {
            return None;
        }
        if Self::is_one(right)
            && let SemanticExpressionKind::Local { id, .. } = &left.kind
        {
            return Some(*id);
        }
        if Self::is_one(left)
            && let SemanticExpressionKind::Local { id, .. } = &right.kind
        {
            return Some(*id);
        }
        None
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if Self::is_small_integer(value, 0))
    }

    fn is_one(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if Self::is_small_integer(value, 1))
    }

    fn is_small_integer(value: &khymics_core::ir::ConstValue, expected: i32) -> bool {
        use khymics_core::ir::ConstValue;
        match value {
            ConstValue::U8(v) => *v as i32 == expected,
            ConstValue::I8(v) => *v as i32 == expected,
            ConstValue::I16(v) => *v as i32 == expected,
            ConstValue::U16(v) => *v as i32 == expected,
            ConstValue::I32(v) => *v == expected,
            ConstValue::U32(v) => *v as i64 == expected as i64,
            ConstValue::I64(v) => *v == expected as i64,
            ConstValue::U64(v) => *v == expected as u64,
            ConstValue::Bool(v) => (*v as i32) == expected,
            ConstValue::Char(v) => (*v as u32 as i32) == expected,
            _ => false,
        }
    }

    fn null_probe(
        type_token: &Arc<SemanticExpression>,
        buffer: &Arc<SemanticExpression>,
        null_when_true: bool,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        // would_box_to_non_null(typeof(T), &val) 对非空值类型（含 0 / Vector3(0,1,2)）恒为 true，
        // 对引用类型 / Nullable<U> / 未约束泛型形参 T 等价于 (object)val != null（绝不能用 load(buf) != 0）。
        let object_type = TypeConstraint::ManagedReference {
            ty: Some(boxed_object()),
            evidence: evidence.clone(),
        };
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &type_token.kind
            && let Some((_assembly, full_name)) = try_parse_type_usage_name(name)
            && Self::is_known_non_nullable_primitive(&full_name)
        {
            return Arc::new(SemanticExpression::constant(
                khymics_core::ir::ConstValue::Bool(!null_when_true),
                TypeConstraint::Integer {
                    width: 1,
                    signedness: khymics_core::ir::Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence.clone(),
            ));
        }

        let loaded = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.unknown"),
                arguments: Arc::from(vec![SemanticExpression::clone(&*buffer)]),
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
            TypeConstraint::unknown(evidence.clone()),
            evidence.clone(),
        ));
        let null_constant = Arc::new(SemanticExpression::constant(
            khymics_core::ir::ConstValue::Null,
            object_type,
            evidence.clone(),
        ));
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from(if null_when_true { "==" } else { "!=" }),
                left: loaded,
                right: null_constant,
            },
            TypeConstraint::Integer {
                width: 1,
                signedness: khymics_core::ir::Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        ))
    }

    fn is_known_non_nullable_primitive(full_name: &str) -> bool {
        matches!(
            full_name,
            "System.Boolean"
                | "System.Byte"
                | "System.SByte"
                | "System.Int16"
                | "System.UInt16"
                | "System.Char"
                | "System.Int32"
                | "System.UInt32"
                | "System.Int64"
                | "System.UInt64"
                | "System.Single"
                | "System.Double"
                | "System.Decimal"
                | "System.IntPtr"
                | "System.UIntPtr"
        )
    }

    // ---- EstablishedScalarTypes 家族 ----

    /// 每个块入口上已经成立的 `obj is T`。T 只收标量值类型。
    fn established_scalar_types(
        method: &SemanticMethod,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> IndexMap<i32, HashMap<String, TypeKey>> {
        let mut incoming: IndexMap<i32, HashMap<String, TypeKey>> = IndexMap::new();
        incoming.insert(method.entry_block_id, HashMap::new());
        let mut queue: VecDeque<i32> = VecDeque::new();
        let mut queued: HashSet<i32> = HashSet::new();
        queue.push_back(method.entry_block_id);
        queued.insert(method.entry_block_id);
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();

        while let Some(id) = queue.pop_front() {
            queued.remove(&id);
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            let Some(facts) = incoming.get(&id).cloned() else {
                continue;
            };
            if block.statements.is_empty() {
                continue;
            }
            match &block.statements.last().unwrap().kind {
                SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } => {
                    Self::propagate(
                        &mut incoming,
                        &mut queue,
                        &mut queued,
                        *true_block,
                        Self::edge_facts(&facts, condition, true, assignments, layout),
                    );
                    Self::propagate(
                        &mut incoming,
                        &mut queue,
                        &mut queued,
                        *false_block,
                        Self::edge_facts(&facts, condition, false, assignments, layout),
                    );
                }
                SemanticStatementKind::Branch { target_block } => {
                    Self::propagate(&mut incoming, &mut queue, &mut queued, *target_block, facts);
                }
                // switch 的跳转表：每个分支目标都带着进来时成立的事实。
                SemanticStatementKind::IndirectBranch { .. } => {
                    if let Some(registry) = jump_tables
                        && let Some(table) = super::super::structuring::jump_table_switch_provider::JumpTableSwitchProvider::table_of(
                            registry,
                            block.statements.last().unwrap(),
                        )
                    {
                        let mut targets: Vec<i32> = table
                            .cases
                            .iter()
                            .map(|(_, target)| target.0)
                            .collect();
                        targets.push(table.default.0);
                        targets.sort_unstable();
                        targets.dedup();
                        for target in targets {
                            Self::propagate(&mut incoming, &mut queue, &mut queued, target, facts.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        incoming
    }

    fn propagate(
        incoming: &mut IndexMap<i32, HashMap<String, TypeKey>>,
        queue: &mut VecDeque<i32>,
        queued: &mut HashSet<i32>,
        target: i32,
        facts: HashMap<String, TypeKey>,
    ) {
        match incoming.get(&target) {
            None => {
                incoming.insert(target, facts);
            }
            Some(existing) => {
                let meet = Self::intersect_facts(existing, &facts);
                if Self::same_facts(existing, &meet) {
                    return;
                }
                incoming.insert(target, meet);
            }
        }
        if queued.insert(target) {
            queue.push_back(target);
        }
    }

    fn edge_facts(
        incoming: &HashMap<String, TypeKey>,
        condition: &Arc<SemanticExpression>,
        taken_true: bool,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
    ) -> HashMap<String, TypeKey> {
        let mut facts = incoming.clone();
        if let Some((key, ty)) =
            Self::try_scalar_type_test(condition, taken_true, assignments, layout)
        {
            facts.insert(key, ty);
        }
        facts
    }

    fn try_scalar_type_test(
        condition: &Arc<SemanticExpression>,
        taken_true: bool,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
    ) -> Option<(String, TypeKey)> {
        let condition = Self::unwrap(condition, assignments);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
            return None;
        }
        let positive = matches!(operator.as_ref(), "==" | "eq");

        if let Some((obj, ty)) = Self::try_as_test(left, right, assignments)
            .or_else(|| Self::try_as_test(right, left, assignments))
        {
            // (obj as T) == null 的真边不是 T；(obj as T) != null 的真边才是。
            let is_type = if positive { !taken_true } else { taken_true };
            if !is_type || !Self::is_unboxable_value_type(&ty, layout) {
                return None;
            }
            let key = Self::identity(&obj, assignments)?;
            return Some((key, ty));
        }

        if (!positive && taken_true) || (positive && !taken_true) {
            return None;
        }

        let (obj, ty) = Self::try_klass_compare(left, right, assignments, layout)
            .or_else(|| Self::try_klass_compare(right, left, assignments, layout))?;
        if !Self::is_unboxable_value_type(&ty, layout) {
            return None;
        }
        let key = Self::identity(&obj, assignments)?;
        Some((key, ty))
    }

    fn try_as_test(
        cast_side: &SemanticExpression,
        null_side: &SemanticExpression,
        assignments: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let cast = Self::unwrap(&Arc::new(cast_side.clone()), assignments);
        let SemanticExpressionKind::Unary { operator, operand } = &cast.kind else {
            return None;
        };
        if operator.as_ref() != "as" {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(found), ..
        } = &cast.ty
        else {
            return None;
        };
        if !Self::is_null_constant(&Self::unwrap(&Arc::new(null_side.clone()), assignments)) {
            return None;
        }
        Some((operand.clone(), found.clone()))
    }

    fn is_null_constant(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    fn try_klass_compare(
        klass_side: &SemanticExpression,
        class_side: &SemanticExpression,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
    ) -> Option<(Arc<SemanticExpression>, TypeKey)> {
        let class_unwrapped = Self::unwrap(&Arc::new(class_side.clone()), assignments);
        let found: TypeKey =
            if let Some(canonical) = Self::is_defaults_class_token(&class_unwrapped, layout) {
                canonical
            } else {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &class_unwrapped.kind
                else {
                    return None;
                };
                if name.as_ref() != "load.unknown" || arguments.len() != 2 {
                    return None;
                }
                let offset = SemanticConstants::try_int64(&arguments[1])?;
                let slot = layout.defaults_class_at(offset)?;
                let defaults = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
                if !Self::is_constant_address(&defaults, assignments) {
                    return None;
                }
                slot
            };

        let klass_unwrapped = Self::unwrap(&Arc::new(klass_side.clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &klass_unwrapped.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        if arguments.len() == 2 && !(SemanticConstants::try_int64(&arguments[1]) == Some(0)) {
            return None;
        }
        if matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        Some((Arc::new(arguments[0].clone()), found))
    }

    /// `RuntimeStructureFolding.IsDefaultsClassToken` 的本地等价（该判定未在 F8 文件导出）：
    /// 表达式是从 il2cpp_defaults 读出的类令牌时给出其密封类型。
    fn is_defaults_class_token(
        expression: &SemanticExpression,
        layout: &dyn IStaticFieldLookup,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || arguments.len() != 2 {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[1])?;
        layout.defaults_class_at(offset)
    }

    fn is_constant_address(expression: &SemanticExpression, assignments: &Definitions) -> bool {
        let current = Self::unwrap(&Arc::new(expression.clone()), assignments);
        matches!(&current.kind, SemanticExpressionKind::Constant { value, .. } if value != &khymics_core::ir::ConstValue::Null)
            || matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.") || name.starts_with("got."))
    }

    fn identity(expression: &SemanticExpression, assignments: &Definitions) -> Option<String> {
        // NOTE(port): C# `Identity`（1822 行）以 dump 文本为键；此处以结构化键近似。
        let unwrapped = Self::unwrap(&Arc::new(expression.clone()), assignments);
        match &unwrapped.kind {
            SemanticExpressionKind::Local { id, .. } => Some(format!("v{}", id)),
            SemanticExpressionKind::Parameter { index, .. } => Some(format!("arg{}", index)),
            SemanticExpressionKind::Field { key, .. } => {
                Some(format!("{}::{}", key.declaring_type.full_name(), key.name))
            }
            _ => Some(format!("{:?}", unwrapped.kind)),
        }
    }

    fn is_unboxable_value_type(ty: &TypeKey, layout: &dyn IStaticFieldLookup) -> bool {
        let _ = layout;
        Self::is_scalar_value_type(ty)
    }

    fn is_scalar_value_type(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && matches!(
                ty.name.as_ref(),
                "Boolean"
                    | "Byte"
                    | "SByte"
                    | "Char"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
                    | "IntPtr"
                    | "UIntPtr"
                    | "DateTime"
            )
    }

    fn intersect_facts(
        left: &HashMap<String, TypeKey>,
        right: &HashMap<String, TypeKey>,
    ) -> HashMap<String, TypeKey> {
        let mut result: HashMap<String, TypeKey> = HashMap::new();
        for (key, ty) in left {
            if right.get(key) == Some(ty) {
                result.insert(key.clone(), ty.clone());
            }
        }
        result
    }

    fn same_facts(left: &HashMap<String, TypeKey>, right: &HashMap<String, TypeKey>) -> bool {
        left.len() == right.len() && left.iter().all(|(key, ty)| right.get(key) == Some(ty))
    }

    // ---- AttachInlineUnboxClass ----

    /// 内联的 `UnBox(obj, T)`：类型检查留在调用点，被调方只剩 `Object::Unbox(obj)`——
    /// 相等那条边直接进到的块里对同一个对象的拆箱调用，把检查比的那个类补成它的类实参。
    fn attach_inline_unbox_class(
        method: &SemanticMethod,
        element_class: Option<i64>,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let Some(offset) = element_class else {
            return method.clone();
        };
        let assignments = Self::single_assignments(method);
        let mut predecessors: Option<HashMap<i32, Vec<i32>>> = None;
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();

        for block in &method.blocks {
            if block.statements.is_empty() {
                continue;
            }
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &block.statements.last().unwrap().kind
            else {
                continue;
            };
            let unwrapped_condition = Self::unwrap(condition, &assignments);
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &unwrapped_condition.kind
            else {
                continue;
            };
            if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
                continue;
            }
            let Some((obj, klass)) =
                Self::try_inline_unbox_check(left, right, &assignments, offset)
                    .or_else(|| Self::try_inline_unbox_check(right, left, &assignments, offset))
            else {
                continue;
            };
            let Some(key) = Self::identity(&obj, &assignments) else {
                continue;
            };

            let guarded = if matches!(operator.as_ref(), "==" | "eq") {
                *true_block
            } else {
                *false_block
            };
            if guarded == block.id {
                continue;
            }
            let Some(target) = blocks.get(&guarded) else {
                continue;
            };
            if predecessors.is_none() {
                predecessors = Some(Self::predecessors_map(method));
            }
            if predecessors
                .as_ref()
                .unwrap()
                .get(&guarded)
                .is_none_or(|preds| preds.len() != 1)
            {
                continue;
            }

            let base_statements: Vec<SemanticStatement> = rewritten
                .get(&guarded)
                .map(|seen| seen.statements.to_vec())
                .unwrap_or_else(|| target.statements.to_vec());
            let obj_key = key.clone();
            let klass_arg = klass.clone();
            let assignments_ref = &assignments;
            let attached: Vec<SemanticStatement> = base_statements
                .iter()
                .map(|statement| {
                    khymics_core::ir::SemanticExpressionRewrite::statement(
                        statement,
                        &|expression| {
                            if Self::is_unbox_intrinsic(&expression)
                                && let SemanticExpressionKind::RuntimeIntrinsic {
                                    arguments, ..
                                } = &expression.kind
                                && arguments.len() == 1
                                && Self::identity(&arguments[0], assignments_ref).as_ref()
                                    == Some(&obj_key)
                            {
                                return Self::with_runtime_arguments(
                                    &expression,
                                    Arc::from(vec![arguments[0].clone(), (*klass_arg).clone()]),
                                );
                            }
                            expression
                        },
                        false,
                    )
                })
                .collect();
            if attached != base_statements {
                rewritten.insert(
                    guarded,
                    SemanticBlock::with_exception_successors(
                        guarded,
                        Arc::from(attached),
                        target.exception_successors.clone(),
                    ),
                );
                folded.set(folded.get() + 1);
            }
        }

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn is_unbox_intrinsic(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref() == "unbox" || name.ends_with(".unbox"))
            || matches!(
                expression.intrinsic_kind(),
                Some(khymics_core::ir::SemanticIntrinsicKind::Unbox)
            )
    }

    fn with_runtime_arguments(
        expression: &Arc<SemanticExpression>,
        arguments: Arc<[SemanticExpression]>,
    ) -> Arc<SemanticExpression> {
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
        } = &expression.kind
        else {
            return expression.clone();
        };
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments,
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
            expression.ty.clone(),
            expression.evidence.clone(),
        ))
    }

    fn try_inline_unbox_check(
        object_side: &SemanticExpression,
        class_side: &SemanticExpression,
        assignments: &Definitions,
        offset: i64,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let tested = Self::element_class_of(object_side, assignments, offset)?;
        let found = Self::object_of_klass_read(&tested, assignments)?;
        let expected = Self::element_class_of(class_side, assignments, offset)?;
        if Self::object_of_klass_read(&expected, assignments).is_some() {
            return None;
        }
        Some((found, expected))
    }

    /// `load(X, element_class)` 的 X（原样，不看穿局部）。
    fn element_class_of(
        expression: &SemanticExpression,
        assignments: &Definitions,
        offset: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let unwrapped = Self::unwrap(&Arc::new(expression.clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &unwrapped.kind
        else {
            return None;
        };
        if matches!(name.as_ref(), "load.unknown" | "load.compound")
            && arguments.len() == 2
            && SemanticConstants::try_int64(&arguments[1]) == Some(offset)
        {
            return Some(Arc::new(arguments[0].clone()));
        }
        None
    }

    /// `load(obj)` / `load(obj, 0)`（对象头上的类）的 obj；类令牌、别的写法为 null。
    fn object_of_klass_read(
        expression: &SemanticExpression,
        assignments: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let unwrapped = Self::unwrap(&Arc::new(expression.clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &unwrapped.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        if arguments.len() > 2 {
            return None;
        }
        if arguments.len() == 2 && SemanticConstants::try_int64(&arguments[1]) != Some(0) {
            return None;
        }
        if matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        Some(Arc::new(arguments[0].clone()))
    }

    fn predecessors_map(method: &SemanticMethod) -> HashMap<i32, Vec<i32>> {
        let mut map: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            let mut seen: HashSet<i32> = HashSet::new();
            for successor in SemanticReachability::successors(block) {
                if seen.insert(successor) {
                    map.entry(successor).or_default().push(block.id);
                }
            }
        }
        map
    }

    // ---- 基础助手 ----

    fn unwrap(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Arc<SemanticExpression> {
        SemanticDefinitions::deref(expression, assignments)
    }

    fn single_assignments(method: &SemanticMethod) -> Definitions {
        SemanticDefinitions::collect(method)
    }

    fn is_cast_class(
        expression: &SemanticExpression,
        assignments: &Definitions,
        cast_class: Option<i64>,
    ) -> bool {
        let _ = assignments;
        let Some(offset) = cast_class else {
            return false;
        };
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.unknown" && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]) == Some(offset))
    }

    fn is_type_metadata_load(expression: &SemanticExpression, assignments: &Definitions) -> bool {
        Self::is_type_metadata_load_exact(&Arc::new(expression.clone()), assignments, None, 0)
    }

    fn literal_class(klass: &SemanticExpression, assignments: &Definitions) -> Option<TypeKey> {
        let unwrapped = Self::unwrap(&Arc::new(klass.clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &unwrapped.kind else {
            return None;
        };
        let (assembly, full_name) = try_parse_type_usage_name(name)?;
        match &unwrapped.ty {
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
            _ => type_key_from_full_name(&assembly, &full_name),
        }
    }

    #[allow(dead_code)]
    fn _marker(_method: &MethodKey, _field: &FieldKey, _dispatch: CallDispatch) {}
}

// ---------------------------------------------------------------------------
// BoxedStores 收集与消费（C# 3147–4231，CollectStores 家族）
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SlotKey {
    local: i32,
    displacement: i64,
}

struct BoxedStores {
    by_local: HashMap<SlotKey, Arc<SemanticExpression>>,
    store_counts: HashMap<SlotKey, i32>,
    carriers: HashMap<SlotKey, Arc<SemanticExpression>>,
    every: HashMap<i32, Arc<[Arc<SemanticExpression>]>>,
    by_frame_offset: HashMap<i64, Arc<SemanticExpression>>,
    consumed_offsets: HashSet<i64>,
    mismatched_spill: HashMap<i32, Arc<SemanticExpression>>,
    mismatched_consumed: HashSet<i32>,
    next_local_id: i32,
    offset_counts: HashMap<i64, i32>,
    store_widths: HashMap<SlotKey, i32>,
    offset_widths: HashMap<i64, i32>,
    offset_carriers: HashMap<i64, Arc<SemanticExpression>>,
    escaped_slots: HashSet<SlotKey>,
    escaped_offsets: HashSet<i64>,
    carrier_classes: HashMap<i32, Option<Arc<SemanticExpression>>>,
    site_classes: HashMap<usize, Arc<SemanticExpression>>,
    folded_unbox_locals: HashSet<i32>,
}

impl ValueBoxFolding {
    /// 与 SemanticDefinitions 同样的两条排除：交给 ref / out 形参的局部、按部分写过的值类型局部。
    fn single_assignments_exact(method: &SemanticMethod) -> Definitions {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        let mut values: Definitions = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *counts.entry(*id).or_insert(0) += 1;
                    values.insert(*id, value.clone());
                }
            }
        }
        let mut excluded: HashSet<i32> = SemanticDefinitions::by_ref_arguments(method, None)
            .into_iter()
            .collect();
        excluded.extend(SemanticDefinitions::partially_written(method, None));
        values
            .into_iter()
            .filter(|(id, _)| counts.get(id).copied().unwrap_or(0) == 1 && !excluded.contains(id))
            .collect()
    }

    fn every_assignment(method: &SemanticMethod) -> HashMap<i32, Arc<[Arc<SemanticExpression>]>> {
        let mut assigns: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigns.entry(*id).or_default().push(value.clone());
                }
            }
        }
        assigns
            .into_iter()
            .map(|(id, values)| (id, Arc::from(values)))
            .collect()
    }

    fn max_local_id(method: &SemanticMethod) -> i32 {
        let mut max = 0i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        max = max.max(*id);
                    }
                }
            }
        }
        max
    }

    fn carrier_type(call: &SemanticExpression) -> TypeConstraint {
        TypeConstraint::ManagedReference {
            ty: Some(boxed_object()),
            evidence: call.evidence.clone(),
        }
    }

    /// 装箱 helper 的第二实参经常是栈槽地址；配对 `store.unknown(value, slot)` 才能找回被装箱的值。
    fn collect_stores(
        method: &SemanticMethod,
        assignments: &Definitions,
        every: &HashMap<i32, Arc<[Arc<SemanticExpression>]>>,
    ) -> BoxedStores {
        let mut by_local: HashMap<SlotKey, Arc<SemanticExpression>> = HashMap::new();
        let mut counts: HashMap<SlotKey, i32> = HashMap::new();
        let mut widths: HashMap<SlotKey, i32> = HashMap::new();
        let mut by_offset: HashMap<i64, Arc<SemanticExpression>> = HashMap::new();
        let mut offset_counts: HashMap<i64, i32> = HashMap::new();
        let mut offset_widths: HashMap<i64, i32> = HashMap::new();
        let mut mismatched: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();

        for block in &method.blocks {
            for statement in block.statements.iter() {
                // 栈槽被提升成局部后，「给它赋标量」就是写这一格——只对单赋值局部成立。
                if let SemanticStatementKind::Assign {
                    target,
                    value: written,
                } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id: assigned_id, ..
                    } = &target.kind
                    && assignments.contains_key(assigned_id)
                    && Self::is_scalar_payload(written, assignments)
                {
                    by_local.insert(
                        SlotKey {
                            local: *assigned_id,
                            displacement: 0,
                        },
                        written.clone(),
                    );
                    continue;
                }

                let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "store.unknown" | "store.compound")
                    || arguments.len() < 2
                {
                    continue;
                }
                let value = Arc::new(arguments[0].clone());

                if let Some(key) = Self::try_slot_key(&Self::store_address(statement)) {
                    by_local.insert(key, value.clone());
                    *counts.entry(key).or_insert(0) += 1;
                    if *access_width > 0 {
                        widths.insert(key, *access_width);
                    }
                }

                if let Some(offset) = Self::try_store_frame_offset(statement, assignments) {
                    by_offset.insert(offset, value.clone());
                    *offset_counts.entry(offset).or_insert(0) += 1;
                    if *access_width > 0 {
                        offset_widths.insert(offset, *access_width);
                    }
                }

                if let Some((owner, spilled)) = Self::try_mismatched_spill(statement, assignments) {
                    mismatched.insert(owner, spilled);
                }
            }
        }

        let mut stores = BoxedStores {
            by_local,
            store_counts: counts,
            carriers: HashMap::new(),
            every: every.clone(),
            by_frame_offset: by_offset,
            consumed_offsets: HashSet::new(),
            mismatched_spill: mismatched,
            mismatched_consumed: HashSet::new(),
            next_local_id: Self::max_local_id(method) + 1,
            offset_counts,
            store_widths: widths,
            offset_widths,
            offset_carriers: HashMap::new(),
            escaped_slots: HashSet::new(),
            escaped_offsets: HashSet::new(),
            carrier_classes: HashMap::new(),
            site_classes: HashMap::new(),
            folded_unbox_locals: HashSet::new(),
        };

        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let arguments: &[SemanticExpression] = match &expression.kind {
                        SemanticExpressionKind::Call { arguments, .. } => arguments,
                        SemanticExpressionKind::NewObject { arguments, .. } => arguments,
                        _ => &[],
                    };
                    for argument in arguments {
                        let arg_arc = Arc::new(argument.clone());
                        if let Some(escaped) = Self::try_slot_key(&arg_arc)
                            .or_else(|| Self::try_slot_key(&Self::unwrap(&arg_arc, assignments)))
                        {
                            stores.escaped_slots.insert(escaped);
                        }
                        if let Some(escaped_offset) =
                            super::frame_pointer_address_folding::FramePointerAddressFolding::try_offset_from_lost_frame(
                                &arg_arc,
                                Some(assignments),
                            )
                        {
                            stores.escaped_offsets.insert(escaped_offset);
                        }
                    }
                }
            }
        }

        stores
    }

    fn spill_local(
        raw: &SemanticExpression,
        unwrapped: &SemanticExpression,
    ) -> Option<Arc<SemanticExpression>> {
        if matches!(raw.kind, SemanticExpressionKind::Local { .. })
            && matches!(raw.ty, TypeConstraint::ManagedValue { .. })
        {
            return Some(Arc::new(raw.clone()));
        }
        if matches!(unwrapped.kind, SemanticExpressionKind::Local { .. })
            && matches!(unwrapped.ty, TypeConstraint::ManagedValue { .. })
        {
            return Some(Arc::new(unwrapped.clone()));
        }
        None
    }

    /// 标量写进引用或结构体字段：源码里没有这种赋值，是被收成旁边那颗值类型的溅存。
    fn try_mismatched_spill(
        statement: &SemanticStatement,
        assignments: &Definitions,
    ) -> Option<(i32, Arc<SemanticExpression>)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        if arguments.len() < 2 || !Self::is_scalar_payload(&arguments[0], assignments) {
            return None;
        }
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &arguments[1].kind
        else {
            return None;
        };
        if !matches!(
            receiver.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
        ) {
            return None;
        }
        let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind else {
            return None;
        };
        if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some_and(|d| d != 0)
        {
            return None;
        }
        Some((*owner_id, Arc::new(arguments[0].clone())))
    }

    fn try_store_frame_offset(
        statement: &SemanticStatement,
        assignments: &Definitions,
    ) -> Option<i64> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        let (destination, displacement) = if arguments.len() >= 3
            && let Some(constant) = SemanticConstants::try_int64(&arguments[arguments.len() - 1])
        {
            (arguments[arguments.len() - 2].clone(), constant)
        } else {
            (arguments[arguments.len() - 1].clone(), 0)
        };
        let mut offset = super::frame_pointer_address_folding::FramePointerAddressFolding::try_offset_from_lost_frame(
            &Arc::new(destination.clone()),
            Some(assignments),
        )?;
        offset += displacement;
        Some(offset)
    }

    fn store_address(statement: &SemanticStatement) -> Arc<SemanticExpression> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return Arc::new(SemanticExpression::constant(
                khymics_core::ir::ConstValue::Null,
                TypeConstraint::unknown(statement.evidence.clone()),
                statement.evidence.clone(),
            ));
        };
        if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            let base = &arguments[arguments.len() - 2];
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(base.clone()),
                    right: Arc::new(arguments[arguments.len() - 1].clone()),
                },
                base.ty.clone(),
                statement.evidence.clone(),
            ));
        }
        Arc::new(arguments[arguments.len() - 1].clone())
    }

    fn try_slot_key(address: &SemanticExpression) -> Option<SlotKey> {
        let mut current = Arc::new(address.clone());
        let mut displacement = 0i64;
        let peeled: Option<(Arc<SemanticExpression>, i64)> = if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
        {
            if let Some(right_value) = SemanticConstants::try_int64(right) {
                Some((
                    left.clone(),
                    if matches!(operator.as_ref(), "-" | "sub") {
                        -right_value
                    } else {
                        right_value
                    },
                ))
            } else if matches!(operator.as_ref(), "+" | "add")
                && let Some(left_value) = SemanticConstants::try_int64(left)
            {
                Some((right.clone(), left_value))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((next, disp)) = peeled {
            current = next;
            displacement = disp;
        }

        let SemanticExpressionKind::Local { id, .. } = &current.kind else {
            return None;
        };
        Some(SlotKey {
            local: *id,
            displacement,
        })
    }

    fn slot_local(destination: &SemanticExpression) -> Option<i32> {
        match &destination.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => match (&**left, &**right) {
                (
                    SemanticExpression {
                        kind: SemanticExpressionKind::Local { id, .. },
                        ..
                    },
                    _,
                ) => Some(*id),
                (
                    _,
                    SemanticExpression {
                        kind: SemanticExpressionKind::Local { id, .. },
                        ..
                    },
                ) => Some(*id),
                _ => None,
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.add" | "ptr.add" | "arm64.store_writeback"
            ) && !arguments.is_empty()
                && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) =>
            {
                match &arguments[0].kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.add" | "ptr.add")
                && arguments.len() >= 2
                && matches!(arguments[1].kind, SemanticExpressionKind::Local { .. }) =>
            {
                match &arguments[1].kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// 装箱一旦改成直接用原值，打到栈槽上的那次 `store.unknown` 就只剩 ABI 噪声。
    /// 槽上若还有别的读，说明它还承载程序数据，不能删。
    fn strip_consumed_stores(
        method: &SemanticMethod,
        consumed: &HashSet<i32>,
        stores: &BoxedStores,
        assignments: &Definitions,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        if consumed.is_empty()
            && stores.consumed_offsets.is_empty()
            && stores.mismatched_consumed.is_empty()
        {
            return method.clone();
        }

        let (addressed_keys, _addressed_offsets) = Self::address_value_uses(method, assignments);
        let live = Self::live_slot_locals(method, consumed, Some(&addressed_keys));
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| {
                    !Self::is_consumed_boxing_store(
                        statement,
                        consumed,
                        &live,
                        Some(stores),
                        Some(assignments),
                        Some(&addressed_keys),
                    )
                })
                .cloned()
                .collect();
            if kept.len() == block.statements.len() {
                continue;
            }
            folded.set(folded.get() + (block.statements.len() - kept.len()) as i32);
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(kept),
                    block.exception_successors.clone(),
                ),
            );
        }

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    /// 地址还在别处用着的格：出现在写自己地址操作数之外的地方，那样的格上的值还有人经地址读，写不能删。
    fn address_value_uses(
        method: &SemanticMethod,
        assignments: &Definitions,
    ) -> (HashSet<SlotKey>, HashSet<i64>) {
        let mut keys: HashSet<SlotKey> = HashSet::new();
        let mut offsets: HashSet<i64> = HashSet::new();
        let mut read: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for root in Self::statement_roots(statement) {
                    for node in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            read.insert(*id);
                        }
                    }
                }
            }
        }

        fn visit(
            node: &SemanticExpression,
            assignments: &Definitions,
            keys: &mut HashSet<SlotKey>,
            offsets: &mut HashSet<i64>,
            value_box: &ValueBoxFolding,
        ) {
            let _ = value_box;
            match &node.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && !arguments.is_empty() =>
                {
                    if ValueBoxFolding::try_slot_key(&arguments[0]).is_none() {
                        visit(
                            &arguments[0],
                            assignments,
                            keys,
                            offsets,
                            value_box,
                        );
                    }
                    for rest in &arguments[1..] {
                        visit(
                            rest,
                            assignments,
                            keys,
                            offsets,
                            value_box,
                        );
                    }
                    return;
                }
                SemanticExpressionKind::Local { .. } => {
                    if let Some(key) = ValueBoxFolding::try_slot_key(node) {
                        keys.insert(key);
                        if let Some(offset) =
                            super::frame_pointer_address_folding::FramePointerAddressFolding::try_offset_from_lost_frame(
                                node,
                                Some(assignments),
                            )
                        {
                            offsets.insert(offset);
                        }
                    }
                    return;
                }
                SemanticExpressionKind::Binary { .. } => {
                    if let Some(key) = ValueBoxFolding::try_slot_key(node) {
                        keys.insert(key);
                        if let Some(offset) =
                            super::frame_pointer_address_folding::FramePointerAddressFolding::try_offset_from_lost_frame(
                                node,
                                Some(assignments),
                            )
                        {
                            offsets.insert(offset);
                        }
                        return;
                    }
                }
                _ => {}
            }

            for child in ValueBoxFolding::children_of(node) {
                visit(&child, assignments, keys, offsets, value_box);
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !read.contains(id)) =>
                    {
                        continue;
                    }
                    SemanticStatementKind::StoreIntrinsic {
                        arguments,
                        value_count,
                        ..
                    } => {
                        // 写进去的值（store.compound 是前两颗）里提到格地址的算；地址操作数不算。
                        let value_end = if *value_count > 0 {
                            (*value_count as usize).min(arguments.len())
                        } else {
                            1.min(arguments.len())
                        };
                        for value in &arguments[..value_end] {
                            visit(
                                value,
                                assignments,
                                &mut keys,
                                &mut offsets,
                                &ValueBoxFolding,
                            );
                        }
                        continue;
                    }
                    _ => {}
                }

                for root in Self::statement_roots(statement) {
                    visit(
                        &root,
                        assignments,
                        &mut keys,
                        &mut offsets,
                        &ValueBoxFolding,
                    );
                }
            }
        }

        (keys, offsets)
    }

    fn is_consumed_boxing_store(
        statement: &SemanticStatement,
        consumed: &HashSet<i32>,
        live: &HashSet<i32>,
        stores: Option<&BoxedStores>,
        assignments: Option<&Definitions>,
        addressed: Option<&HashSet<SlotKey>>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 2 {
            return false;
        }

        if let Some(slot) = Self::slot_local(&arguments[1])
            && consumed.contains(&slot)
            && !live.contains(&slot)
        {
            let addressed_written = addressed.is_some_and(|addressed| {
                Self::try_slot_key(&Self::store_address(statement))
                    .is_some_and(|written| addressed.contains(&written))
            });
            if !addressed_written {
                return true;
            }
        }

        if let (Some(stores), Some(assignments)) = (stores, assignments)
            && let Some((owner, _spilled)) = Self::try_mismatched_spill(statement, assignments)
            && stores.mismatched_consumed.contains(&owner)
        {
            return true;
        }

        stores.is_some_and(|stores| {
            assignments.is_some_and(|assignments| {
                Self::try_store_frame_offset(statement, assignments)
                    .is_some_and(|offset| stores.consumed_offsets.contains(&offset))
            })
        })
    }

    fn live_slot_locals(
        method: &SemanticMethod,
        consumed: &HashSet<i32>,
        addressed: Option<&HashSet<SlotKey>>,
    ) -> HashSet<i32> {
        let mut live: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if Self::is_consumed_boxing_store(statement, consumed, &live, None, None, addressed)
                {
                    continue;
                }
                for local in Self::loaded_slots_statement(statement) {
                    if consumed.contains(&local) {
                        live.insert(local);
                    }
                }
            }
        }
        live
    }

    fn loaded_slots_statement(statement: &SemanticStatement) -> Vec<i32> {
        let mut result = Vec::new();
        for root in Self::statement_roots(statement) {
            result.extend(Self::loaded_slots_expression(Some(&root)));
        }
        result
    }

    fn loaded_slots_expression(expression: Option<&Arc<SemanticExpression>>) -> Vec<i32> {
        let mut result = Vec::new();
        let Some(expression) = expression else {
            return result;
        };
        if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part")
                && !arguments.is_empty()
                && Self::slot_local(&arguments[0]).is_some())
        {
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind {
                if let Some(slot) = Self::slot_local(&arguments[0]) {
                    result.push(slot);
                }
            }
        }
        for child in Self::children_of(expression) {
            result.extend(Self::loaded_slots_expression(Some(&child)));
        }
        result
    }

    fn statement_roots(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let mut roots = vec![value.clone()];
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    roots.push(target.clone());
                }
                roots
            }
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

    /// 直接子表达式：与 `SemanticExpressionWalk.Children` 同一份清单，lambda 体除外。
    fn children_of(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
            return Vec::new();
        }
        SemanticExpressionWalk::children(expression)
    }

    /// 同一格写过不止一次时载体代替这一格：各次写进去的值可以是不同类型，装出来的只能说是 object。
    fn materialize_carriers(
        method: &SemanticMethod,
        stores: &BoxedStores,
        assignments: &Definitions,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        if stores.carriers.is_empty() && stores.offset_carriers.is_empty() {
            return method.clone();
        }

        let (addressed_keys, addressed_offsets) = Self::address_value_uses(method, assignments);
        let by_id: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for (index, statement) in block.statements.iter().enumerate() {
                let mut keyed = false;
                let mut framed = false;
                let mut key = SlotKey {
                    local: 0,
                    displacement: 0,
                };
                let mut offset = 0i64;
                let mut carrier: Option<Arc<SemanticExpression>> = None;
                if let SemanticStatementKind::StoreIntrinsic { .. } = &statement.kind {
                    if let Some(candidate_key) = Self::try_slot_key(&Self::store_address(statement))
                        && let Some(found) = stores.carriers.get(&candidate_key)
                    {
                        keyed = true;
                        key = candidate_key;
                        carrier = Some(found.clone());
                    } else if let Some(candidate_offset) =
                        Self::try_store_frame_offset(statement, assignments)
                        && let Some(found) = stores.offset_carriers.get(&candidate_offset)
                    {
                        framed = true;
                        offset = candidate_offset;
                        carrier = Some(found.clone());
                    }
                }

                if let Some(carrier) = carrier {
                    if (keyed && addressed_keys.contains(&key))
                        || (framed && addressed_offsets.contains(&offset))
                    {
                        statements.push(statement.clone());
                    }

                    // 写进 object 载体就是装箱：显式标出来。
                    let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                    else {
                        unreachable!()
                    };
                    let mut value = Arc::new(arguments[0].clone());
                    if matches!(carrier.ty, TypeConstraint::ManagedReference { .. })
                        && let Some(Some(klass)) =
                            stores.carrier_classes.get(&match &carrier.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => -1,
                            })
                    {
                        let carrier_id = match &carrier.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => -1,
                        };
                        let boxed_name = Self::path_boxed_class(
                            &by_id,
                            block,
                            index,
                            carrier_id,
                            Some(klass),
                            assignments,
                            Some(&stores.site_classes),
                        );
                        value = Self::as_boxed_scalar(&value, boxed_name.as_deref());
                    }

                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: carrier.clone(),
                            value: if matches!(carrier.ty, TypeConstraint::ManagedReference { .. })
                            {
                                Arc::new(SemanticExpression::new(
                                    SemanticExpressionKind::Unary {
                                        operator: Arc::from("box"),
                                        operand: value.clone(),
                                    },
                                    carrier.ty.clone(),
                                    value.evidence.clone(),
                                ))
                            } else {
                                value.clone()
                            },
                        },
                        evidence: statement.evidence.clone(),
                    });
                    changed = true;
                    folded.set(folded.get() + 1);
                    continue;
                }

                statements.push(statement.clone());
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

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    /// 载体在每处 Box 上用的 klass 实参。几处 Box 的 klass 写法不同时记 null，不按路径定型。
    fn note_carrier_class(
        stores: &mut BoxedStores,
        carrier: &Arc<SemanticExpression>,
        klass: &Arc<SemanticExpression>,
    ) {
        let SemanticExpressionKind::Local { id, .. } = &carrier.kind else {
            return;
        };
        match stores.carrier_classes.get(id) {
            None => {
                stores.carrier_classes.insert(*id, Some(klass.clone()));
            }
            Some(Some(known)) => {
                if !SemanticDefinitions::structurally_equal(known, klass) {
                    stores.carrier_classes.insert(*id, None);
                }
            }
            Some(None) => {}
        }
    }

    /// 第 `index` 句 store 写进载体的值是按哪个类装箱的：从这句顺着无条件跳转走到第一处读载体的句子。
    fn path_boxed_class(
        blocks: &IndexMap<i32, &SemanticBlock>,
        block: &SemanticBlock,
        index: usize,
        carrier: i32,
        klass: Option<&Arc<SemanticExpression>>,
        assignments: &Definitions,
        site_classes: Option<&HashMap<usize, Arc<SemanticExpression>>>,
    ) -> Option<String> {
        let mut defined: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for at in 0..index.min(block.statements.len()) {
            if let SemanticStatementKind::Assign { target, value } = &block.statements[at].kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                defined.insert(*id, value.clone());
            }
        }

        let mut current = block.clone();
        let mut position = index + 1;
        for _steps in 0..32 {
            let mut next: Option<i32> = None;
            while position < current.statements.len() {
                let statement = &current.statements[position];
                let reads_carrier = SemanticExpressionWalk::all_statement(statement)
                    .iter()
                    .any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == carrier)
                    });
                if reads_carrier {
                    if let Some(site_classes) = site_classes {
                        let nodes = SemanticExpressionWalk::all_statement(statement);
                        let site_local = nodes.iter().find(|node| {
                            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == carrier)
                        });
                        if let Some(site_local) = site_local
                            && let Some(own) = site_classes.get(&(Arc::as_ptr(site_local) as usize))
                        {
                            return Self::boxed_class_name(own, &defined, assignments);
                        }
                    }
                    return klass
                        .and_then(|klass| Self::boxed_class_name(klass, &defined, assignments));
                }

                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            defined.insert(*id, value.clone());
                        }
                    }
                    SemanticStatementKind::Branch { target_block } => {
                        next = Some(*target_block);
                    }
                    SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::Return { .. }
                    | SemanticStatementKind::Throw { .. } => return None,
                    _ => {}
                }

                position += 1;
                if next.is_some() {
                    break;
                }
            }

            let Some(target) = next else {
                return None;
            };
            let Some(following) = blocks.get(&target) else {
                return None;
            };
            current = (*following).clone();
            position = 0;
        }
        None
    }

    /// klass 实参顺着路径上的定义解成的类型全名；TypeInfo 槽再解一档引用也是同一个类。
    fn boxed_class_name(
        klass: &Arc<SemanticExpression>,
        defined: &HashMap<i32, Arc<SemanticExpression>>,
        assignments: &Definitions,
    ) -> Option<String> {
        let mut current = klass.clone();
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                if let Some(definition) = defined.get(id).or_else(|| assignments.get(id)) {
                    current = definition.clone();
                    continue;
                }
                return None;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            {
                if let Some((_assembly, full_name)) = try_parse_type_usage_name(name) {
                    return (ManagedArrayType::rank_of_name(&full_name) == 0).then_some(full_name);
                }
                if name.as_ref() == "load.unknown" && arguments.len() == 1 {
                    current = Arc::new(arguments[0].clone());
                    continue;
                }
            }
            return None;
        }
        None
    }

    /// 按装箱类把写进槽的原始值写成 C# 里那个类型的值：`bool` 的 0 / 1 是 false / true，
    /// 整数类按它的宽度与符号补一次转换。其余类型原样。
    fn as_boxed_scalar(
        value: &Arc<SemanticExpression>,
        full_name: Option<&str>,
    ) -> Arc<SemanticExpression> {
        let Some(full_name) = full_name else {
            return value.clone();
        };
        if !full_name.starts_with("System.") {
            return value.clone();
        }
        let name = &full_name["System.".len()..];
        if name == "Boolean" {
            if let Some(flag) = SemanticConstants::try_int64(value)
                && matches!(flag, 0 | 1)
            {
                return Arc::new(SemanticExpression::constant(
                    khymics_core::ir::ConstValue::Bool(flag != 0),
                    TypeConstraint::Integer {
                        width: 1,
                        signedness: khymics_core::ir::Signedness::Unsigned,
                        evidence: value.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    value.evidence.clone(),
                ));
            }
            return value.clone();
        }

        let Some(integer) = Self::scalar_integer(name, &value.evidence) else {
            return value.clone();
        };
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(value).is_some()
        {
            return Arc::new(SemanticExpression {
                kind: value.kind.clone(),
                ty: integer,
                evidence: value.evidence.clone(),
            });
        }

        let matches = match &value.ty {
            TypeConstraint::Integer {
                width,
                signedness,
                is_character,
                ..
            } => {
                let TypeConstraint::Integer {
                    width: int_width,
                    signedness: int_signedness,
                    is_character: int_character,
                    ..
                } = &integer
                else {
                    unreachable!()
                };
                width == int_width
                    && is_character == int_character
                    && (signedness == int_signedness
                        || *signedness == khymics_core::ir::Signedness::Unknown)
            }
            TypeConstraint::ManagedValue { ty, .. } => {
                ty.namespace.as_ref() == "System" && ty.name.as_ref() == name
            }
            TypeConstraint::Enum { .. } => true,
            _ => false,
        };
        if matches {
            return value.clone();
        }
        let TypeConstraint::Integer { signedness, .. } = &integer else {
            unreachable!()
        };
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from(if *signedness == khymics_core::ir::Signedness::Unsigned {
                    "uint_convert"
                } else {
                    "int_convert"
                }),
                operand: value.clone(),
            },
            integer,
            value.evidence.clone(),
        ))
    }

    fn enforce_single_box_scalar_type(
        value: &Arc<SemanticExpression>,
        full_name: &str,
        store_width: i32,
    ) -> Arc<SemanticExpression> {
        if !full_name.starts_with("System.") {
            return value.clone();
        }
        let name = &full_name["System.".len()..];
        if name == "Boolean" {
            return Self::as_boxed_scalar(value, Some(full_name));
        }
        let Some(integer) = Self::scalar_integer(name, &value.evidence) else {
            return value.clone();
        };
        if matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(value).is_some()
        {
            return Arc::new(SemanticExpression {
                kind: value.kind.clone(),
                ty: integer,
                evidence: value.evidence.clone(),
            });
        }

        let needs_convert = match &value.ty {
            TypeConstraint::Integer { width: 1, .. } => false,
            TypeConstraint::Integer {
                width,
                is_character,
                ..
            } => {
                let TypeConstraint::Integer {
                    width: int_width,
                    is_character: int_character,
                    ..
                } = &integer
                else {
                    unreachable!()
                };
                width != int_width || is_character != int_character
            }
            TypeConstraint::Unknown { .. } => {
                store_width > 0
                    && store_width < 8
                    && store_width * 8
                        == match &integer {
                            TypeConstraint::Integer { width, .. } => *width,
                            _ => 0,
                        }
            }
            _ => false,
        };
        if !needs_convert {
            return value.clone();
        }
        let TypeConstraint::Integer { signedness, .. } = &integer else {
            unreachable!()
        };
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from(if *signedness == khymics_core::ir::Signedness::Unsigned {
                    "uint_convert"
                } else {
                    "int_convert"
                }),
                operand: value.clone(),
            },
            integer,
            value.evidence.clone(),
        ))
    }

    /// 拆箱读收成 `(T)obj` 之后，`il2cpp_object_unbox` 的结果没人再读时删掉。
    fn drop_unread_object_unbox(
        method: &SemanticMethod,
        folded_unbox_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let mut reads: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && Arc::ptr_eq(target, &node)
                    {
                        continue;
                    }
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        reads.insert(*id);
                    }
                }
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                        if Self::is_unbox_intrinsic(value) && (arguments.len() <= 1 || folded_unbox_locals.contains(id)))
                    && !reads.contains(id)
                {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }
                if let SemanticStatementKind::Expression { value } = &statement.kind
                    && Self::is_unbox_intrinsic(value)
                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if arguments.len() <= 1)
                {
                    folded.set(folded.get() + 1);
                    changed = true;
                    continue;
                }
                kept.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(kept),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn record_unbox_local(
        pointer: &Arc<SemanticExpression>,
        assignments: &Definitions,
        folded_unbox_locals: &mut HashSet<i32>,
    ) {
        let mut current = pointer.clone();
        let mut seen: HashSet<i32> = HashSet::new();
        loop {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                if !seen.insert(*id) {
                    return;
                }
                folded_unbox_locals.insert(*id);
                let Some(next) = assignments.get(id) else {
                    return;
                };
                current = next.clone();
                continue;
            }
            if let Some((basis, _added)) = Self::displaced_base(&current) {
                current = basis;
                continue;
            }
            return;
        }
    }

    /// 内联 `UnBox(obj, expected)` 的类型守卫。位移必须来自画像。拆箱收成 `(T)obj` 之后，这次比较在源码里没有对应物。
    fn fold_element_class_guard(
        method: &SemanticMethod,
        element_class: Option<i64>,
        folded: &Cell<i32>,
    ) -> SemanticMethod {
        let Some(offset) = element_class else {
            return method.clone();
        };
        let assignments = Self::single_assignments_exact(method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if block.statements.is_empty() {
                continue;
            }
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &block.statements.last().unwrap().kind
            else {
                continue;
            };
            if !Self::is_element_class_compare(condition, &assignments, offset) {
                continue;
            }
            let Some(success) =
                Self::try_throw_versus_fallthrough(method, *true_block, *false_block)
            else {
                continue;
            };
            let mut statements: Vec<SemanticStatement> =
                block.statements[..block.statements.len() - 1].to_vec();
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: success,
                },
                evidence: block.statements.last().unwrap().evidence.clone(),
            });
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    Arc::from(statements),
                    block.exception_successors.clone(),
                ),
            );
            folded.set(folded.get() + 1);
        }

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn try_throw_versus_fallthrough(
        method: &SemanticMethod,
        true_block: i32,
        false_block: i32,
    ) -> Option<i32> {
        let true_throws = Self::is_throw_block(method, true_block);
        let false_throws = Self::is_throw_block(method, false_block);
        if true_throws == false_throws {
            return None;
        }
        Some(if true_throws { false_block } else { true_block })
    }

    fn is_throw_block(method: &SemanticMethod, block_id: i32) -> bool {
        let Some(block) = method.blocks.iter().find(|block| block.id == block_id) else {
            return false;
        };
        for statement in block.statements.iter() {
            if matches!(statement.kind, SemanticStatementKind::Throw { .. }) {
                return true;
            }
            if let SemanticStatementKind::Expression { value } = &statement.kind
                && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
            {
                let lower = name.to_ascii_lowercase();
                if lower.contains("raise") || lower.contains("invalidcast") {
                    return true;
                }
            }
        }
        false
    }

    fn is_element_class_compare(
        condition: &Arc<SemanticExpression>,
        assignments: &Definitions,
        offset: i64,
    ) -> bool {
        let current = Self::unwrap(condition, assignments);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return false;
        };
        if !matches!(operator.as_ref(), "!=" | "==" | "cmp" | "cmpne" | "cmpeq") {
            return false;
        }
        let (Some(left_basis), Some(right_basis)) = (
            Self::try_element_class_basis(left, assignments, offset),
            Self::try_element_class_basis(right, assignments, offset),
        ) else {
            return false;
        };
        let left_type = Self::is_type_metadata_load(&left_basis, assignments)
            || Self::is_resolved_value_type(&left_basis, assignments);
        let right_type = Self::is_type_metadata_load(&right_basis, assignments)
            || Self::is_resolved_value_type(&right_basis, assignments);
        // obj->klass 已被前置 `obj is T` 折成同一类型令牌 K 时，退化为恒假自比较。
        left_type != right_type
            || (left_type
                && right_type
                && SemanticDefinitions::structurally_equal(&left_basis, &right_basis))
    }

    fn try_element_class_basis(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        offset: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let current = Self::unwrap(expression, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound")
            || arguments.len() < 2
            || !Self::is_offset(&arguments[1], offset)
        {
            return None;
        }
        let basis = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);

        if Self::is_type_metadata_load(&basis, assignments)
            || Self::is_resolved_value_type(&basis, assignments)
        {
            return Some(basis);
        }

        // obj->klass：load(obj) 或 load(obj, 0)
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: klass_args,
            ..
        } = &basis.kind
            && matches!(&basis.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound"))
        {
            if klass_args.len() == 1 {
                return Some(Self::unwrap(&Arc::new(klass_args[0].clone()), assignments));
            }
            if klass_args.len() >= 2 && Self::is_offset(&klass_args[1], 0) {
                return Some(Self::unwrap(&Arc::new(klass_args[0].clone()), assignments));
            }
        }

        Some(basis)
    }

    // ---- 载荷谓词家族 ----

    fn is_cast_class_exact(
        expression: &SemanticExpression,
        assignments: &Definitions,
        cast_class: Option<i64>,
    ) -> bool {
        let Some(offset) = cast_class else {
            return false;
        };
        let current = Self::unwrap(&Arc::new(expression.clone()), assignments);
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.unknown"
                && arguments.len() >= 2
                && Self::is_offset(&arguments[1], offset))
    }

    fn is_type_metadata_load_exact(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        every: Option<&HashMap<i32, Arc<[Arc<SemanticExpression>]>>>,
        depth: i32,
    ) -> bool {
        if depth > 6 {
            return false;
        }
        let current = Self::unwrap(expression, assignments);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(every) = every
            && let Some(definitions) = every.get(id)
            && definitions.len() > 1
        {
            // 两条路径各从自己的 TypeInfo 槽取出 klass，再汇合去 Box。每一边都是类型元数据才认。
            return definitions.iter().all(|definition| {
                Self::is_type_metadata_load_exact(definition, assignments, Some(every), depth + 1)
            });
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
            && let Some((_assembly, usage_name)) = try_parse_type_usage_name(name)
        {
            // 数组 TypeInfo 不是装箱 klass。
            return ManagedArrayType::rank_of_name(&usage_name) == 0;
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() {
            return false;
        }
        let basis = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
        matches!(&basis.kind, SemanticExpressionKind::Constant { value, .. } if *value != ConstValue::Null)
            || Self::is_type_metadata_load_exact(&basis, assignments, every, depth + 1)
    }

    fn is_scalar_payload(expression: &SemanticExpression, assignments: &Definitions) -> bool {
        let current = Self::unwrap(&Arc::new(expression.clone()), assignments);
        // 「是个加法就是地址」只对 64 位的值成立：w 寄存器里算出来的和放不下 AArch64 的地址。
        if (Self::is_address(&current)
            && !Self::is_narrow_value(&current)
            && !Self::is_narrow_value(expression))
            || Self::is_type_metadata_load_exact(&current, assignments, None, 0)
            || matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized"))
        {
            return false;
        }

        if let SemanticExpressionKind::Constant { value, .. } = &current.kind {
            return matches!(
                value,
                ConstValue::I32(_)
                    | ConstValue::U32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U64(_)
                    | ConstValue::I16(_)
                    | ConstValue::U16(_)
                    | ConstValue::U8(_)
                    | ConstValue::I8(_)
                    | ConstValue::Bool(_)
                    | ConstValue::F32(_)
                    | ConstValue::F64(_)
                    | ConstValue::Char(_)
            );
        }
        matches!(
            current.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        )
    }

    fn is_narrow_value(expression: &SemanticExpression) -> bool {
        matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            || matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width <= 32)
    }

    fn scalar_integer(name: &str, evidence: &EvidenceSet) -> Option<TypeConstraint> {
        let integer = |width: i32, signedness: khymics_core::ir::Signedness, is_character: bool| {
            TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            }
        };
        match name {
            "SByte" => Some(integer(8, khymics_core::ir::Signedness::Signed, false)),
            "Byte" => Some(integer(8, khymics_core::ir::Signedness::Unsigned, false)),
            "Int16" => Some(integer(16, khymics_core::ir::Signedness::Signed, false)),
            "UInt16" => Some(integer(16, khymics_core::ir::Signedness::Unsigned, false)),
            "Char" => Some(integer(16, khymics_core::ir::Signedness::Unsigned, true)),
            "Int32" => Some(integer(32, khymics_core::ir::Signedness::Signed, false)),
            "UInt32" => Some(integer(32, khymics_core::ir::Signedness::Unsigned, false)),
            "Int64" => Some(integer(64, khymics_core::ir::Signedness::Signed, false)),
            "UInt64" => Some(integer(64, khymics_core::ir::Signedness::Unsigned, false)),
            _ => None,
        }
    }

    /// 枚举（metadata 字段表里有 `value__`）或整数。
    fn is_enum_or_integer(
        payload: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        match &payload.ty {
            TypeConstraint::Unknown { .. } => true,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => true,
            TypeConstraint::ManagedValue { ty, .. } => lookup.is_some_and(|lookup| {
                lookup
                    .find_instance_field_by_name(ty, "value__", None)
                    .is_some()
            }),
            _ => false,
        }
    }

    fn is_offset(expression: &SemanticExpression, offset: i64) -> bool {
        SemanticConstants::try_int64(expression) == Some(offset)
    }

    fn has_constant_displacement(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Binary { operator, left, right }
            if matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
                && (SemanticConstants::try_int64(left).is_some()
                    || SemanticConstants::try_int64(right).is_some()))
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(name.as_ref(), "arm64.add" | "ptr.add" | "arm64.sub" | "ptr.subtract")
                    && arguments.len() >= 2
                    && (SemanticConstants::try_int64(&arguments[0]).is_some()
                        || SemanticConstants::try_int64(&arguments[1]).is_some()))
    }

    /// 局部的每一处定义都是栈地址。单赋值表解不开汇合，不能再把它当成标量载荷。
    fn address_definitions(
        raw_payload: &SemanticExpression,
        payload: &Arc<SemanticExpression>,
        assignments: &Definitions,
        every: &HashMap<i32, Arc<[Arc<SemanticExpression>]>>,
    ) -> bool {
        let local_id = match (&raw_payload.kind, &payload.kind) {
            (SemanticExpressionKind::Local { id, .. }, _) => Some(*id),
            (_, SemanticExpressionKind::Local { id, .. }) => Some(*id),
            _ => None,
        };
        let Some(local_id) = local_id else {
            return false;
        };
        let Some(definitions) = every.get(&local_id) else {
            return false;
        };
        if definitions.is_empty() {
            return false;
        }
        definitions.iter().all(|definition| {
            let unwrapped = Self::unwrap(definition, assignments);
            Self::is_address(&unwrapped)
                || super::address_form::AddressForm::of(definition, assignments).is_frame()
        })
    }

    /// `il2cpp_defaults.*_class` 或 `typeof(T)` 能对上标量时，载体用那个类型。
    fn boxed_scalar_type(
        type_argument: &Arc<SemanticExpression>,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        let current = Self::unwrap(type_argument, assignments);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.unknown"
            && arguments.len() >= 2
            && let Some(offset) = SemanticConstants::try_int64(&arguments[1])
            && let Some(defaults) = layout.defaults_class_at(offset)
            && Self::is_scalar_class_name(&defaults.name)
        {
            return Some(TypeConstraint::ManagedValue {
                ty: defaults,
                evidence: evidence.clone(),
            });
        }

        // 运行时结构推断收好的 defaults 类（metadata.type 值形）。
        if let Some(canonical) = Self::is_defaults_class_token(&current, layout)
            && Self::is_scalar_class_name(&canonical.name)
        {
            return Some(TypeConstraint::ManagedValue {
                ty: canonical,
                evidence: evidence.clone(),
            });
        }

        if Self::is_boolean_type(type_argument, assignments) {
            return Some(TypeConstraint::ManagedValue {
                ty: TypeKey::new("mscorlib.dll", "System", "Boolean"),
                evidence: evidence.clone(),
            });
        }

        None
    }

    fn boxed_scalar_full_name(
        type_argument: &Arc<SemanticExpression>,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
    ) -> Option<String> {
        if let Some(TypeConstraint::ManagedValue { ty: defaults, .. }) =
            Self::boxed_scalar_type(type_argument, assignments, layout, &type_argument.evidence)
            && defaults.namespace.as_ref() == "System"
        {
            return Some(format!("System.{}", defaults.name));
        }
        if let Some(literal) = Self::literal_class(type_argument, assignments)
            && literal.namespace.as_ref() == "System"
            && Self::is_scalar_class_name(&literal.name)
        {
            return Some(format!("System.{}", literal.name));
        }
        None
    }

    fn is_scalar_class_name(name: &str) -> bool {
        matches!(
            name,
            "Boolean"
                | "Byte"
                | "SByte"
                | "Char"
                | "Int16"
                | "UInt16"
                | "Int32"
                | "UInt32"
                | "Int64"
                | "UInt64"
                | "Single"
                | "Double"
                | "Decimal"
        )
    }

    fn scalar_bytes(name: &str) -> Option<i32> {
        match name {
            "Boolean" | "Byte" | "SByte" => Some(1),
            "Char" | "Int16" | "UInt16" => Some(2),
            "Int32" | "UInt32" | "Single" => Some(4),
            "Int64" | "UInt64" | "Double" => Some(8),
            _ => None,
        }
    }

    /// 装箱的是不超过 32 位的整数基元时给出它的整数类型。
    fn boxed_integer_type(
        type_argument: &Arc<SemanticExpression>,
        assignments: &Definitions,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        let current = Self::unwrap(type_argument, assignments);
        let TypeConstraint::ManagedReference {
            ty: Some(boxed), ..
        } = &current.ty
        else {
            return None;
        };
        if boxed.namespace.as_ref() != "System" {
            return None;
        }
        match boxed.name.as_ref() {
            "Int32" => Self::scalar_integer("Int32", evidence),
            "UInt32" => Self::scalar_integer("UInt32", evidence),
            "Int16" => Self::scalar_integer("Int16", evidence),
            "UInt16" => Self::scalar_integer("UInt16", evidence),
            "SByte" => Self::scalar_integer("SByte", evidence),
            "Byte" => Self::scalar_integer("Byte", evidence),
            _ => None,
        }
    }

    fn is_boolean_type(expression: &Arc<SemanticExpression>, assignments: &Definitions) -> bool {
        let current = Self::unwrap(expression, assignments);
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if try_parse_type_usage_name(name).is_some_and(|(_assembly, full_name)| {
            matches!(full_name.as_str(), "Boolean" | "System.Boolean" | "bool")
                || full_name.ends_with(".Boolean")
        }))
    }

    fn is_resolved_value_type_exact(
        expression: &SemanticExpression,
        assignments: &Definitions,
    ) -> bool {
        let current = Self::unwrap(&Arc::new(expression.clone()), assignments);
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if try_parse_type_usage_name(name).is_some_and(|(_assembly, full_name)| {
            ManagedArrayType::rank_of_name(&full_name) == 0
        }))
    }

    fn same_payload(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: first, .. },
                SemanticExpressionKind::Local { id: second, .. },
            ) => first == second,
            (
                SemanticExpressionKind::Parameter { index: first, .. },
                SemanticExpressionKind::Parameter { index: second, .. },
            ) => first == second,
            _ => false,
        }
    }

    fn consume_stores(
        consumed: &mut HashSet<i32>,
        stores: &HashMap<SlotKey, Arc<SemanticExpression>>,
        payload: &SemanticExpression,
    ) {
        for (key, value) in stores {
            if Self::same_payload(payload, value) {
                consumed.insert(key.local);
            }
        }
    }

    /// C# `IsAddress`（3113–3125 行）：`+`/`add` 二元式或 `arm64.add`/`ptr.add`/`arm64.store_writeback`
    /// 内联。本文件既有 `is_address`（3217 行，类型口径）是另一判据，不改；TryBox 各处用这个
    /// 结构口径（`payloadIsAddress` 分支与 `IsScalarPayload` 内已用类型口径者，逐处标注）。
    fn is_address_binary(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
            if matches!(operator.as_ref(), "+" | "add"))
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "arm64.add" | "ptr.add" | STORE_WRITEBACK))
    }

    /// C# `IsNarrowValue`（3113–3118 行）：≤32 位整数/浮点、或由窄值与常数做
    /// `+ - * add sub mul` 得到的值。本文件既有 `is_narrow_value` 只看类型；TryBox 的
    /// `payloadIsAddress` 按 C# 原式走这个递归版。
    fn is_narrow_value_cs(expression: &SemanticExpression) -> bool {
        match &expression.ty {
            TypeConstraint::Integer { width, .. } if *width > 0 && *width < 64 => return true,
            TypeConstraint::Float { .. } => return true,
            _ => {}
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "+" | "-" | "*" | "add" | "sub" | "mul")
            && (Self::is_narrow_value_cs(left) || Self::is_narrow_value_cs(right))
            && (Self::is_narrow_value_cs(left)
                || matches!(left.kind, SemanticExpressionKind::Constant { .. }))
            && (Self::is_narrow_value_cs(right)
                || matches!(right.kind, SemanticExpressionKind::Constant { .. }))
        {
            return true;
        }
        false
    }

    /// C# `IsValueOfBoxedType`（2604–2623 行）。
    fn is_value_of_boxed_type(
        type_argument: &SemanticExpression,
        raw_payload: &SemanticExpression,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let shape_ok = matches!(
            raw_payload.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::NewObject { .. }
        ) || matches!(&raw_payload.kind, SemanticExpressionKind::Unary { operator, .. }
            if operator.as_ref() == "cast")
            || matches!(&raw_payload.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Default" && arguments.is_empty());
        if !shape_ok {
            return false;
        }
        let TypeConstraint::ManagedValue { ty: value, .. } = &raw_payload.ty else {
            return false;
        };
        let klass = Self::unwrap(&Arc::new(type_argument.clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &klass.kind else {
            return false;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(boxed), ..
        } = &klass.ty
        else {
            return false;
        };
        TypeKey::same_definition(value, boxed)
            || Self::is_shared_enum_of(value, boxed, lookup)
            || try_parse_type_usage_name(name)
                .is_some_and(|(_a, usage)| usage == value.definition().full_name())
    }

    /// C# `IsSharedEnumOf`（3073–3077 行）。
    fn is_shared_enum_of(
        placeholder: &TypeKey,
        boxed: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let Some((width, signedness)) = Self::shared_enum_underlying(placeholder) else {
            return false;
        };
        let Some(lookup) = lookup else {
            return false;
        };
        let Some(binding) = lookup.find_instance_field_by_name(boxed, "value__", None) else {
            return false;
        };
        matches!(&binding.ty, TypeConstraint::Integer { width: w, signedness: s, .. }
            if *w == width && *s == signedness)
    }

    /// C# `SharedEnumUnderlying`（3079–3093 行）。
    fn shared_enum_underlying(key: &TypeKey) -> Option<(i32, Signedness)> {
        if !(key.namespace.is_empty() || key.namespace.as_ref() == "System") {
            return None;
        }
        match key.name.as_ref() {
            "SByteEnum" => Some((8, Signedness::Signed)),
            "ByteEnum" => Some((8, Signedness::Unsigned)),
            "Int16Enum" => Some((16, Signedness::Signed)),
            "UInt16Enum" => Some((16, Signedness::Unsigned)),
            "Int32Enum" => Some((32, Signedness::Signed)),
            "UInt32Enum" => Some((32, Signedness::Unsigned)),
            "Int64Enum" => Some((64, Signedness::Signed)),
            "UInt64Enum" => Some((64, Signedness::Unsigned)),
            _ => None,
        }
    }

    /// C# `LeadingFieldOwnerOfBoxedType`（2558–2602 行）。
    fn leading_field_owner_of_boxed_type(
        type_argument: &SemanticExpression,
        raw_payload: &SemanticExpression,
        assignments: &Definitions,
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(owner),
            is_static: false,
        } = &raw_payload.kind
        else {
            return None;
        };
        if !matches!(
            owner.kind,
            SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Field { .. }
        ) {
            return None;
        }
        let candidate = match &owner.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
            TypeConstraint::ManagedByRef { ty: Some(ty), .. } => Some(ty.clone()),
            _ => None,
        }?;
        let klass = Self::unwrap(&Arc::new(type_argument.clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &klass.kind else {
            return None;
        };
        let matches_boxed = (matches!(&klass.ty, TypeConstraint::ManagedReference { ty: Some(boxed), .. }
            if TypeKey::same_definition(&candidate, boxed)))
            || try_parse_type_usage_name(name)
                .is_some_and(|(_a, usage)| usage == candidate.definition().full_name());
        if !matches_boxed {
            return None;
        }
        let first =
            lookup.find_instance_field(&candidate, 0, Some(&method.method.declaring_type))?;
        if first.key.name.as_ref() == &*field_key.name {
            Some(owner.clone())
        } else {
            None
        }
    }

    /// C# `LeadingFieldOfWiderValue`（2503–2532 行）。
    fn leading_field_of_wider_value(
        type_argument: &SemanticExpression,
        raw_payload: &SemanticExpression,
        payload: &SemanticExpression,
        assignments: &Definitions,
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        let unwrapped = Self::unwrap(&Arc::new(type_argument.clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic { .. } = &unwrapped.kind else {
            return None;
        };
        let TypeConstraint::ManagedReference {
            ty: Some(boxed), ..
        } = &unwrapped.ty
        else {
            return None;
        };
        if boxed.namespace.as_ref() != "System" {
            return None;
        }
        let size = Self::scalar_bytes(&boxed.name)?;
        let TypeConstraint::ManagedValue { ty: wider, .. } = &payload.ty else {
            return None;
        };
        if TypeKey::same_definition(wider, boxed) {
            return None;
        }
        let leading = lookup.find_instance_field(wider, 0, Some(&method.method.declaring_type))?;
        if ProposalVerifier::width_of(&leading.ty) != size {
            return None;
        }
        let is_float = matches!(leading.ty, TypeConstraint::Float { .. });
        let boxed_float = matches!(boxed.name.as_ref(), "Single" | "Double");
        if is_float != boxed_float {
            return None;
        }
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: leading.key.clone(),
                receiver: Some(SemanticForwarding::forwardable(
                    &Arc::new(raw_payload.clone()),
                    &Arc::new(payload.clone()),
                    assignments,
                )),
                is_static: false,
            },
            leading.ty.clone(),
            payload.evidence.clone(),
        )))
    }

    /// C# `SingleFieldValue`（3023–3050 行）。
    fn single_field_value(
        type_argument: &SemanticExpression,
        raw_payload: &SemanticExpression,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        if !matches!(
            raw_payload.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
        ) {
            return None;
        }
        let unwrapped = Self::unwrap(&Arc::new(type_argument.clone()), assignments);
        if !matches!(
            unwrapped.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(boxed), ..
        } = &unwrapped.ty
        else {
            return None;
        };
        if lookup.is_value_type(boxed, None) != Some(true) {
            return None;
        }
        let fields = lookup.value_type_instance_fields(boxed, None)?;
        if fields.len() != 1 {
            return None;
        }
        let field = &fields[0];
        let shape_ok = (matches!(field.ty, TypeConstraint::ManagedReference { .. })
            && matches!(raw_payload.ty, TypeConstraint::ManagedReference { .. }))
            || matches!(
                (&field.ty, &raw_payload.ty),
                (
                    TypeConstraint::ManagedValue { ty: fv, .. },
                    TypeConstraint::ManagedValue { ty: pv, .. },
                ) if TypeKey::same_definition(fv, pv)
            );
        if !shape_ok {
            return None;
        }
        let evidence = raw_payload.evidence.clone();
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::NewObject {
                object_type: boxed.clone(),
                arguments: Arc::from(vec![raw_payload.clone()]),
                parameter_types: Arc::from(vec![field.ty.clone()]),
                members: Arc::from(vec![field.key.clone()]),
                collection_items: Arc::from(Vec::new()),
            },
            TypeConstraint::ManagedValue {
                ty: boxed.clone(),
                evidence: evidence.clone(),
            },
            evidence,
        )))
    }

    /// C# `SmallStructZero`（3056–3071 行）。
    fn small_struct_zero(
        type_argument: &SemanticExpression,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        let unwrapped = Self::unwrap(&Arc::new(type_argument.clone()), assignments);
        if !matches!(
            unwrapped.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. }
        ) {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(boxed), ..
        } = &unwrapped.ty
        else {
            return None;
        };
        if lookup.is_value_type(boxed, None) != Some(true) {
            return None;
        }
        if boxed.namespace.as_ref() == "System"
            && (Self::is_scalar_class_name(&boxed.name)
                || matches!(boxed.name.as_ref(), "IntPtr" | "UIntPtr"))
        {
            return None;
        }
        if lookup
            .find_instance_field_by_name(boxed, "value__", None)
            .is_some()
        {
            return None;
        }
        let size = lookup.unboxed_instance_size(boxed, None)?;
        if size <= 0 || size > 8 {
            return None;
        }
        Some(Arc::new(SemanticExpression::new(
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
            TypeConstraint::ManagedValue {
                ty: boxed.clone(),
                evidence: evidence.clone(),
            },
            evidence.clone(),
        )))
    }

    /// C# `TryJoinedAddressPayload`（2360–2418 行）。
    fn try_joined_address_payload(
        raw_payload: &SemanticExpression,
        payload: &SemanticExpression,
        type_argument: &SemanticExpression,
        assignments: &Definitions,
        stores: &mut BoxedStores,
        call_evidence: &EvidenceSet,
        call_type: &TypeConstraint,
        layout: &dyn IStaticFieldLookup,
    ) -> Option<Arc<SemanticExpression>> {
        let local_id = match &raw_payload.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => match &payload.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            },
        }?;
        let definitions = stores.every.get(&local_id)?;
        if definitions.len() < 2 {
            return None;
        }
        let mut keys: Vec<SlotKey> = Vec::with_capacity(definitions.len());
        for definition in definitions.iter() {
            let address = Self::unwrap(definition, assignments);
            if !Self::is_address_binary(&address) {
                return None;
            }
            let key = Self::try_slot_key(&address)?;
            if stores.store_counts.get(&key).copied().unwrap_or(0) != 1 {
                return None;
            }
            let stored = stores.by_local.get(&key)?;
            if !Self::is_scalar_payload(stored, assignments) {
                return None;
            }
            keys.push(key);
        }
        let carrier_type = Self::boxed_scalar_type(
            &Arc::new(type_argument.clone()),
            assignments,
            layout,
            call_evidence,
        )
        .unwrap_or_else(|| call_type.clone());
        let mut carrier: Option<Arc<SemanticExpression>> = None;
        for key in &keys {
            if let Some(existing) = stores.carriers.get(key) {
                carrier = Some(existing.clone());
                break;
            }
        }
        let carrier = carrier.unwrap_or_else(|| {
            let created = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Local {
                    id: stores.next_local_id,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                carrier_type,
                call_evidence.clone(),
            ));
            stores.next_local_id += 1;
            created
        });
        for key in &keys {
            stores.carriers.insert(*key, carrier.clone());
        }
        Some(carrier)
    }

    /// C# `IsNonScalarStructBox`（984–998 行）。`IsPrimitiveValueType` 在 Rust 侧为
    /// F8 `is_primitive_value_type_key`（fact_db_semantic_adapters_hierarchy.rs:86），
    /// 此处以基元名表近似其谓词（见该文件）；需要时再切到确切 API。
    fn is_non_scalar_struct_box(
        type_argument: &SemanticExpression,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let Some(lookup) = lookup else {
            return false;
        };
        let Some(TypeConstraint::ManagedValue { ty: boxed_type, .. }) = Self::boxed_class_type(
            &Arc::new(type_argument.clone()),
            assignments,
            Some(lookup),
            None,
            &EvidenceSet::empty(),
        ) else {
            return false;
        };
        if Self::is_primitive_value_type_key(&boxed_type) {
            return false;
        }
        let is_enum = lookup
            .value_type_instance_fields(&boxed_type, None)
            .is_some_and(|fields| ValueImageDecoding::is_enum_layout(&fields));
        !is_enum
    }

    /// 基元值类型键（System 基元名表）。对应 C# `FactDbSemanticAdapters.IsPrimitiveValueType`。
    fn is_primitive_value_type_key(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "Byte"
                    | "SByte"
                    | "Char"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
                    | "Decimal"
                    | "IntPtr"
                    | "UIntPtr"
                    | "DateTime"
            )
    }

    /// C# `BooleanBits`（1006–1029 行）。
    fn boolean_bits(
        boxed: &Arc<SemanticExpression>,
        box_call: &SemanticExpression,
        assignments: &Definitions,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &box_call.kind else {
            return boxed.clone();
        };
        if arguments.is_empty()
            || !Self::is_boolean_type(&Arc::new(arguments[0].clone()), assignments)
        {
            return boxed.clone();
        }
        let candidate: Arc<SemanticExpression> =
            if let SemanticExpressionKind::Unary { operator, operand } = &boxed.kind
                && operator.as_ref() == "truncate"
                && matches!(&boxed.ty, TypeConstraint::Integer { width: 1, .. })
                && matches!(&operand.ty, TypeConstraint::Integer { width, .. } if *width > 1)
            {
                operand.clone()
            } else {
                boxed.clone()
            };
        let wide = matches!(&candidate.ty, TypeConstraint::Integer { width, .. } if *width > 1);
        let is_parameter = matches!(candidate.kind, SemanticExpressionKind::Parameter { .. });
        let is_undefined_local = matches!(&candidate.kind, SemanticExpressionKind::Local { id, .. }
            if !assignments.contains_key(id));
        if wide && !is_parameter && !is_undefined_local {
            IntegerStrengthFolding::as_boolean(&candidate, assignments)
        } else {
            boxed.clone()
        }
    }

    /// C# `TypedAsBoxed`（1041–1061 行）。
    fn typed_as_boxed(
        boxed: &Arc<SemanticExpression>,
        box_call: &SemanticExpression,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Unary { operator, .. } = &boxed.kind else {
            return boxed.clone();
        };
        if !matches!(
            operator.as_ref(),
            "float_convert"
                | "int_convert"
                | "uint_convert"
                | "sign_extend"
                | "zero_extend"
                | "truncate"
        ) {
            return boxed.clone();
        }
        if matches!(
            boxed.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        ) {
            return boxed.clone();
        }
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &box_call.kind else {
            return boxed.clone();
        };
        if arguments.is_empty() {
            return boxed.clone();
        }
        let Some(scalar) = Self::boxed_scalar_type(
            &Self::unwrap(&Arc::new(arguments[0].clone()), assignments),
            assignments,
            layout,
            &box_call.evidence,
        ) else {
            return boxed.clone();
        };
        let Some(primitive) = PrimitiveValueFieldFolding::primitive_constraint(&scalar) else {
            return boxed.clone();
        };
        if !matches!(
            primitive,
            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
        ) {
            return boxed.clone();
        }
        if operator.as_ref() == "float_convert"
            && !matches!(primitive, TypeConstraint::Float { .. })
        {
            return boxed.clone();
        }
        Arc::new(SemanticExpression::new(
            boxed.kind.clone(),
            primitive,
            boxed.evidence.clone(),
        ))
    }

    /// C# `AsBoxedEnum`（1069–1090 行）。
    fn as_boxed_enum(
        boxed: &Arc<SemanticExpression>,
        box_call: &SemanticExpression,
        method: &SemanticMethod,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Arc<SemanticExpression> {
        let boxed_is_int_or_unknown_const = matches!(boxed.ty, TypeConstraint::Integer { .. })
            || (matches!(boxed.kind, SemanticExpressionKind::Constant { .. })
                && matches!(boxed.ty, TypeConstraint::Unknown { .. }));
        if !boxed_is_int_or_unknown_const {
            return boxed.clone();
        }
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &box_call.kind else {
            return boxed.clone();
        };
        if arguments.is_empty() {
            return boxed.clone();
        }
        let Some(klass) = Self::literal_class(&arguments[0], assignments) else {
            return boxed.clone();
        };
        let Some(lookup) = lookup else {
            return boxed.clone();
        };
        let Some(binding) =
            lookup.find_instance_field(&klass, 0, Some(&method.method.declaring_type))
        else {
            return boxed.clone();
        };
        if binding.key.name.as_ref() != "value__" {
            return boxed.clone();
        }
        let TypeConstraint::Integer { .. } = binding.ty else {
            return boxed.clone();
        };
        let enum_type = TypeConstraint::Enum {
            ty: klass,
            underlying: Box::new(binding.ty.clone()),
            evidence: boxed.evidence.clone(),
        };
        if matches!(boxed.kind, SemanticExpressionKind::Constant { .. }) {
            Arc::new(SemanticExpression::new(
                boxed.kind.clone(),
                enum_type,
                boxed.evidence.clone(),
            ))
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: boxed.clone(),
                },
                enum_type,
                boxed.evidence.clone(),
            ))
        }
    }

    /// C# `FloatingBits`（1092–1120 行）。
    fn floating_bits(
        boxed: &Arc<SemanticExpression>,
        box_call: &SemanticExpression,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
    ) -> Arc<SemanticExpression> {
        if !matches!(&boxed.kind, SemanticExpressionKind::Constant { value, .. }
            if !matches!(value, ConstValue::F32(_) | ConstValue::F64(_)))
        {
            return boxed.clone();
        }
        let Some(bits) = SemanticConstants::try_int64(boxed) else {
            return boxed.clone();
        };
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &box_call.kind else {
            return boxed.clone();
        };
        if arguments.is_empty() {
            return boxed.clone();
        }
        let klass = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
        let name: Option<String> =
            match Self::boxed_scalar_type(&klass, assignments, layout, &box_call.evidence) {
                Some(TypeConstraint::ManagedValue { ty, .. })
                    if ty.namespace.as_ref() == "System" =>
                {
                    Some(format!("System.{}", ty.name))
                }
                _ => match &klass.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                        try_parse_type_usage_name(name).map(|(_a, full)| full)
                    }
                    _ => None,
                },
            };
        match name.as_deref() {
            Some("System.Double") => Arc::new(SemanticExpression::constant(
                ConstValue::F64(f64::from_bits(bits as u64)),
                TypeConstraint::Float {
                    width: 64,
                    evidence: boxed.evidence.clone(),
                },
                boxed.evidence.clone(),
            )),
            Some("System.Single") if (i32::MIN as i64..=u32::MAX as i64).contains(&bits) => {
                Arc::new(SemanticExpression::constant(
                    ConstValue::F32(f32::from_bits(bits as u32)),
                    TypeConstraint::Float {
                        width: 32,
                        evidence: boxed.evidence.clone(),
                    },
                    boxed.evidence.clone(),
                ))
            }
            _ => boxed.clone(),
        }
    }

    /// C# `PayloadAddress`（1368–1432 行）：`UnBox(obj, K)` 的结果当地址用。
    fn payload_address(
        value: &Arc<SemanticExpression>,
        assignments: &Definitions,
        kinds: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        let evidence = &value.evidence;
        if !Self::is_unbox_name(name) || arguments.len() < 2 {
            return None;
        }
        let (obj, klass_arg) = (Arc::new(arguments[0].clone()), &arguments[1]);
        let ty = Self::literal_class(klass_arg, assignments)?;
        if Self::nullable_class(klass_arg, assignments).is_some() {
            return None;
        }
        let boxed_object_type = || TypeConstraint::ManagedReference {
            ty: Some(boxed_object()),
            evidence: evidence.clone(),
        };
        let native_pointer = TypeConstraint::NativePointer {
            pointee: None,
            address_space: MemoryRegion::UnknownHeap,
            evidence: evidence.clone(),
        };
        let unsafe_call = |method_name: &str,
                           generic: &TypeKey,
                           args: Vec<SemanticExpression>,
                           params: Vec<TypeConstraint>,
                           result: TypeConstraint|
         -> Arc<SemanticExpression> {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: Some(
                        MethodKey::new(unsafe_type_key(), method_name)
                            .with_generic_arity(1)
                            .with_generic_arguments(Arc::from(vec![generic.clone()])),
                    ),
                    display_name: Arc::from(format!("Unsafe.{}", method_name)),
                    receiver: None,
                    arguments: Arc::from(args),
                    dispatch: CallDispatch::Direct,
                    parameter_types: Arc::from(params),
                    structure_return: None,
                    inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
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
                result,
                evidence.clone(),
            ))
        };

        if kinds.is_some_and(|k| k.is_value_type(&ty, Some(context)) == Some(false)) {
            let raw = TypeKey::new("mscorlib.dll", "System", "Byte");
            let box_ty = TypeKey::with_generic_arguments(
                "mscorlib.dll",
                "System.Runtime.CompilerServices",
                "StrongBox`1",
                Arc::from(vec![raw.clone()]),
            );
            let first = TypeConstraint::Integer {
                width: 8,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            };
            let header = unsafe_call(
                "As",
                &box_ty,
                vec![SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: obj.clone(),
                    },
                    TypeConstraint::ManagedReference {
                        ty: Some(ty.clone()),
                        evidence: evidence.clone(),
                    },
                    evidence.clone(),
                )],
                vec![boxed_object_type()],
                TypeConstraint::ManagedReference {
                    ty: Some(box_ty.clone()),
                    evidence: evidence.clone(),
                },
            );
            let field = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: FieldKey::new(box_ty.clone(), "Value"),
                    receiver: Some(header),
                    is_static: false,
                },
                first,
                evidence.clone(),
            ));
            let managed_byref = TypeConstraint::ManagedByRef {
                ty: Some(raw.clone()),
                evidence: evidence.clone(),
                direction: khymics_core::ir::ByRefDirection::Ref,
                erased_reference: false,
            };
            return Some(unsafe_call(
                "AsPointer",
                &raw,
                vec![(*field).clone()],
                vec![managed_byref],
                native_pointer,
            ));
        }

        let managed = TypeConstraint::ManagedByRef {
            ty: Some(ty.clone()),
            evidence: evidence.clone(),
            direction: khymics_core::ir::ByRefDirection::Ref,
            erased_reference: false,
        };
        let payload = unsafe_call(
            "Unbox",
            &ty,
            vec![(*obj).clone()],
            vec![boxed_object_type()],
            managed.clone(),
        );
        Some(unsafe_call(
            "AsPointer",
            &ty,
            vec![(*payload).clone()],
            vec![managed],
            native_pointer,
        ))
    }

    /// C# `MarkedBox`（217–227 行）+ `CopiedIntoMerged`（229–233 行）。
    fn marked_box(
        assign_target: &Arc<SemanticExpression>,
        assign_value: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        method: &SemanticMethod,
        assignments: &Definitions,
    ) -> Arc<SemanticExpression> {
        let is_box_op = matches!(
            assign_value.intrinsic_kind(),
            Some(khymics_core::ir::SemanticIntrinsicKind::Box)
        );
        if !is_box_op {
            return value.clone();
        }
        if matches!(
            value.intrinsic_kind(),
            Some(khymics_core::ir::SemanticIntrinsicKind::Box)
        ) {
            return value.clone();
        }
        if matches!(
            value.ty,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::Unknown { .. }
        ) {
            return value.clone();
        }
        let SemanticExpressionKind::Local { id: carrier_id, .. } = &assign_target.kind else {
            return value.clone();
        };
        if assignments.contains_key(carrier_id)
            && !Self::copied_into_merged(*carrier_id, method, assignments)
        {
            return value.clone();
        }
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("box"),
                operand: value.clone(),
            },
            TypeConstraint::ManagedReference {
                ty: Some(boxed_object()),
                evidence: value.evidence.clone(),
            },
            value.evidence.clone(),
        ))
    }

    fn copied_into_merged(local: i32, method: &SemanticMethod, assignments: &Definitions) -> bool {
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                    && *source_id == local
                    && !assignments.contains_key(target_id)
                {
                    return true;
                }
            }
        }
        false
    }

    /// C# `IsBoxOperation` 近似：`Operation: RuntimeOperation.Box` 在 Rust IR 无 Operation 字段
    /// （见 SemanticExpressionKind::RuntimeIntrinsic 的 TODO(port)），以 intrinsic_kind 的 Box
    /// 分类承担；未分类的 `call.unknown` 按 C# 的 `null` 处理。
    fn is_box_operation(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { operation, .. } => {
                matches!(operation, Some(super::runtime_operations::RuntimeOperation::Box))
                    || matches!(
                        expression.intrinsic_kind(),
                        Some(khymics_core::ir::SemanticIntrinsicKind::Box)
                    )
            }
            _ => false,
        }
    }

    fn is_unbox_operation(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { operation, .. } => {
                matches!(operation, Some(super::runtime_operations::RuntimeOperation::Unbox))
                    || matches!(
                        expression.intrinsic_kind(),
                        Some(khymics_core::ir::SemanticIntrinsicKind::Unbox)
                    )
            }
            _ => false,
        }
    }

    /// C# `IsDefiniteAddressKind`（Frame/StackRegion/Image）+ OriginScope 支：
    /// 当前作用域事实能把表达式定成确定地址种类时为真。
    fn has_definite_address_form(expression: &SemanticExpression) -> bool {
        use crate::analysis::origins::origin_analysis::AddressKind;
        use crate::analysis::origins::origin_scope::OriginScope;
        OriginScope::current().is_some_and(|facts| {
            OriginScope::form_of(expression).is_some_and(|form| {
                matches!(
                    facts.classify(&form).kind,
                    AddressKind::Frame | AddressKind::StackRegion | AddressKind::Image
                )
            })
        })
    }

    /// C# `IsProvablyNonAddressScalar`（2755–2846 行）的 `Check` 递归。OriginScope
    /// 两处短路（入口与 Local 支）已接线（`has_definite_address_form`）；
    /// `x29` live-in 那一支照 C#：`address_locals` 为 None 时 x29 不是标量。
    fn is_provably_non_address_scalar(
        expression: &SemanticExpression,
        assignments: &Definitions,
        address_locals: Option<&HashSet<i32>>,
        every_assignment: Option<&HashMap<i32, Arc<[Arc<SemanticExpression>]>>>,
    ) -> bool {
        // C# 入口短路（2761–2766）：能定成确定地址种类的表达式整体不是标量。
        if Self::has_definite_address_form(expression) {
            return false;
        }

        fn check(
            node: &SemanticExpression,
            assignments: &Definitions,
            address_locals: Option<&HashSet<i32>>,
            every_assignment: Option<&HashMap<i32, Arc<[Arc<SemanticExpression>]>>>,
            visited: &mut HashSet<i32>,
            depth: i32,
        ) -> bool {
            if depth > 8 {
                return false;
            }
            match &node.kind {
                SemanticExpressionKind::Constant { .. } => {
                    SemanticConstants::try_int64(node).is_some()
                }
                SemanticExpressionKind::Parameter { .. } => {
                    matches!(
                        node.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                    ) && !ByRefParameterAccessFolding::is_by_ref(node)
                }
                SemanticExpressionKind::Field { .. } => matches!(
                    node.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                ),
                SemanticExpressionKind::Local {
                    id, preferred_name, ..
                } => {
                    if preferred_name.as_deref() == Some("sp")
                        || (preferred_name.as_deref() == Some("x29") && address_locals.is_none())
                        || !matches!(
                            node.ty,
                            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                        )
                        || address_locals.is_some_and(|locals| locals.contains(id))
                    {
                        return false;
                    }
                    // C# Local 支短路（2796–2801）。
                    if ValueBoxFolding::has_definite_address_form(node) {
                        return false;
                    }
                    if !visited.insert(*id) {
                        return true;
                    }
                    if let Some(defined) = assignments.get(id) {
                        return check(
                            defined,
                            assignments,
                            address_locals,
                            every_assignment,
                            visited,
                            depth + 1,
                        );
                    }
                    if let Some(every) = every_assignment
                        && let Some(defs) = every.get(id)
                        && !defs.is_empty()
                    {
                        return defs.iter().all(|def| {
                            check(
                                def,
                                assignments,
                                address_locals,
                                every_assignment,
                                visited,
                                depth + 1,
                            )
                        });
                    }
                    matches!(&node.ty, TypeConstraint::Integer { width, .. } if *width > 0 && *width < 64)
                        || matches!(node.ty, TypeConstraint::Enum { .. })
                }
                SemanticExpressionKind::Unary { operator, operand } => {
                    if matches!(
                        operator.as_ref(),
                        "cast" | "truncate" | "zero_extend" | "sign_extend" | "-" | "~" | "!"
                    ) {
                        check(
                            operand,
                            assignments,
                            address_locals,
                            every_assignment,
                            visited,
                            depth + 1,
                        )
                    } else {
                        false
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } => {
                    if matches!(
                        operator.as_ref(),
                        "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" | "<<" | ">>" | ">>u" | ">>>"
                    ) {
                        check(
                            left,
                            assignments,
                            address_locals,
                            every_assignment,
                            visited,
                            depth + 1,
                        ) && check(
                            right,
                            assignments,
                            address_locals,
                            every_assignment,
                            visited,
                            depth + 1,
                        )
                    } else {
                        false
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() >= 3 => {
                    check(
                        &arguments[1],
                        assignments,
                        address_locals,
                        every_assignment,
                        visited,
                        depth + 1,
                    ) && check(
                        &arguments[2],
                        assignments,
                        address_locals,
                        every_assignment,
                        visited,
                        depth + 1,
                    )
                }
                _ => false,
            }
        }
        check(
            expression,
            assignments,
            address_locals,
            every_assignment,
            &mut HashSet::new(),
            0,
        )
    }

    /// C# `BoxedSystemPrimitiveName`（2677–2699 行）。
    fn boxed_system_primitive_name(
        type_argument: &SemanticExpression,
        assignments: &Definitions,
    ) -> Option<String> {
        let klass = Self::unwrap(&Arc::new(type_argument.clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &klass.kind else {
            return None;
        };
        if let Some((_assembly, full_name)) = try_parse_type_usage_name(name) {
            let qualified = match full_name.rfind(':') {
                Some(colon) => full_name[colon + 1..].to_string(),
                None => full_name.clone(),
            };
            if let Some(rest) = qualified.strip_prefix("System.") {
                return Some(rest.to_string());
            }
        }
        match &klass.ty {
            TypeConstraint::ManagedReference { ty: Some(ty), .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() != "Type" =>
            {
                Some(ty.name.to_string())
            }
            _ => None,
        }
    }

    /// C# `TryCoerceWideScalarPrimitive`（2701–2748 行）。
    fn try_coerce_wide_scalar_primitive(
        type_argument: &SemanticExpression,
        raw_payload: &SemanticExpression,
        assignments: &Definitions,
        address_locals: Option<&HashSet<i32>>,
    ) -> Option<Arc<SemanticExpression>> {
        let boxed_name = Self::boxed_system_primitive_name(type_argument, assignments)?;
        let evidence = raw_payload.evidence.clone();
        let target_type = match boxed_name.as_str() {
            "Boolean" => TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            "SByte" => Self::scalar_integer("SByte", &evidence)?,
            "Byte" => Self::scalar_integer("Byte", &evidence)?,
            "Int16" => Self::scalar_integer("Int16", &evidence)?,
            "UInt16" | "Char" => Self::scalar_integer("UInt16", &evidence)?,
            "Int32" => Self::scalar_integer("Int32", &evidence)?,
            "UInt32" => Self::scalar_integer("UInt32", &evidence)?,
            "Int64" => Self::scalar_integer("Int64", &evidence)?,
            "UInt64" => Self::scalar_integer("UInt64", &evidence)?,
            _ => return None,
        };
        let unwrapped = Self::unwrap(&Arc::new(raw_payload.clone()), assignments);
        if !matches!(unwrapped.ty, TypeConstraint::Integer { .. })
            || !Self::is_provably_non_address_scalar(raw_payload, assignments, address_locals, None)
        {
            return None;
        }
        if let (
            TypeConstraint::Integer {
                width: src_width,
                signedness: src_signedness,
                ..
            },
            TypeConstraint::Integer {
                width: dst_width,
                signedness: dst_signedness,
                ..
            },
        ) = (&raw_payload.ty, &target_type)
            && *src_width == *dst_width
            && *src_signedness == *dst_signedness
        {
            return Some(Arc::new(raw_payload.clone()));
        }
        Some(Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: Arc::new(raw_payload.clone()),
            },
            target_type,
            evidence,
        )))
    }

    /// C# `IsPrimitiveOfBoxedType`（2926–2961 行）。
    fn is_primitive_of_boxed_type(
        type_argument: &SemanticExpression,
        raw_payload: &SemanticExpression,
        assignments: &Definitions,
    ) -> bool {
        let Some(boxed_name) = Self::boxed_system_primitive_name(type_argument, assignments) else {
            return false;
        };
        let unwrapped = Self::unwrap(&Arc::new(raw_payload.clone()), assignments);
        let mut payload_type = unwrapped.ty.clone();
        if matches!(payload_type, TypeConstraint::Unknown { .. })
            && let SemanticExpressionKind::ArrayElement { array, .. } = &unwrapped.kind
            && let Some(elem) = ManagedArrayType::try_element(&array.ty)
        {
            payload_type = elem;
        }
        match boxed_name.as_str() {
            "Boolean" => matches!(&payload_type, TypeConstraint::Integer { width: 1, .. }),
            "SByte" => matches!(
                &payload_type,
                TypeConstraint::Integer {
                    width: 8,
                    signedness: Signedness::Signed,
                    ..
                }
            ),
            "Byte" => matches!(
                &payload_type,
                TypeConstraint::Integer {
                    width: 8,
                    signedness: Signedness::Unsigned | Signedness::Unknown,
                    ..
                }
            ),
            "Int16" => matches!(
                &payload_type,
                TypeConstraint::Integer {
                    width: 16,
                    signedness: Signedness::Signed,
                    ..
                }
            ),
            "UInt16" | "Char" => matches!(
                &payload_type,
                TypeConstraint::Integer {
                    width: 16,
                    signedness: Signedness::Unsigned | Signedness::Unknown,
                    ..
                }
            ),
            "Int32" => matches!(
                &payload_type,
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed | Signedness::Unknown,
                    ..
                }
            ),
            "UInt32" => matches!(
                &payload_type,
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Unsigned,
                    ..
                }
            ),
            "Int64" => matches!(
                &payload_type,
                TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Signed,
                    ..
                }
            ),
            "UInt64" => matches!(
                &payload_type,
                TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Unsigned,
                    ..
                }
            ),
            "Single" => matches!(&payload_type, TypeConstraint::Float { width: 32, .. }),
            "Double" => matches!(&payload_type, TypeConstraint::Float { width: 64, .. }),
            _ => false,
        }
    }

    /// C# `RecoveredPayload`（2626–2675 行）。`Operation: Box` 以 intrinsic 分类承担
    /// （未分类的 call.unknown 不认，与 C# 一致地要求已标 Box 的）。
    pub fn recovered_payload(
        expression: &SemanticExpression,
        context: Option<&TypeKey>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        assignments: &Definitions,
        address_locals: Option<&HashSet<i32>>,
    ) -> Option<Arc<SemanticExpression>> {
        if !Self::is_box_operation(expression) {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        let klass = arguments[0].clone();
        let mut payload = Arc::new(arguments[1].clone());
        for _depth in 0..3 {
            if Self::is_value_of_boxed_type(&klass, &payload, assignments, lookup) {
                break;
            }
            let Some(lookup) = lookup else {
                break;
            };
            if !matches!(
                payload.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
            ) {
                break;
            }
            let TypeConstraint::ManagedValue { ty: outer, .. } = &payload.ty else {
                break;
            };
            let Some(fields) = lookup.value_type_instance_fields(outer, context) else {
                break;
            };
            let Some(first) = fields.iter().find(|field| {
                field.offset == 0 && matches!(field.ty, TypeConstraint::ManagedValue { .. })
            }) else {
                break;
            };
            payload = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(payload.clone()),
                    is_static: false,
                },
                first.ty.clone(),
                payload.evidence.clone(),
            ));
        }
        if Self::is_value_of_boxed_type(&klass, &payload, assignments, lookup) {
            return Some(payload);
        }
        if Self::is_primitive_of_boxed_type(&klass, &payload, assignments) {
            return Some(payload);
        }
        Self::try_coerce_wide_scalar_primitive(&klass, &payload, assignments, address_locals)
    }
}

// ---------------------------------------------------------------------------
// TryRuntimeUnbox / TryLoadOfUnbox（C# 1142–1286 逐字移植）
// ---------------------------------------------------------------------------

impl ValueBoxFolding {
    fn is_box_like_name(name: &str) -> bool {
        matches!(name, "call.unknown" | "call.indirect" | "box" | "unbox")
            || name.contains("value_box")
            || name.contains("object_unbox")
            || name.contains("codegen_box")
            || name.contains("codegen_unbox")
    }

    fn is_address(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::AddressOf { .. })
            || matches!(&expression.ty, TypeConstraint::NativePointer { .. })
            || matches!(&expression.ty, TypeConstraint::ManagedByRef { .. })
    }

    /// `<c>il2cpp_codegen_get_instance_field_data_pointer(obj, &klass->fields[i])</c>`：
    /// 第二实参是 `klass->fields` 再加 i 个 FieldInfo，不是类。位移来自画像。
    fn is_field_data_pointer_call(
        expression: &SemanticExpression,
        assignments: &Definitions,
        layout: &dyn IStaticFieldLookup,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if !Self::is_box_like_name(name) || arguments.len() < 2 {
            return false;
        }
        let Some(fields_offset) = layout.class_fields_displacement() else {
            return false;
        };
        let second = Self::unwrap(&Arc::new(arguments[1].clone()), assignments);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: load_name,
            arguments: load_args,
            ..
        } = &second.kind
        else {
            return false;
        };
        matches!(load_name.as_ref(), "load.unknown" | "load.compound")
            && load_args.len() == 2
            && SemanticConstants::try_int64(&load_args[1]) == Some(fields_offset)
    }

    /// `<c>UnBox(obj, klass)</c>`：第二实参是类型，第一实参是对象。C# 里拆箱是隐式的，留下 `obj`。
    fn try_runtime_unbox(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        cast_class: Option<i64>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !Self::is_box_like_name(name) || arguments.len() < 2 {
            return None;
        }

        let klass = Self::unwrap(&Arc::new(arguments[1].clone()), assignments);
        if (!Self::is_cast_class(&klass, assignments, cast_class)
            && !Self::is_type_metadata_load(&klass, assignments)
            && !Self::is_resolved_value_type(&klass, assignments))
            || Self::nullable_class(&arguments[1], assignments).is_some()
        {
            return None;
        }

        let obj = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
        // 第一个实参是常数就不是对象：别的 helper 才这样传，当拆箱就把调用换成了那个常数。
        if matches!(obj.kind, SemanticExpressionKind::Constant { .. })
            || Self::is_cast_class(&obj, assignments, cast_class)
            || Self::is_type_metadata_load(&obj, assignments)
            || Self::is_resolved_value_type(&obj, assignments)
            || Self::is_address(&obj)
        {
            return None;
        }

        // 值本身已经定成拆出来的那个类型就是它；别的值类型的值当对象交进来是寄存器字。
        if let TypeConstraint::ManagedValue { ty: held, .. } = &arguments[0].ty
            && let Some(unboxed) = Self::literal_class(&arguments[1], assignments)
            && TypeKey::same_definition(held, &unboxed)
        {
            return Some(Arc::new(arguments[0].clone()));
        }
        Some(super::register_lanes::RegisterLanes::object_word(
            &Arc::new(arguments[0].clone()),
            &expression.evidence,
        ))
    }

    fn is_resolved_value_type(expression: &SemanticExpression, assignments: &Definitions) -> bool {
        let unwrapped = Self::unwrap(&Arc::new(expression.clone()), assignments);
        match &unwrapped.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.is_constructed() || !ty.name.is_empty(),
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => {
                // 类型令牌已解析成具体值类型键（metadata.type 的类型格挂着 T 本身）。
                matches!(&unwrapped.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("metadata.type"))
                    && !ty.name.is_empty()
            }
            _ => false,
        }
    }

    /// 类实参是 Nullable 时返回其类型（UnBoxNullable 写缓冲，不是返回载荷地址的 UnBox）。
    fn nullable_class(klass: &SemanticExpression, assignments: &Definitions) -> Option<TypeKey> {
        let ty = Self::literal_class(klass, assignments)?;
        if ty.namespace.as_ref() == "System"
            && matches!(ty.name.as_ref(), "Nullable`1" | "Nullable")
        {
            Some(ty)
        } else {
            None
        }
    }

    /// `il2cpp_object_unbox` 的返回值是载荷地址，读它就是读 `(T)obj` 的一段。
    /// T 来自拆箱调用的类实参（metadata.type），或支配这次读取的密封类型测试，不靠宽度猜。
    fn try_load_of_unbox(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
        cast_class: Option<i64>,
        facts: &HashMap<String, TypeKey>,
        layout: &dyn IStaticFieldLookup,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        let mut offset = 0i64;
        if arguments.len() >= 2 {
            offset = SemanticConstants::try_int64(&arguments[1])?;
        }

        let mut inner = Self::unwrap(&Arc::new(arguments[0].clone()), assignments);
        // 载荷地址先加了常量再读：常量并进读的位移。
        for _depth in 0..4 {
            match Self::displaced_base(&inner) {
                Some((basis, added)) => {
                    offset += added;
                    inner = Self::unwrap(&basis, assignments);
                }
                None => break,
            }
        }

        let is_unbox = Self::try_runtime_unbox(&inner, assignments, cast_class).is_some()
            || matches!(&inner.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == "unbox");
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: unbox_args,
            ..
        } = &inner.kind
        else {
            return None;
        };
        if !is_unbox || unbox_args.is_empty() {
            return None;
        }
        let obj = Arc::new(unbox_args[0].clone());
        if Self::is_address(&Self::unwrap(&obj, assignments))
            || Self::is_type_metadata_load(&Self::unwrap(&obj, assignments), assignments)
        {
            return None;
        }

        let literal = if unbox_args.len() >= 2 {
            Self::literal_class(&unbox_args[1], assignments)
        } else {
            None
        };
        let proven = Self::identity(&obj, assignments).and_then(|key| facts.get(&key).cloned());
        let ty = literal.or(proven)?;

        // 值本身已经定成 T 就不用再转一次；别的值类型的值当对象交进 UnBox 是寄存器字。
        let boxed = if matches!(&obj.ty, TypeConstraint::ManagedReference { ty: Some(carried), .. }
            if TypeKey::same_definition(carried, &ty))
            || matches!(&obj.ty, TypeConstraint::ManagedValue { ty: held, .. }
                if TypeKey::same_definition(held, &ty))
        {
            obj.clone()
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: super::register_lanes::RegisterLanes::object_word(
                        &obj,
                        &expression.evidence,
                    ),
                },
                TypeConstraint::ManagedValue {
                    ty: ty.clone(),
                    evidence: expression.evidence.clone(),
                },
                expression.evidence.clone(),
            ))
        };

        // 结构体（含枚举）：读的宽度正好是整颗体积才是 (T)obj。标量照旧只认 load.unknown。
        // 拆成类型形参时偏移 0 的读只能是整颗。
        if offset == 0
            && (if Self::is_scalar_value_type(&ty) {
                name.as_ref() == "load.unknown"
            } else {
                (ty.assembly.is_empty() && ty.namespace.is_empty())
                    || (*access_width > 0 && layout_as_fields(fields, &ty, *access_width as i32))
            })
        {
            return Some(boxed);
        }

        // 更窄或带位移的读是 (T)obj 的一个字段。宽读落到起点字段时保留 WideAccessEvidence。
        if let Some(lookup) = fields
            && !Self::is_scalar_value_type(&ty)
        {
            if let Some(field) = lookup.find_instance_field(&ty, offset, Some(&ty)) {
                let field_bytes = Self::field_byte_width(&field.ty, lookup, &ty);
                let field_evidence =
                    if *access_width > 0 && field_bytes > 0 && *access_width > field_bytes {
                        super::wide_access_evidence::WideAccessEvidence::tag(
                            &expression.evidence,
                            *access_width,
                            offset,
                        )
                    } else {
                        expression.evidence.clone()
                    };
                return Some(Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(boxed),
                        is_static: false,
                    },
                    field.ty.clone(),
                    field_evidence,
                )));
            }

            // 落在值类型字段内部（`node.Flags.RoadBlocks`，Flags 在 40）。
            return super::instance_offset_fields::InstanceOffsetFields::resolve(
                &ty,
                offset,
                &boxed,
                lookup,
                Some(&ty),
                &expression.evidence,
                None,
            )
            .map(|expr| Arc::new(expr));
        }

        let _ = layout;
        None
    }

    fn field_byte_width(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        match ty {
            TypeConstraint::Float { width, .. } if *width > 0 => width / 8,
            TypeConstraint::Integer { width, .. } if *width > 0 => (width / 8).max(1),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => (width / 8).max(1),
                _ => 0,
            },
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::ManagedValue { ty: inner, .. } => lookup
                .unboxed_instance_size(inner, Some(context))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// `basis + C` / `ptr.add(basis, C)` 的基址和常量。
    fn displaced_base(address: &Arc<SemanticExpression>) -> Option<(Arc<SemanticExpression>, i64)> {
        match &address.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some(leading) = SemanticConstants::try_int64(left) {
                    return Some((right.clone(), leading));
                }
                if let Some(trailing) = SemanticConstants::try_int64(right) {
                    return Some((left.clone(), trailing));
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                let stepped = SemanticConstants::try_int64(&arguments[1])?;
                Some((Arc::new(arguments[0].clone()), stepped))
            }
            _ => None,
        }
    }

    /// 装箱类实参（字面的类 / `typeof(T)`）说的那颗值的类型：值类型给 ManagedValue，其余给 ManagedReference。
    fn boxed_class_type(
        type_argument: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        let literal = Self::unwrap(type_argument, assignments);
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &literal.kind else {
            return None;
        };
        let (assembly, full_name) = try_parse_type_usage_name(name)?;
        let ty = type_key_from_full_name(&assembly, &full_name)?;
        let is_value =
            lookup.is_some_and(|lookup| lookup.is_value_type(&ty, context) == Some(true));
        Some(if is_value {
            TypeConstraint::ManagedValue {
                ty,
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(ty),
                evidence: evidence.clone(),
            }
        })
    }
}

fn layout_as_fields(
    fields: Option<&dyn IInstanceFieldLookup>,
    ty: &TypeKey,
    access_width: i32,
) -> bool {
    fields.is_some_and(|lookup| lookup.unboxed_instance_size(ty, Some(ty)) == Some(access_width))
}

// ---------------------------------------------------------------------------
// TryBox + Rewrite（C# 157–381、666–982 逐字移植）
// Operation 在 Rust IR 无字段（见 RuntimeIntrinsic 的 TODO(port)）：
// `call.Operation is null` 以 intrinsic_kind 不是 Box/Unbox 承担，
// `call.Operation is Box` 以 Box 分类承担。
// ---------------------------------------------------------------------------

impl ValueBoxFolding {
    /// C# `IsBoxOperation`/`Operation is null` 的 Rust 承担：已分类 Box 或未分类。
    fn box_op_known_or_null(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { operation, .. } => matches!(
                operation,
                None | Some(super::runtime_operations::RuntimeOperation::Box)
            ),
            _ => false,
        }
    }

    fn is_runtime_unboxable_call(
        expression: &SemanticExpression,
        assignments: &Definitions,
        cast_class: Option<i64>,
    ) -> bool {
        Self::try_runtime_unbox(&Arc::new(expression.clone()), assignments, cast_class).is_some()
    }

    /// C# `Rewrite(SemanticStatement)`（157–211 行）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_statement(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        assignments: &Definitions,
        stores: &mut BoxedStores,
        consumed: &mut HashSet<i32>,
        cast_class: Option<i64>,
        layout: &dyn IStaticFieldLookup,
        instances: Option<&dyn IInstanceFieldLookup>,
        facts: &HashMap<String, TypeKey>,
        address_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let rewritten = Self::rewrite_expression(
                    value,
                    method,
                    assignments,
                    stores,
                    consumed,
                    cast_class,
                    layout,
                    instances,
                    facts,
                    address_locals,
                    folded,
                );
                let marked = Self::marked_box(target, value, &rewritten, method, assignments);
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: marked,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            // 顶层空返回语句：带多实参或输出缓冲的顶层 call.unknown 只改写实参；
            // 2 参且能通过 TryRuntimeUnbox 的拆箱检查仍照常收。
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                    && !Self::is_box_operation(value)
                    && !Self::is_unbox_operation(value) =>
            {
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
                    unreachable!()
                };
                if arguments.len() > 2
                    || !Self::is_runtime_unboxable_call(value, assignments, cast_class)
                {
                    let rewritten_arguments = Self::rewrite_arguments_of(
                        arguments,
                        method,
                        assignments,
                        stores,
                        consumed,
                        cast_class,
                        layout,
                        instances,
                        facts,
                        address_locals,
                        folded,
                    );
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: Self::with_runtime_arguments(value, rewritten_arguments),
                        },
                        evidence: statement.evidence.clone(),
                    }
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: Self::rewrite_expression(
                                value,
                                method,
                                assignments,
                                stores,
                                consumed,
                                cast_class,
                                layout,
                                instances,
                                facts,
                                address_locals,
                                folded,
                            ),
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_expression(
                        value,
                        method,
                        assignments,
                        stores,
                        consumed,
                        cast_class,
                        layout,
                        instances,
                        facts,
                        address_locals,
                        folded,
                    ),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return {
                value: Some(returned),
            } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expression(
                        returned,
                        method,
                        assignments,
                        stores,
                        consumed,
                        cast_class,
                        layout,
                        instances,
                        facts,
                        address_locals,
                        folded,
                    )),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite_expression(
                        condition,
                        method,
                        assignments,
                        stores,
                        consumed,
                        cast_class,
                        layout,
                        instances,
                        facts,
                        address_locals,
                        folded,
                    ),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_expression(
                        value,
                        method,
                        assignments,
                        stores,
                        consumed,
                        cast_class,
                        layout,
                        instances,
                        facts,
                        address_locals,
                        folded,
                    ),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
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
                    arguments: Self::rewrite_arguments_of(
                        arguments,
                        method,
                        assignments,
                        stores,
                        consumed,
                        cast_class,
                        layout,
                        instances,
                        facts,
                        address_locals,
                        folded,
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    /// raise 调用实参改写（C# Apply 94–115 行已证不返回分支）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_arguments(
        call_kind: &SemanticExpressionKind,
        method: &SemanticMethod,
        assignments: &Definitions,
        stores: &mut BoxedStores,
        consumed: &mut HashSet<i32>,
        cast_class: Option<i64>,
        layout: &dyn IStaticFieldLookup,
        instances: Option<&dyn IInstanceFieldLookup>,
        facts: &HashMap<String, TypeKey>,
        address_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        match call_kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                Self::rewrite_arguments_of(
                    arguments,
                    method,
                    assignments,
                    stores,
                    consumed,
                    cast_class,
                    layout,
                    instances,
                    facts,
                    address_locals,
                    folded,
                )
            }
            _ => Arc::from(Vec::new()),
        }
    }

    /// C# `Rewrite(ImmutableArray<SemanticExpression>)`（356–381 行）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_arguments_of(
        expressions: &[SemanticExpression],
        method: &SemanticMethod,
        assignments: &Definitions,
        stores: &mut BoxedStores,
        consumed: &mut HashSet<i32>,
        cast_class: Option<i64>,
        layout: &dyn IStaticFieldLookup,
        instances: Option<&dyn IInstanceFieldLookup>,
        facts: &HashMap<String, TypeKey>,
        address_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::new());
        }
        let rewritten: Vec<SemanticExpression> = expressions
            .iter()
            .map(|expression| {
                (*Self::rewrite_expression(
                    &Arc::new(expression.clone()),
                    method,
                    assignments,
                    stores,
                    consumed,
                    cast_class,
                    layout,
                    instances,
                    facts,
                    address_locals,
                    folded,
                ))
                .clone()
            })
            .collect();
        Arc::from(rewritten)
    }

    /// C# `Rewrite(SemanticExpression)`（235–354 行）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        method: &SemanticMethod,
        assignments: &Definitions,
        stores: &mut BoxedStores,
        consumed: &mut HashSet<i32>,
        cast_class: Option<i64>,
        layout: &dyn IStaticFieldLookup,
        instances: Option<&dyn IInstanceFieldLookup>,
        facts: &HashMap<String, TypeKey>,
        address_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some((found, store_width)) = Self::try_box(
            expression,
            method,
            assignments,
            stores,
            consumed,
            cast_class,
            layout,
            instances,
            address_locals,
        ) {
            let mut boxed = Self::as_boxed_enum(
                &Self::typed_as_boxed(
                    &Self::boolean_bits(
                        &Self::floating_bits(&found, expression, assignments, layout),
                        expression,
                        assignments,
                    ),
                    expression,
                    assignments,
                    layout,
                ),
                expression,
                method,
                assignments,
                instances,
            );
            // 单写路径同样遵守 ECMA-335 装箱类型与 ARM64 窄写宽度不变式。
            let is_box_call = matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if !arguments.is_empty());
            let found_is_site = matches!(&found.kind, SemanticExpressionKind::Local { id, .. }
                if stores.site_classes.contains_key(&(Arc::as_ptr(&found) as usize))
                    || stores.carriers.values().any(|carrier| matches!(&carrier.kind, SemanticExpressionKind::Local { id: cid, .. } if cid == id))
                    || stores.offset_carriers.values().any(|carrier| matches!(&carrier.kind, SemanticExpressionKind::Local { id: cid, .. } if cid == id)));
            let not_carrier =
                !matches!(found.kind, SemanticExpressionKind::Local { .. }) || !found_is_site;
            if is_box_call && not_carrier {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: box_args,
                    ..
                } = &expression.kind
                    && !box_args.is_empty()
                    && let Some(boxed_scalar_name) = Self::boxed_scalar_full_name(
                        &Arc::new(box_args[0].clone()),
                        assignments,
                        layout,
                    )
                {
                    boxed = Self::enforce_single_box_scalar_type(
                        &boxed,
                        &boxed_scalar_name,
                        store_width,
                    );
                }
            }
            folded.set(folded.get() + 1);

            // 装出来的 0 是一个对象，不是空指针。
            let boxed_object_ref = || TypeConstraint::ManagedReference {
                ty: Some(boxed_object()),
                evidence: expression.evidence.clone(),
            };
            let zero_unary = |op: &str| {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from(op),
                        operand: boxed.clone(),
                    },
                    boxed_object_ref(),
                    expression.evidence.clone(),
                ))
            };
            if matches!(boxed.kind, SemanticExpressionKind::Constant { .. })
                && matches!(boxed.ty, TypeConstraint::Float { .. })
                && SemanticConstants::try_int64(&boxed) == Some(0)
            {
                return zero_unary("box");
            }
            if matches!(boxed.kind, SemanticExpressionKind::Constant { .. })
                && SemanticConstants::try_int64(&boxed) == Some(0)
            {
                return zero_unary("cast");
            }
            if matches!(boxed.ty, TypeConstraint::ManagedValue { .. }) {
                let two_register = instances.is_some_and(|instances| {
                    is_two_register_aggregate(
                        instances.try_classify_value_type_return(&boxed.ty).as_ref(),
                    )
                });
                if two_register {
                    return zero_unary("box");
                }
            }
            return boxed;
        }

        if !Self::is_field_data_pointer_call(expression, assignments, layout)
            && let Some(unboxed) = Self::try_runtime_unbox(expression, assignments, cast_class)
        {
            folded.set(folded.get() + 1);
            return unboxed;
        }

        if let Some(loaded) = Self::try_load_of_unbox(
            expression,
            assignments,
            cast_class,
            facts,
            layout,
            instances,
        ) {
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind
                && !arguments.is_empty()
            {
                Self::record_unbox_local(
                    &Arc::new(arguments[0].clone()),
                    assignments,
                    &mut stores.folded_unbox_locals,
                );
            }
            folded.set(folded.get() + 1);
            return loaded;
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
                let new_receiver = receiver.as_ref().map(|recv| {
                    Self::rewrite_expression(
                        recv,
                        method,
                        assignments,
                        stores,
                        consumed,
                        cast_class,
                        layout,
                        instances,
                        facts,
                        address_locals,
                        folded,
                    )
                });
                let new_arguments = Self::rewrite_arguments_of(
                    arguments,
                    method,
                    assignments,
                    stores,
                    consumed,
                    cast_class,
                    layout,
                    instances,
                    facts,
                    address_locals,
                    folded,
                );
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Call {
                        method: call_method.clone(),
                        display_name: display_name.clone(),
                        receiver: new_receiver,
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
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ))
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                let new_arguments = match &expression.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                        Self::rewrite_arguments_of(
                            arguments,
                            method,
                            assignments,
                            stores,
                            consumed,
                            cast_class,
                            layout,
                            instances,
                            facts,
                            address_locals,
                            folded,
                        )
                    }
                    _ => unreachable!(),
                };
                Self::with_runtime_arguments(expression, new_arguments)
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = Self::rewrite_arguments_of(
                    arguments,
                    method,
                    assignments,
                    stores,
                    consumed,
                    cast_class,
                    layout,
                    instances,
                    facts,
                    address_locals,
                    folded,
                );
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments: new_arguments,
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ))
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::rewrite_expression(
                    left,
                    method,
                    assignments,
                    stores,
                    consumed,
                    cast_class,
                    layout,
                    instances,
                    facts,
                    address_locals,
                    folded,
                );
                let new_right = Self::rewrite_expression(
                    right,
                    method,
                    assignments,
                    stores,
                    consumed,
                    cast_class,
                    layout,
                    instances,
                    facts,
                    address_locals,
                    folded,
                );
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: new_left,
                        right: new_right,
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ))
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = Self::rewrite_expression(
                    operand,
                    method,
                    assignments,
                    stores,
                    consumed,
                    cast_class,
                    layout,
                    instances,
                    facts,
                    address_locals,
                    folded,
                );
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: new_operand,
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ))
            }
            _ => expression.clone(),
        }
    }

    /// C# `TryBox`（666–982 行）。返回 (载荷表达式, storeWidth)。
    #[allow(clippy::too_many_arguments)]
    fn try_box(
        expression: &Arc<SemanticExpression>,
        method: &SemanticMethod,
        assignments: &Definitions,
        stores: &mut BoxedStores,
        consumed: &mut HashSet<i32>,
        cast_class: Option<i64>,
        layout: &dyn IStaticFieldLookup,
        instances: Option<&dyn IInstanceFieldLookup>,
        address_locals: &HashSet<i32>,
    ) -> Option<(Arc<SemanticExpression>, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        let call_evidence = &expression.evidence;
        if !Self::is_box_like_name(name) || arguments.len() < 2 {
            return None;
        }
        let op_is_null_or_box = Self::box_op_known_or_null(expression);

        // il2cpp_value_box 只有两个形参；未定性的 call.unknown 若在第 3 个以后实参带着
        // 栈帧地址或动态栈分配地址，它绝不是装箱调用。
        if !Self::is_box_operation(expression) && arguments.len() > 2 {
            for extra in &arguments[2..] {
                let extra_unwrapped = Self::unwrap(&Arc::new(extra.clone()), assignments);
                if Self::is_address(&extra_unwrapped)
                    || FullySharedValueFolding::is_dynamic_stack_allocation_with(extra, assignments)
                {
                    return None;
                }
            }
        }

        let raw_type_argument = &arguments[0];
        let type_argument = Self::unwrap(&Arc::new(raw_type_argument.clone()), assignments);
        let via_cast_class = Self::is_cast_class_exact(&type_argument, assignments, cast_class);
        let via_type_info =
            Self::is_type_metadata_load_exact(&type_argument, assignments, Some(&stores.every), 0);
        let via_resolved_type = Self::is_resolved_value_type_exact(&type_argument, assignments);
        if !via_cast_class && !via_type_info && !via_resolved_type {
            return None;
        }

        let raw_payload_owned = arguments[1].clone();
        let raw_payload = Arc::new(raw_payload_owned.clone());
        let via_token = (via_type_info || via_resolved_type) && op_is_null_or_box;

        // Box(klass, &t)：t 与 klass 是同一个值类型时装进去的就是 t 此刻的值。用局部本身，不代入定义。
        if via_token
            && Self::is_value_of_boxed_type(
                raw_type_argument,
                &raw_payload_owned,
                assignments,
                instances,
            )
        {
            return Some((raw_payload.clone(), 0));
        }

        // 结构体首字段（偏移 0）的地址即结构体自身地址：装进去的是宿主值类型 this。
        if via_token
            && let Some(owner) = Self::leading_field_owner_of_boxed_type(
                raw_type_argument,
                &raw_payload_owned,
                assignments,
                method,
                instances,
            )
        {
            return Some((owner, 0));
        }

        // 小值类型经 φ 汇合进标量寄存器局部：装进去的就是这颗值类型局部。
        if via_token
            && let SemanticExpressionKind::Local { id: joined_id, .. } = raw_payload.kind
            && let Some(joined_defs) = stores.every.get(&joined_id)
            && !joined_defs.is_empty()
            && joined_defs.iter().any(|def| {
                Self::is_value_of_boxed_type(raw_type_argument, def, assignments, instances)
            })
            && joined_defs.iter().all(|def| {
                Self::is_value_of_boxed_type(raw_type_argument, def, assignments, instances)
                    || Self::is_zero(&Self::unwrap(def, assignments))
            })
        {
            let joined = if let Some(boxed_type) = Self::boxed_class_type(
                &Arc::new(raw_type_argument.clone()),
                assignments,
                instances,
                Some(&method.method.declaring_type),
                call_evidence,
            ) {
                Arc::new(SemanticExpression::new(
                    raw_payload.kind.clone(),
                    boxed_type,
                    raw_payload.evidence.clone(),
                ))
            } else {
                raw_payload.clone()
            };
            return Some((joined, 0));
        }

        if via_token
            && let Some(wrapped) = Self::single_field_value(
                raw_type_argument,
                &raw_payload_owned,
                assignments,
                instances,
            )
        {
            return Some((wrapped, 0));
        }

        // 数据指针是一颗对象：装进去的是 obj 按 klass 拆出来的那颗值 `(K)obj`。
        if via_token
            && matches!(
                raw_payload.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
            )
            && matches!(raw_payload.ty, TypeConstraint::ManagedReference { .. })
            && let Some(class_type) = Self::boxed_class_type(
                &Arc::new(raw_type_argument.clone()),
                assignments,
                instances,
                Some(&method.method.declaring_type),
                call_evidence,
            )
        {
            return Some((
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: raw_payload.clone(),
                    },
                    class_type,
                    call_evidence.clone(),
                )),
                0,
            ));
        }

        // 寄存器里的小结构体被拆着装箱：移位结果或整颗小结构体，即值。
        if via_token
            && let Some(narrowed) = Self::boxed_integer_type(
                &Arc::new(raw_type_argument.clone()),
                assignments,
                call_evidence,
            )
        {
            let unwrapped_payload = Self::unwrap(&raw_payload, assignments);
            let shifted_from_value = matches!(&unwrapped_payload.kind, SemanticExpressionKind::Binary { operator, left, .. }
                if matches!(operator.as_ref(), ">>u" | ">>")
                    && matches!(left.ty, TypeConstraint::ManagedValue { .. }));
            let carried_small = matches!(
                raw_payload.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
            ) && matches!(&raw_payload.ty, TypeConstraint::ManagedValue { ty: carried, .. }
            if instances.is_some_and(|lookup| {
                lookup
                    .unboxed_instance_size(carried, Some(&method.method.declaring_type))
                    .is_some_and(|size| size > 0 && size <= 8)
            }));
            if shifted_from_value || carried_small {
                let part = if matches!(
                    unwrapped_payload.kind,
                    SemanticExpressionKind::Binary { .. }
                ) {
                    unwrapped_payload.clone()
                } else {
                    raw_payload.clone()
                };
                return Some((
                    Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: Arc::from("truncate"),
                            operand: part,
                        },
                        narrowed,
                        call_evidence.clone(),
                    )),
                    0,
                ));
            }
        }

        // 前面的趟已经把 &slot 换成了槽里的值：x19 是一次窄读的结果，不是载荷的地址。
        if matches!(raw_payload.kind, SemanticExpressionKind::Local { .. })
            && matches!(&Self::unwrap(&raw_payload, assignments).kind, SemanticExpressionKind::RuntimeIntrinsic { name, access_width, .. }
                if name.as_ref() == "load.unknown" && *access_width > 0 && *access_width < 8)
        {
            return Some((raw_payload.clone(), 0));
        }

        let payload = Self::unwrap(&raw_payload, assignments);
        // 同一帧基址上有多格 / 同一格写多次：按 SlotKey 或帧位移对账；多写收成载体，单写取 stored。
        let raw_slot = match &raw_payload.kind {
            SemanticExpressionKind::Local { id: raw_id, .. } => {
                stores
                    .store_counts
                    .get(&SlotKey {
                        local: *raw_id,
                        displacement: 0,
                    })
                    .copied()
                    .unwrap_or(0)
                    > 1
                    && !stores.escaped_slots.contains(&SlotKey {
                        local: *raw_id,
                        displacement: 0,
                    })
            }
            _ => false,
        };
        let slot_key = if raw_slot {
            Self::try_slot_key(&raw_payload)
        } else {
            Self::try_slot_key(&payload)
        };
        if let Some(slot_key) = slot_key {
            if stores.store_counts.get(&slot_key).copied().unwrap_or(0) > 1 {
                let carrier = match stores.carriers.get(&slot_key) {
                    Some(existing) => existing.clone(),
                    None => {
                        let created = Arc::new(SemanticExpression::new(
                            SemanticExpressionKind::Local {
                                id: stores.next_local_id,
                                preferred_name: None,
                                ssa_identity: 0,
                            },
                            Self::carrier_type(expression),
                            call_evidence.clone(),
                        ));
                        stores.next_local_id += 1;
                        stores.carriers.insert(slot_key, created.clone());
                        created
                    }
                };
                Self::note_carrier_class(&mut *stores, &carrier, &Arc::new(arguments[0].clone()));
                let site = Arc::new(SemanticExpression::new(
                    carrier.kind.clone(),
                    carrier.ty.clone(),
                    call_evidence.clone(),
                ));
                stores
                    .site_classes
                    .insert(Arc::as_ptr(&site) as usize, Arc::new(arguments[0].clone()));
                return Some((site, 0));
            }

            if let Some(stored) = stores.by_local.get(&slot_key).cloned() {
                consumed.insert(slot_key.local);
                Self::consume_stores(consumed, &stores.by_local, &stored);
                let store_width = stores.store_widths.get(&slot_key).copied().unwrap_or(0);
                return Some((stored, store_width));
            }

            // 常数 / 局部先赋再 Box(&slot)：机器码是 str 到栈，语义 IR 经常只剩赋值。
            if slot_key.displacement == 0 {
                if let Some(defined) = assignments.get(&slot_key.local).cloned() {
                    if Self::is_scalar_payload(&defined, assignments) {
                        consumed.insert(slot_key.local);
                        return Some((
                            SemanticForwarding::forwardable(&payload, &defined, assignments),
                            0,
                        ));
                    }
                }
            }
        }

        // 同一帧基址上有多格：先按相对入口 sp 的位移对，对上就不用整段基址。
        if let Some(frame_offset) =
            FramePointerAddressFolding::try_offset_from_lost_frame(&payload, Some(assignments))
            && let Some(framed_first) = stores.by_frame_offset.get(&frame_offset).cloned()
        {
            // 这一格写过不止一次：同样收成载体。
            if stores
                .offset_counts
                .get(&frame_offset)
                .copied()
                .unwrap_or(0)
                > 1
                && !stores.escaped_offsets.contains(&frame_offset)
            {
                let framed_carrier = match stores.offset_carriers.get(&frame_offset) {
                    Some(existing) => existing.clone(),
                    None => {
                        let created = Arc::new(SemanticExpression::new(
                            SemanticExpressionKind::Local {
                                id: stores.next_local_id,
                                preferred_name: None,
                                ssa_identity: 0,
                            },
                            Self::carrier_type(expression),
                            call_evidence.clone(),
                        ));
                        stores.next_local_id += 1;
                        stores.offset_carriers.insert(frame_offset, created.clone());
                        created
                    }
                };
                Self::note_carrier_class(
                    &mut *stores,
                    &framed_carrier,
                    &Arc::new(arguments[0].clone()),
                );
                let framed_site = Arc::new(SemanticExpression::new(
                    framed_carrier.kind.clone(),
                    framed_carrier.ty.clone(),
                    call_evidence.clone(),
                ));
                stores.site_classes.insert(
                    Arc::as_ptr(&framed_site) as usize,
                    Arc::new(arguments[0].clone()),
                );
                return Some((framed_site, 0));
            }

            stores.consumed_offsets.insert(frame_offset);
            if !Self::has_constant_displacement(&payload)
                && let Some(exact_slot) = Self::slot_local(&payload)
            {
                consumed.insert(exact_slot);
            }
            Self::consume_stores(consumed, &stores.by_local, &framed_first);
            let store_width = stores
                .offset_widths
                .get(&frame_offset)
                .copied()
                .unwrap_or(0);
            return Some((framed_first, store_width));
        }

        if let Some(struct_local) = Self::spill_local(&raw_payload_owned, &payload)
            && let Some(spilled) = stores.mismatched_spill.get(&match &struct_local.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => unreachable!(),
            })
        {
            let owner_id = match &struct_local.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => unreachable!(),
            };
            stores.mismatched_consumed.insert(owner_id);
            return Some((spilled.clone(), 0));
        }

        // 两条路径各 strb 到自己的槽，再把槽地址汇合进同一个局部去 Box。
        if via_cast_class || via_type_info || via_resolved_type {
            if let Some(joined) = Self::try_joined_address_payload(
                &raw_payload_owned,
                &payload,
                raw_type_argument,
                assignments,
                &mut *stores,
                call_evidence,
                &expression.ty,
                layout,
            ) {
                return Some((joined, 0));
            }
        }

        // AArch64 地址是 64 位：窄值与已证非地址的 64 位标量不是地址。
        let non_address_scalar = Self::is_provably_non_address_scalar(
            &raw_payload_owned,
            assignments,
            Some(address_locals),
            Some(&stores.every),
        );
        let payload_is_address = !non_address_scalar
            && !Self::is_narrow_value_cs(&raw_payload_owned)
            && !Self::is_narrow_value_cs(&payload)
            && (Self::is_address_binary(&payload)
                || Self::address_definitions(
                    &raw_payload_owned,
                    &payload,
                    assignments,
                    &stores.every,
                )
                || FullySharedValueFolding::is_dynamic_stack_allocation_with(
                    &raw_payload_owned,
                    assignments,
                ));

        // 寄存器里的值直接 Box 有时会先被当成整数传；cast_class 这一路不能再用标量谓词挡。
        if via_cast_class && !payload_is_address {
            Self::consume_stores(consumed, &stores.by_local, &arguments[1]);
            Self::consume_stores(consumed, &stores.by_local, &payload);
            return Some((
                SemanticForwarding::forwardable(&raw_payload, &payload, assignments),
                0,
            ));
        }

        // klass 是 il2cpp_defaults 里的基元类：源码是显式转换 (int)e 再装箱。
        if via_type_info && !payload_is_address {
            if let Some(scalar) = Self::is_defaults_class_token(&type_argument, layout)
                && Self::is_scalar_class_name(&scalar.name)
                && (Self::is_enum_or_integer(&raw_payload_owned, instances)
                    || Self::is_enum_or_integer(&payload, instances))
            {
                Self::consume_stores(consumed, &stores.by_local, &arguments[1]);
                Self::consume_stores(consumed, &stores.by_local, &payload);
                let forwarded =
                    SemanticForwarding::forwardable(&raw_payload, &payload, assignments);
                let already_ok = matches!(
                    payload.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                ) || matches!(
                    raw_payload.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                );
                let result = if already_ok {
                    forwarded
                } else {
                    match Self::scalar_integer(&scalar.name, call_evidence) {
                        Some(integer) => {
                            let op = if matches!(
                                &integer,
                                TypeConstraint::Integer {
                                    signedness: Signedness::Unsigned,
                                    ..
                                }
                            ) {
                                "uint_convert"
                            } else {
                                "int_convert"
                            };
                            Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::Unary {
                                    operator: Arc::from(op),
                                    operand: forwarded.clone(),
                                },
                                integer,
                                call_evidence.clone(),
                            ))
                        }
                        None => forwarded,
                    }
                };
                return Some((result, 0));
            }
        }

        // Box 只从数据指针处拷 sizeof(T) 个字节：装进去的是偏移 0 处恰好那么宽的字段。
        if via_token
            && !payload_is_address
            && let Some(leading) = Self::leading_field_of_wider_value(
                raw_type_argument,
                &raw_payload_owned,
                &payload,
                assignments,
                method,
                instances,
            )
        {
            Self::consume_stores(consumed, &stores.by_local, &arguments[1]);
            Self::consume_stores(consumed, &stores.by_local, &payload);
            return Some((leading, 0));
        }

        // 不超过一个寄存器字的结构体、载荷却是零常量：装进去的是 default(S)。
        if via_token
            && !payload_is_address
            && Self::is_zero(&payload)
            && let Some(zeroed) =
                Self::small_struct_zero(raw_type_argument, assignments, instances, call_evidence)
        {
            Self::consume_stores(consumed, &stores.by_local, &arguments[1]);
            Self::consume_stores(consumed, &stores.by_local, &payload);
            return Some((zeroed, 0));
        }

        // typeof(T) / metadata.type 落地之后与 cast_class 是同一条 Box 签名；这里必须是标量。
        if via_token
            && !payload_is_address
            && (non_address_scalar || Self::is_scalar_payload(&payload, assignments))
            && !Self::is_non_scalar_struct_box(raw_type_argument, assignments, instances)
        {
            Self::consume_stores(consumed, &stores.by_local, &arguments[1]);
            Self::consume_stores(consumed, &stores.by_local, &payload);
            return Some((
                SemanticForwarding::forwardable(&raw_payload, &payload, assignments),
                0,
            ));
        }

        None
    }
}

fn unsafe_type_key() -> TypeKey {
    TypeKey::new("mscorlib.dll", "System.Runtime.CompilerServices", "Unsafe")
}

/// C# `layout as IInstanceFieldLookup`：同一实现（FactDbSemanticAdapters）同时实现两个
/// trait，经 `IStaticFieldLookup::instance_fields_lookup` 借用面把同一对象取回成
/// `&dyn IInstanceFieldLookup`，与 C# 的运行时向下转换等价。
fn layout_as_instance(layout: &dyn IStaticFieldLookup) -> Option<&dyn IInstanceFieldLookup> {
    layout
        .instance_fields_lookup()
        .map(|lookup| lookup as &dyn IInstanceFieldLookup)
}
